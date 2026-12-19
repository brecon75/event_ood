import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
SPATIAL_SCALES = (0.25, 0.125)
COH_QUANTS = (0.001, 0.005, 0.02)
COH_TAUS = (0.02, 0.05, 0.1)
FLAT_TAU = 0.05
PERS_QUANTS = (0.995, 0.999)
PERS_THRESH = (0.9, 0.99)
SPATIAL_COMPACT_DIMS = 2 * len(SPATIAL_SCALES) + 2 * len(COH_QUANTS) + 2 * len(COH_TAUS) + len(PERS_QUANTS) + len(PERS_THRESH)

def _win_relstd(m: torch.Tensor, frac: float) -> torch.Tensor:
    C, H, W = m.shape
    kh = max(2, round(H * frac))
    kw = max(2, round(W * frac))
    sh = max(1, kh // 4)
    sw = max(1, kw // 4)
    E = F.avg_pool2d(m.unsqueeze(0), (kh, kw), (sh, sw))[0]
    E2 = F.avg_pool2d((m * m).unsqueeze(0), (kh, kw), (sh, sw))[0]
    std_w = (E2 - E * E).clamp(min=0).sqrt()
    g = m.flatten(1).std(dim=1, unbiased=False).clamp(min=1e-08)
    return (std_w / g[:, None, None]).flatten(1)

def _coh_map(m: torch.Tensor) -> torch.Tensor:
    E = F.avg_pool2d(m.unsqueeze(0), 3, 1)[0]
    E2 = F.avg_pool2d((m * m).unsqueeze(0), 3, 1)[0]
    lstd = (E2 - E * E).clamp(min=0).sqrt()
    g = m.flatten(1).std(dim=1, unbiased=False).clamp(min=1e-08)
    return (lstd / g[:, None, None]).amax(dim=0)

class VmemMonitor:

    def __init__(self, model: nn.Module, selected: Optional[List[int]]=None, valid_frac: Optional[tuple]=None):
        self._v: Dict[int, List[torch.Tensor]] = {}
        self._spikes: Dict[int, List[torch.Tensor]] = {}
        self._hooks = []
        self._selected = selected
        self.valid_frac = valid_frac
        self._pers_acc: Dict[int, torch.Tensor] = {}
        self._pers_n = 0
        idx = 0
        for name, module in model.named_modules():
            if isinstance(module, MultiStepParametricLIFNode):
                if selected is None or idx in selected:
                    self._v[idx] = []
                    self._spikes[idx] = []
                    self._hooks.append(module.register_forward_hook(self._make_hook(idx)))
                idx += 1
        if not self._hooks:
            print('[VmemMonitor] WARNING: No MultiStepParametricLIFNode layers found!')
        else:
            print(f'[VmemMonitor] Hooked {len(self._hooks)} PLIF layer(s).')

    def _make_hook(self, idx: int):

        def hook(module, input, output):
            if not (hasattr(module, 'v') and module.v is not None):
                return
            v = module.v.detach().float()
            if v.ndim == 4:
                v = v.unsqueeze(1)
            elif v.ndim == 5:
                pass
            else:
                print(f'[VmemMonitor] layer {idx}: unexpected v.ndim={v.ndim}, skipping.')
                return
            self._v[idx].append(v)
            if isinstance(output, torch.Tensor):
                spikes = output.detach().float()
                if spikes.ndim == 4:
                    spikes = spikes.unsqueeze(1)
                elif spikes.ndim == 5:
                    if spikes.shape[0] == 1:
                        spikes = spikes.flatten(0, 1).unsqueeze(1)
                else:
                    return
                self._spikes[idx].append(spikes)
        return hook

    def reset(self):
        for k in self._v:
            self._v[k] = []
        for k in self._spikes:
            self._spikes[k] = []

    def set_valid_frac(self, valid_frac: tuple):
        self.valid_frac = valid_frac

    def new_sequence(self):
        self._pers_acc = {}
        self._pers_n = 0

    def collect_spikes(self) -> Dict[str, torch.Tensor]:
        rate_parts = []
        entropy_parts = []
        for idx in sorted(self._spikes.keys()):
            sp_list = self._spikes[idx]
            if not sp_list:
                continue
            S = torch.cat(sp_list, dim=1)
            p = S.mean(dim=(0, 3, 4))
            p_clip = torch.clamp(p, min=1e-08, max=1 - 1e-08)
            entropy = -p_clip * torch.log2(p_clip) - (1 - p_clip) * torch.log2(1 - p_clip)
            rate_parts.append(p.cpu())
            entropy_parts.append(entropy.cpu())
        if not rate_parts:
            device = 'cpu'
            for k in self._spikes:
                if self._spikes[k]:
                    device = self._spikes[k][0].device
                    break
            return {'spike_rate': torch.empty((0, 0), device=device), 'spike_entropy': torch.empty((0, 0), device=device)}
        return {'spike_rate': torch.cat(rate_parts, dim=-1), 'spike_entropy': torch.cat(entropy_parts, dim=-1)}

    def collect_phi(self) -> torch.Tensor:
        parts = []
        for idx in sorted(self._v.keys()):
            v_list = self._v[idx]
            if not v_list:
                continue
            V = torch.cat(v_list, dim=1)
            T, B, C, H, W = V.shape
            D = H * W
            V = V.view(T, B, C, D)
            mu = V.mean(0)
            var = V.var(0, unbiased=False).clamp(min=1e-08)
            diff = V - mu.unsqueeze(0)
            kurt = (diff ** 4).mean(0) / var ** 2 - 3.0
            mu_gap = mu.mean(-1)
            var_gap = var.mean(-1)
            kurt_gap = kurt.mean(-1)
            p = torch.cat([mu_gap, var_gap, kurt_gap], dim=-1)
            parts.append(p)
        if not parts:
            return torch.empty((0,))
        return torch.cat(parts, dim=-1)

    def _compact_spatial_stats(self, mu_map: torch.Tensor, var_map: torch.Tensor, idx: int) -> torch.Tensor:
        dev = mu_map.device
        vh_f, vw_f = self.valid_frac if self.valid_frac is not None else (1.0, 1.0)
        m_mu = mu_map[0]
        m_var = var_map[0]
        C, H, W = m_mu.shape
        vh = max(4, round(H * vh_f))
        vw = max(4, round(W * vw_f))
        m_mu = m_mu[:, :vh, :vw]
        m_var = m_var[:, :vh, :vw]
        vals = []
        for m in (m_mu, m_var):
            for frac in SPATIAL_SCALES:
                vals.append(_win_relstd(m, frac).mean(0).amin().reshape(1))
        coh_mu = _coh_map(m_mu)
        coh_var = _coh_map(m_var)
        for cmap in (coh_mu, coh_var):
            vals.append(torch.quantile(cmap.flatten(), torch.tensor(COH_QUANTS, device=dev)))
        for cmap in (coh_mu, coh_var):
            fc = cmap.flatten()
            vals.append(torch.stack([(fc < t).float().mean() for t in COH_TAUS]))
        ind = ((coh_mu < FLAT_TAU) & (coh_var < FLAT_TAU)).float()
        if idx not in self._pers_acc:
            self._pers_acc[idx] = torch.zeros_like(ind)
        self._pers_acc[idx] += ind
        R = (self._pers_acc[idx] / max(1, self._pers_n + 1)).flatten()
        vals.append(torch.quantile(R, torch.tensor(PERS_QUANTS, device=dev)))
        vals.append(torch.stack([(R > t).float().mean() for t in PERS_THRESH]))
        return torch.cat(vals).unsqueeze(0)

    def collect_phi_spatial(self) -> torch.Tensor:
        parts = []
        compact_parts = []
        for idx in sorted(self._v.keys()):
            v_list = self._v[idx]
            if not v_list:
                continue
            V = torch.cat(v_list, dim=1)
            T, B, C, H, W = V.shape
            D = H * W
            V = V.view(T, B, C, D)
            mu = V.mean(0)
            var = V.var(0, unbiased=False).clamp(min=1e-08)
            spatial_var = mu.var(-1, unbiased=False)
            s1 = var.sum(-1)
            s2 = (var ** 2).sum(-1).clamp(min=1e-20)
            spatial_pr = s1 ** 2 / (D * s2)
            parts.append(torch.cat([spatial_var, spatial_pr], dim=-1))
            compact_parts.append(self._compact_spatial_stats(mu.view(B, C, H, W), var.view(B, C, H, W), idx))
        if not parts:
            return torch.empty((0,))
        self._pers_n += 1
        return torch.cat(parts + compact_parts, dim=-1)

    def collect_phi_and_spatial(self):
        phi_parts = []
        sp_parts = []
        compact_parts = []
        for idx in sorted(self._v.keys()):
            v_list = self._v[idx]
            if not v_list:
                continue
            V = torch.cat(v_list, dim=1)
            T, B, C, H, W = V.shape
            D = H * W
            V = V.view(T, B, C, D)
            mu = V.mean(0)
            var = V.var(0, unbiased=False).clamp(min=1e-08)
            diff = V - mu.unsqueeze(0)
            kurt = (diff ** 4).mean(0) / var ** 2 - 3.0
            phi_parts.append(torch.cat([mu.mean(-1), var.mean(-1), kurt.mean(-1)], dim=-1))
            spatial_var = mu.var(-1, unbiased=False)
            s1 = var.sum(-1)
            s2 = (var ** 2).sum(-1).clamp(min=1e-20)
            spatial_pr = s1 ** 2 / (D * s2)
            sp_parts.append(torch.cat([spatial_var, spatial_pr], dim=-1))
            compact_parts.append(self._compact_spatial_stats(mu.view(B, C, H, W), var.view(B, C, H, W), idx))
        if not phi_parts:
            return (torch.empty((0,)), torch.empty((0,)))
        self._pers_n += 1
        return (torch.cat(phi_parts, dim=-1), torch.cat(sp_parts + compact_parts, dim=-1))

    def collect_temporal_gap(self) -> torch.Tensor:
        parts = []
        for idx in sorted(self._v.keys()):
            v_list = self._v[idx]
            if not v_list:
                continue
            V = torch.cat(v_list, dim=1)
            T, B, C, H, W = V.shape
            V_gap = V.mean(dim=(3, 4))
            parts.append(V_gap.cpu())
        if not parts:
            return torch.empty((0,))
        cat_gap = torch.cat(parts, dim=-1)
        return cat_gap.permute(1, 0, 2)

    def collect_temporal_phi(self, theta: float=1.0) -> torch.Tensor:
        parts = []
        for idx in sorted(self._v.keys()):
            v_list = self._v[idx]
            if not v_list:
                continue
            V = torch.cat(v_list, dim=1)
            T, B, C, H, W = V.shape
            if T < 2:
                continue
            V_scalar = V.mean(dim=(2, 3, 4))
            margin = theta - V_scalar
            m_mean = margin.mean(dim=0)
            m_min = margin.min(dim=0).values
            m_var = margin.var(dim=0, unbiased=False)
            dV = V_scalar[1:] - V_scalar[:-1]
            dV_mean = dV.abs().mean(dim=0)
            dV_var = dV.var(dim=0, unbiased=False)
            std = V_scalar.std(dim=0, unbiased=False).clamp(min=1e-08)
            Vc = V_scalar - V_scalar.mean(dim=0, keepdim=True)
            autocorr = (Vc[:-1] * Vc[1:]).mean(dim=0) / std ** 2
            fft_mag = torch.fft.rfft(V_scalar, dim=0).abs() ** 2
            total_e = fft_mag.sum(dim=0).clamp(min=1e-08)
            hf_e = fft_mag[max(1, T // 4):].sum(dim=0)
            hf_ratio = hf_e / total_e
            layer_feat = torch.stack([m_mean, m_min, m_var, dV_mean, dV_var, autocorr, hf_ratio], dim=1)
            parts.append(layer_feat)
        if not parts:
            device = 'cpu'
            for k in self._v:
                if self._v[k]:
                    device = self._v[k][0].device
                    break
            return torch.empty((0, 0), device=device)
        return torch.cat(parts, dim=1)

    def trajectories(self, n_samples: int=50) -> Dict[int, torch.Tensor]:
        out = {}
        for idx, v_list in self._v.items():
            if not v_list:
                continue
            V = torch.cat(v_list, dim=1).float()
            T, B, C, H, W = V.shape
            take = min(B, n_samples)
            D = C * H * W
            out[idx] = V[:, :take].reshape(T, take, D)
        return out

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        print('[VmemMonitor] All hooks removed.')
