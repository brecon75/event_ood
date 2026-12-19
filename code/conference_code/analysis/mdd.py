"""MDD: B1 PCA residual, B2 deep layer, B3 spatial deviation."""
import pickle
from pathlib import Path
import numpy as np
import torch
from analysis.vmem_utils import chunked_apply, device_for, maha_d2
DEVICE = device_for('MDD')
SP_COMPACT_PER_LAYER = 20
_ORG_FLAT_SIGNS = np.array([-1] * 10 + [1] * 6, np.float32)
_ORG_PERSFRAC = slice(18, 20)

class MDD:
    def __init__(self, model_path=None):
        path = model_path or Path(__file__).resolve().parents[1] / 'models/mdd.pkl'
        with Path(path).open('rb') as file:
            self.__dict__.update(pickle.load(file))

    def score_branches(self, phi, phi_spatial):
        phi = np.asarray(phi, np.float32)
        spatial = np.asarray(phi_spatial, np.float32)
        z = (phi - self.mu_f) / self.sd_f - self.pca_mean
        projected = self._project(phi).astype(np.float64)
        energy = np.sum(z.astype(np.float64) ** 2, axis=1)
        residual = np.sqrt(np.maximum(energy - np.sum(projected ** 2, axis=1), 0))
        q = self.residual_calibration
        b1 = ((residual - q['mu']) / q['sd'] - q['offset']) / q['scale']
        deep = maha_d2(phi[:, self.l4_cols], self.l4_mu, self.l4_P, DEVICE)
        deep = np.abs(deep - self.l4_med) / self.l4_mad
        dispersion = maha_d2(self._std_spatial(spatial), self.sp_mu, self.sp_P, DEVICE)
        dispersion = np.abs(dispersion - self.sp_med) / self.sp_mad
        mean, scale = self.calibration['l4']
        b2 = (deep - mean) / scale
        mean, scale = self.calibration['spatial']
        b3 = (dispersion - mean) / scale
        if self.has_org:
            mean, scale = self.calibration['org']
            organization = (self._org_score(spatial[:, self.sp_base:]) - mean) / scale
            b3 = np.maximum(b3, organization)
        return dict(B1=b1, B2=b2, B3=b3, fused=np.maximum.reduce([b1, b2, b3]))

    def score(self, phi, phi_spatial):
        return self.score_branches(phi, phi_spatial)['fused']


    def _project(self, x):
        mean_t = torch.from_numpy(self.pca_mean).to(DEVICE)
        comps_t = torch.from_numpy(self.pca_comps).to(DEVICE)
        mu_f_t = torch.from_numpy(self.mu_f).to(DEVICE)
        sd_f_t = torch.from_numpy(self.sd_f).to(DEVICE)

        def fn(c):
            cs = (c - mu_f_t) / sd_f_t
            return (cs - mean_t) @ comps_t.T
        return chunked_apply(fn, np.ascontiguousarray(x, np.float32), DEVICE, n_ref=comps_t.shape[1])

    @staticmethod
    def _sanitize_spatial(ps):
        return np.nan_to_num(np.asarray(ps, np.float32), posinf=3e+38, neginf=-3e+38)

    def _std_spatial(self, ps):
        return (self._sanitize_spatial(ps)[:, :self.sp_base] - self.sp_mu_f) / self.sp_sd_f

    def _org_components(self, compact):
        compact = np.asarray(compact, np.float32)
        N = len(compact)
        L = compact.shape[1] // SP_COMPACT_PER_LAYER
        blocks = compact.reshape(N, L, SP_COMPACT_PER_LAYER)
        pf = blocks[:, :, _ORG_PERSFRAC].min(axis=2)
        z = _ORG_FLAT_SIGNS * (blocks[:, :, :16] - self.org_fmu) / self.org_fsd
        return np.concatenate([pf, z.reshape(N, -1).max(1, keepdims=True)], axis=1)

    def _org_score(self, compact):
        C = self._org_components(compact)
        Nf = len(self.org_ref)
        p = np.empty_like(C)
        for j in range(C.shape[1]):
            lo = np.searchsorted(self.org_ref[:, j], C[:, j], side='left')
            hi = np.searchsorted(self.org_ref[:, j], C[:, j], side='right')
            p[:, j] = (lo + hi) / (2.0 * Nf)
        return p.max(axis=1)
