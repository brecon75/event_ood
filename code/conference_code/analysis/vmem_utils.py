import sys
import numpy as np
import torch
from pathlib import Path
_HERE = Path(__file__).resolve().parent
from vmem_benchmark import benchmark_config as cfg
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
LAYER_SPECS = [{'name': 'SNN Block 1', 'idx': 0, 'C': 64}, {'name': 'SNN Block 2', 'idx': 1, 'C': 128}, {'name': 'SNN Block 3', 'idx': 2, 'C': 256}, {'name': 'SNN Block 4', 'idx': 3, 'C': 256}]
_off = 0
for _s in LAYER_SPECS:
    _s['phi_start'] = _off
    _s['mu_end'] = _off + _s['C']
    _s['var_end'] = _off + 2 * _s['C']
    _s['phi_end'] = _off + 3 * _s['C']
    _off = _s['phi_end']
TOTAL_PHI_DIM = _off
MAX_FIT_SAMPLES = 3000
PLIF_THETA = 1.0
FAST_MODE = '--fast' in sys.argv
TRAIN_RATIO = getattr(cfg, 'CLEAN_TRAIN_RATIO', 0.7)
TABLE_DIR = cfg.OUTPUT_DIR / 'tables'

def load_pt(path, mmap: bool=True):
    try:
        return torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    except (RuntimeError, ValueError, TypeError):
        return torch.load(path, map_location='cpu', weights_only=True)

def atomic_save(obj, path):
    tmp = path.with_name(f'_tmp_{path.name}')
    torch.save(obj, tmp)
    tmp.replace(path)

def materialize_f32(t) -> np.ndarray:
    return np.array(t.numpy(), dtype=np.float32)
_SEQ_LENS_CACHE = {}

def split_boundary(n: int, train_ratio: float=TRAIN_RATIO, seq_lens=None) -> int:
    cut = int(n * train_ratio)
    if seq_lens:
        edges = np.cumsum(seq_lens)
        if edges[-1] == n and len(edges) > 1:
            interior = edges[:-1]
            cut = int(interior[np.argmin(np.abs(interior - cut))])
    if n > 1:
        cut = max(1, min(cut, n - 1))
    else:
        cut = n
    return cut

def split_boundaries(n: int, fracs, seq_lens):
    fracs = list(fracs)
    if abs(sum(fracs) - 1.0) > 1e-06:
        raise ValueError(f'fracs must sum to 1, got {sum(fracs)}')
    if not seq_lens or int(np.sum(seq_lens)) != n:
        raise ValueError('split_boundaries requires seq_lens summing to n (no leak-safe fallback)')
    edges = np.cumsum(seq_lens)
    interior = edges[:-1]
    targets = np.cumsum(fracs)[:-1] * n
    cuts, prev = ([], 0)
    for t in targets:
        remaining = interior[interior > prev]
        if len(remaining) == 0:
            raise ValueError('not enough sequences to honor every split')
        cut = int(remaining[np.argmin(np.abs(remaining - t))])
        cuts.append(cut)
        prev = cut
    return cuts
POOL_NAMES = ['fit', 'calib', 'sensitivity', 'final']
POOL_FRACS = [0.5, 0.1, 0.1, 0.3]

def pool_ranges(n: int, seq_lens):
    bounds = [0] + split_boundaries(n, POOL_FRACS, seq_lens) + [n]
    return {name: (bounds[i], bounds[i + 1]) for i, name in enumerate(POOL_NAMES)}

def pool_slice(arr, seq_lens, pool: str):
    a, b = pool_ranges(len(arr), seq_lens)[pool]
    return arr[a:b]

def split_train_eval(arr, train_ratio: float=TRAIN_RATIO, seq_lens=None):
    cut = split_boundary(len(arr), train_ratio, seq_lens)
    return (arr[:cut], arr[cut:])

def held_out_eval(arr, train_ratio: float=TRAIN_RATIO, seq_lens=None):
    return split_train_eval(arr, train_ratio, seq_lens)[1]

def load_phi_seq_lens(run_name: str='clean', artifact_dir=None):
    f = (artifact_dir or cfg.PHI_DIR) / f'{run_name}.pt'
    ck = str(f)
    if ck in _SEQ_LENS_CACHE:
        return _SEQ_LENS_CACHE[ck]
    if not f.exists():
        return None
    try:
        d = load_pt(f)
        sl = d.get('seq_lens', None)
    except Exception:
        sl = None
    _SEQ_LENS_CACHE[ck] = sl
    return sl

def load_phi_spatial(run_name: str='clean'):
    f = cfg.PHI_DIR / f'{run_name}.pt'
    if not f.exists():
        return None
    try:
        d = load_pt(f)
        ps = d.get('phi_spatial', None)
        return materialize_f32(ps) if ps is not None else None
    except Exception:
        return None

def seq_lens_after_cut(seq_lens, cut):
    if not seq_lens:
        return None
    out = []
    start = 0
    for L in seq_lens:
        end = start + L
        if end <= cut:
            start = end
            continue
        out.append(end - max(start, cut))
        start = end
    return out or None

def aggregate_by_seq(scores, seq_lens):
    scores = np.asarray(scores)
    if not seq_lens or int(np.sum(seq_lens)) != len(scores):
        return None
    out, start = ([], 0)
    for L in seq_lens:
        out.append(float(scores[start:start + L].mean()))
        start += L
    return np.asarray(out)

class LazyPhiDict:

    def __init__(self, cache_size: int=3):
        from collections import OrderedDict
        self._cache = OrderedDict()
        self._cache_size = max(1, cache_size)
        self._available = {f.stem: f for f in sorted(cfg.PHI_DIR.glob('*.pt'))}
        self._seq_lens = {}
        self.fast_mode = FAST_MODE

    def __contains__(self, key):
        return key in self._available

    def __len__(self):
        return len(self._available)

    def __getitem__(self, key):
        if key not in self._available:
            raise KeyError(key)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        f = self._available[key]
        try:
            d = load_pt(f)
            arr = materialize_f32(d['phi'])
            self._seq_lens[key] = d.get('seq_lens', None)
            del d
            if self.fast_mode:
                rng = np.random.default_rng(42)
                n = min(len(arr), 2000)
                arr = arr[np.sort(rng.choice(len(arr), n, replace=False))]
                self._seq_lens[key] = None
            self._cache[key] = arr
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return arr
        except Exception as e:
            print(f'[!] Could not load {f.name}: {e}')
            raise e

    def get_seq_lens(self, key):
        if key not in self._seq_lens and key in self:
            self[key]
        return self._seq_lens.get(key, None)

    def get_phi_spatial(self, key):
        if key not in self._available or self.fast_mode:
            return None
        try:
            d = load_pt(self._available[key])
            ps = d.get('phi_spatial', None)
            return materialize_f32(ps) if ps is not None else None
        except Exception:
            return None

    def keys(self):
        return self._available.keys()

    def __iter__(self):
        return iter(self._available)

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default

def load_all_temporal_phi():
    out = {}
    tdir = cfg.OUTPUT_DIR / 'temporal_phi'
    if not tdir.exists():
        return out
    for f in sorted(tdir.glob('*.pt')):
        try:
            d = torch.load(f, map_location='cpu', weights_only=True)
            out[d['run']] = d['temporal_phi'].float().numpy()
        except Exception as e:
            print(f'[!] Could not load temporal phi {f.name}: {e}')
    return out

def load_traj_as_temporal_phi(run_name: str, theta: float=PLIF_THETA) -> np.ndarray:
    p = cfg.TRAJ_DIR / f'{run_name}.pt'
    if not p.exists():
        return None
    try:
        data = torch.load(p, map_location='cpu', weights_only=True)
        trajs = data['trajs']
        parts = []
        for idx in sorted(trajs.keys()):
            V = trajs[idx]
            T, B, D = V.shape
            if T < 2:
                continue
            V_scalar = V.float().mean(-1)
            margin = theta - V_scalar
            m_mean = margin.mean(0)
            m_min = margin.min(0).values
            m_var = margin.var(0)
            dV = V_scalar[1:] - V_scalar[:-1]
            dV_mean = dV.abs().mean(0)
            dV_var = dV.var(0)
            std = V_scalar.std(0).clamp(min=1e-08)
            Vc = V_scalar - V_scalar.mean(0, keepdim=True)
            autocorr = (Vc[:-1] * Vc[1:]).mean(0) / std ** 2
            fft_mag = torch.fft.rfft(V_scalar, dim=0).abs() ** 2
            total_e = fft_mag.sum(0).clamp(min=1e-08)
            hf_e = fft_mag[max(1, T // 4):].sum(0)
            hf_ratio = hf_e / total_e
            layer_feat = torch.stack([m_mean, m_min, m_var, dV_mean, dV_var, autocorr, hf_ratio], dim=1)
            parts.append(layer_feat)
        if not parts:
            return None
        return torch.cat(parts, dim=1).numpy()
    except Exception as e:
        print(f'  [!] Failed to compute temporal phi from trajectory {run_name}: {e}')
        return None

def _valid_layers(phi_dim):
    return [s for s in LAYER_SPECS if s['phi_start'] < phi_dim]

def slice_phi_layer(phi: np.ndarray, layer_idx: int) -> np.ndarray:
    spec = LAYER_SPECS[layer_idx]
    start = spec['phi_start']
    end = min(spec['phi_end'], phi.shape[1])
    if start >= phi.shape[1]:
        return phi[:, :0]
    return phi[:, start:end]

def slice_phi_stat(phi: np.ndarray, stat: str) -> np.ndarray:
    if stat not in ('mu', 'var', 'kurtosis'):
        raise ValueError(f"Unknown phi stat '{stat}'; expected mu/var/kurtosis")
    parts = []
    for spec in _valid_layers(phi.shape[1]):
        s, C = (spec['phi_start'], spec['C'])
        layer_phi = phi[:, s:min(spec['phi_end'], phi.shape[1])]
        lc = layer_phi.shape[1]
        if stat == 'mu':
            parts.append(layer_phi[:, :min(C, lc)])
        elif stat == 'var':
            parts.append(layer_phi[:, min(C, lc):min(2 * C, lc)])
        elif stat == 'kurtosis':
            parts.append(layer_phi[:, min(2 * C, lc):min(3 * C, lc)])
    return np.concatenate(parts, axis=1) if parts else phi[:, :0]

def auroc_fpr95(y_true: np.ndarray, y_score: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return (float('nan'), float('nan'))
    auroc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = int(np.argmax(tpr >= 0.95))
    fpr95 = float(fpr[idx])
    return (float(auroc), fpr95)

def calc_fpr95(y_true: np.ndarray, y_score: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return float('nan')
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = int(np.argmax(tpr >= 0.95))
    return float(fpr[idx])

def auroc_aupr_fpr95(clean_scores: np.ndarray, corrupt_scores: np.ndarray):
    y_true = np.concatenate([np.zeros(len(clean_scores)), np.ones(len(corrupt_scores))])
    y_score = np.concatenate([clean_scores, corrupt_scores])
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return (float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score)), calc_fpr95(y_true, y_score))
    except Exception:
        return None

def _get_present(all_phi, corruptions=None, severities=None):
    corruptions = corruptions or cfg.CORRUPTIONS
    severities = severities or cfg.SEVERITIES
    return [c for c in corruptions if any((f'{c}_L{s}' in all_phi for s in severities))]

def _subsample(arr: np.ndarray, n: int=MAX_FIT_SAMPLES) -> np.ndarray:
    if FAST_MODE:
        cap = min(n if n is not None else len(arr), 500)
        if len(arr) <= cap:
            return arr
        rng = np.random.default_rng(42)
        return arr[rng.choice(len(arr), cap, replace=False)]
    return arr
GMM_FIT_SAMPLES = 20000
OCSVM_FIT_SAMPLES = 20000

def _cap_subset(arr: np.ndarray, n: int=GMM_FIT_SAMPLES, seed: int=42) -> np.ndarray:
    if FAST_MODE:
        n = min(n if n is not None else len(arr), 500)
    if n is None or len(arr) <= n:
        return arr
    rng = np.random.default_rng(seed)
    return arr[rng.choice(len(arr), n, replace=False)]

def device_for(op: str, verbose: bool=True) -> str:
    if torch.cuda.is_available():
        if verbose:
            print(f'  [GPU] {op}', flush=True)
        return 'cuda'
    if verbose:
        print(f'  [CPU] {op}', flush=True)
    return 'cpu'
_VRAM_CHUNK_FRAC = 0.25
_CHUNK_ROW_CAP = 131072

def set_vram_chunk_frac(frac: float):
    global _VRAM_CHUNK_FRAC, _CHUNK_ROW_CAP
    _VRAM_CHUNK_FRAC = max(0.05, min(0.95, float(frac)))
    _CHUNK_ROW_CAP = int(131072 * max(1.0, _VRAM_CHUNK_FRAC / 0.25))

def query_chunk_rows(n_ref: int, device, frac: float=None, bytes_per_cell: int=4) -> int:
    if str(device) != 'cuda' or not torch.cuda.is_available():
        return 50000
    frac = _VRAM_CHUNK_FRAC if frac is None else frac
    try:
        free, _ = torch.cuda.mem_get_info()
        rows = int(free * frac / (max(1, n_ref) * bytes_per_cell))
        return int(np.clip(rows, 256, _CHUNK_ROW_CAP))
    except Exception:
        return 8192

def chunked_apply(fn, X, device, n_ref: int=1, init_chunk: int=None, min_chunk: int=128):
    is_np = isinstance(X, np.ndarray)
    Xt = torch.from_numpy(X) if is_np else X
    N = Xt.shape[0]
    chunk = init_chunk or query_chunk_rows(n_ref, device)
    out, i = ([], 0)
    while i < N:
        end = min(i + chunk, N)
        sub = Xt[i:end].to(device)
        try:
            r = fn(sub)
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            del sub
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if chunk <= min_chunk:
                raise
            chunk = max(min_chunk, chunk // 2)
            continue
        out.append(r.detach().to('cpu'))
        del sub
        i = end
    if out:
        res = torch.cat(out, dim=0)
    else:
        try:
            res = fn(Xt[:0].to(device)).detach().to('cpu')
        except Exception:
            res = torch.empty((0,))
    return res.numpy() if is_np else res

def maha_d2(x, mu, P, device):
    mu_t = torch.from_numpy(np.ascontiguousarray(mu, dtype=np.float32)).to(device)
    P_t = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).to(device)

    def fn(chunk):
        d = chunk - mu_t
        return (d @ P_t * d).sum(dim=1)
    return chunked_apply(fn, np.ascontiguousarray(x, dtype=np.float32), device, n_ref=P_t.shape[0])

def knn_score(ref, k, X, device, ref_block: int=16384, init_query: int=None, min_chunk: int=128, reduce: str='mean'):
    if reduce not in ('mean', 'kth'):
        raise ValueError(f"reduce must be 'mean' or 'kth', got {reduce!r}")
    ref_cpu = torch.from_numpy(np.ascontiguousarray(ref, dtype=np.float32))
    n_ref = ref_cpu.shape[0]
    k = max(1, min(k, n_ref))
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    N = Xt.shape[0]
    qchunk = init_query or query_chunk_rows(min(n_ref, ref_block), device)
    out, i = ([], 0)
    while i < N:
        end = min(i + qchunk, N)
        try:
            q = Xt[i:end].to(device)
            best = None
            for j in range(0, n_ref, ref_block):
                rb = ref_cpu[j:j + ref_block].to(device)
                dm = torch.cdist(q, rb)
                if best is not None:
                    dm = torch.cat([best, dm], dim=1)
                kk = min(k, dm.shape[1])
                best, _ = torch.topk(dm, kk, largest=False, dim=1)
                del rb, dm
            reduced = best.max(dim=1).values if reduce == 'kth' else best.mean(dim=1)
            out.append(reduced.to('cpu'))
            del q, best
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if qchunk <= min_chunk:
                raise
            qchunk = max(min_chunk, qchunk // 2)
            continue
        i = end
    return torch.cat(out).numpy() if out else np.empty((0,), dtype=np.float32)
