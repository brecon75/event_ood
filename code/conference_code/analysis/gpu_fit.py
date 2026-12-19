import sys
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import pinvh
from analysis.vmem_utils import device_for, query_chunk_rows

def _precision(cov_t):
    return pinvh(cov_t.cpu().numpy())

def _streamed_moments(X, device, want_x4=False):
    Xnp = np.ascontiguousarray(X, dtype=np.float32)
    N, d = Xnp.shape
    chunk = max(256, query_chunk_rows(2 * d, device))
    colsum = torch.zeros(d, dtype=torch.float64, device=device)
    for i in range(0, N, chunk):
        cb = torch.from_numpy(Xnp[i:i + chunk]).to(device)
        colsum += cb.sum(0, dtype=torch.float64)
        del cb
    mu = colsum / N
    mu32 = mu.to(torch.float32)
    Gc = torch.zeros(d, d, dtype=torch.float64, device=device)
    sum_x4 = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(0, N, chunk):
        cb = torch.from_numpy(Xnp[i:i + chunk]).to(device)
        cbc = cb - mu32
        Gc += (cbc.T @ cbc).to(torch.float64)
        if want_x4:
            cb64 = cb.to(torch.float64) - mu
            sq = (cb64 * cb64).sum(1)
            sum_x4 += (sq * sq).sum()
        del cb, cbc
    return (mu, Gc, sum_x4) if want_x4 else (mu, Gc)

class CovResult:

    def __init__(self, location_, precision_):
        self.location_ = location_
        self.precision_ = precision_

def empirical_precision(X, op='empirical covariance (MLE)'):
    device = device_for(op)
    mu, Gc = _streamed_moments(X, device)
    n = len(X)
    S = Gc / n
    return CovResult(mu.cpu().numpy(), _precision(S))

def ledoit_wolf_precision(X, op='Ledoit-Wolf covariance'):
    device = device_for(op)
    n, d = X.shape
    mu_vec, Gc, beta_ = _streamed_moments(X, device, want_x4=True)
    trace_S = torch.trace(Gc) / n
    mu = trace_S / d
    delta_ = (Gc * Gc).sum() / (n * n)
    beta = 1.0 / (d * n) * (beta_ / n - delta_)
    delta = (delta_ - 2.0 * mu * trace_S + d * mu * mu) / d
    beta = torch.minimum(beta, delta)
    shrinkage = torch.zeros((), dtype=torch.float64, device=device) if float(beta) == 0 else beta / delta
    cov = (1.0 - shrinkage) * (Gc / n)
    cov.diagonal().add_(shrinkage * mu)
    return CovResult(mu_vec.cpu().numpy(), _precision(cov))

class GpuPCA:

    def __init__(self, mean_, components_):
        self.mean_ = mean_
        self.components_ = components_
        self.n_components_ = components_.shape[0]

    @classmethod
    def fit(cls, X, n_components, op='PCA (Gram eigh)'):
        device = device_for(op)
        mu, Gc = _streamed_moments(X, device)
        d = Gc.shape[0]
        k = max(1, min(n_components, len(X), d))
        _, evecs = torch.linalg.eigh(Gc)
        comps = evecs[:, d - k:].flip(1).T.contiguous()
        comps = comps.cpu().numpy().astype(np.float32)
        signs = np.sign(comps[np.arange(k), np.argmax(np.abs(comps), axis=1)])
        signs[signs == 0] = 1.0
        comps *= signs[:, None]
        return cls(mu.cpu().numpy().astype(np.float32), comps)

    def transform(self, X):
        device = device_for('PCA transform', verbose=False)
        mean = torch.from_numpy(self.mean_).to(device)
        comps = torch.from_numpy(self.components_).to(device)
        Xnp = np.ascontiguousarray(X, dtype=np.float32)
        N = Xnp.shape[0]
        chunk = max(256, query_chunk_rows(comps.shape[0], device))
        out = np.empty((N, comps.shape[0]), dtype=np.float32)
        for i in range(0, N, chunk):
            cb = torch.from_numpy(Xnp[i:i + chunk]).to(device)
            out[i:i + chunk] = ((cb - mean) @ comps.T).cpu().numpy()
            del cb
        return out

def logreg_fit(X, y, op='logistic regression', l2=1.0, max_iter=1000):
    device = device_for(op)
    Xnp = np.ascontiguousarray(X, dtype=np.float32)
    ynp = np.ascontiguousarray(y, dtype=np.float32)
    N, d = Xnp.shape
    chunk = max(256, query_chunk_rows(2 * d, device))
    w = torch.zeros(d, device=device, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, device=device, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-07, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        with torch.no_grad():
            loss = torch.zeros((), dtype=torch.float64, device=device)
            gw = torch.zeros_like(w)
            gb = torch.zeros_like(b)
            for i in range(0, N, chunk):
                xb = torch.from_numpy(Xnp[i:i + chunk]).to(device).double()
                yb = torch.from_numpy(ynp[i:i + chunk]).to(device).double()
                z = xb @ w + b
                loss += (torch.clamp(z, min=0) - z * yb + torch.log1p(torch.exp(-torch.abs(z)))).sum()
                p = torch.sigmoid(z)
                gw += xb.T @ (p - yb)
                gb += (p - yb).sum()
                del xb, yb, z, p
            loss += 0.5 / l2 * (w * w).sum()
            w.grad = gw + w / l2
            b.grad = gb.reshape(1)
        return loss
    opt.step(closure)
    w_np = w.detach().cpu().numpy()
    b_np = float(b.detach().cpu().numpy()[0])

    class _LR:

        def __init__(self, w, b):
            self.coef_ = w[None, :]
            self.intercept_ = np.array([b])

        def predict_proba(self, Xq):
            z = np.asarray(Xq, dtype=np.float64) @ w_np + b_np
            p1 = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
            return np.stack([1.0 - p1, p1], axis=1)
    return _LR(w_np, b_np)
