"""Fresh clean-only fit of the submitted PCA-residual/deep/spatial MDD.

Uses the packaged submitted scorer, never the current radius-based default.
All geometry and calibration are estimated anew from the supplied clean pools.
"""
import pickle
from pathlib import Path

import numpy as np
import torch

from experiments.paper_mdd import MDD, DEVICE, maha_d2, assert_paper_mdd
from analysis.gpu_fit import ledoit_wolf_precision

EPS = 1e-9


def residual(model, phi):
    centered = (phi-model.mu_f)/model.sd_f-model.pca_mean
    projected = model._project(phi).astype(np.float64)
    return np.sqrt(np.maximum(np.sum(centered.astype(np.float64)**2, axis=1)
                              -np.sum(projected**2, axis=1), 0))


def fit_submitted(phi_fit, spatial_fit, phi_calib, spatial_calib, rank=64,
                  deep_cols=None, spatial_base=None):
    paper_contract = assert_paper_mdd()
    pf, sf, pc, sc = [np.asarray(x, np.float32) for x in (phi_fit, spatial_fit, phi_calib, spatial_calib)]
    if pf.ndim!=2 or pc.ndim!=2 or sf.ndim!=2 or sc.ndim!=2 or pf.shape[1]!=pc.shape[1] or sf.shape[1]!=sc.shape[1]:
        raise ValueError('Fitting/calibration descriptor dimensions must match')
    if len(pf)!=len(sf) or len(pc)!=len(sc):
        raise ValueError('Moment and spatial descriptor rows must align')
    if deep_cols is None:
        if pf.shape[1]!=2112:
            raise ValueError('Specify B2 columns explicitly for non-membrane descriptors')
        deep_cols = list(range(1344,2112))
    if spatial_base is None:
        if sf.shape[1]!=1488:
            raise ValueError('Specify dispersion-block size explicitly for non-membrane descriptors')
        spatial_base = 1408
    layers, remainder = divmod(sf.shape[1]-spatial_base,20)
    if layers<1 or remainder or spatial_base<1:
        raise ValueError('Spatial descriptor must contain dispersion and 20 organization features per map group')
    if rank<1 or rank>=pf.shape[1]:
        raise ValueError('PCA rank must retain fewer directions than the moment dimension')
    if len(pf) <= rank or len(pc) < 2:
        raise ValueError('Not enough clean fit/calibration frames for the fixed PCA rank')
    if not all(np.isfinite(x).all() for x in (pf, sf, pc, sc)):
        raise ValueError('Nonfinite clean descriptors')
    # __new__ avoids loading ANY historical fitted state from the packaged file.
    model = MDD.__new__(MDD)
    model.mu_f = pf.mean(0).astype(np.float32)
    model.sd_f = (pf.std(0)+EPS).astype(np.float32)
    standardized = torch.from_numpy((pf-model.mu_f)/model.sd_f).to(DEVICE)
    model.pca_mean = standardized.mean(0).cpu().numpy().astype(np.float32)
    with torch.no_grad():
        _, singular, vh = torch.linalg.svd(standardized-standardized.mean(0), full_matrices=False)
    model.pca_comps = vh[:rank].cpu().numpy().astype(np.float32)
    del standardized, vh, singular
    rf, rc = residual(model, pf), residual(model, pc)
    qmean, qstd = float(rf.mean()), float(rf.std()+EPS)
    normalized_cal = (rc-qmean)/qstd
    model.residual_calibration = dict(mu=qmean, sd=qstd, offset=float(normalized_cal.mean()),
                                      scale=float(normalized_cal.std()+EPS))
    model.l4_cols = list(deep_cols)
    deep = ledoit_wolf_precision(pf[:, model.l4_cols], op='Fresh MDD deepest-layer covariance')
    model.l4_mu = deep.location_.astype(np.float32)
    model.l4_P = deep.precision_.astype(np.float32)
    model.sp_base = spatial_base
    model.sp_mu_f = sf[:, :spatial_base].mean(0).astype(np.float32)
    model.sp_sd_f = (sf[:, :spatial_base].std(0)+EPS).astype(np.float32)
    spatial = ledoit_wolf_precision(model._std_spatial(sf), op='Fresh MDD spatial covariance')
    model.sp_mu = spatial.location_.astype(np.float32)
    model.sp_P = spatial.precision_.astype(np.float32)
    model.has_org = True
    compact = sf[:, spatial_base:].reshape(len(sf), layers, 20)
    model.org_fmu = compact[:, :, :16].mean(0).astype(np.float32)
    model.org_fsd = (compact[:, :, :16].std(0)+EPS).astype(np.float32)
    model.org_ref = np.sort(model._org_components(sf[:, spatial_base:]), axis=0)
    dcal = maha_d2(pc[:, model.l4_cols], model.l4_mu, model.l4_P, DEVICE)
    scal = maha_d2(model._std_spatial(sc), model.sp_mu, model.sp_P, DEVICE)
    model.l4_med = float(np.median(dcal))
    model.l4_mad = float(np.median(np.abs(dcal-model.l4_med))+EPS)
    model.sp_med = float(np.median(scal))
    model.sp_mad = float(np.median(np.abs(scal-model.sp_med))+EPS)
    terms = dict(l4=np.abs(dcal-model.l4_med)/model.l4_mad,
                 spatial=np.abs(scal-model.sp_med)/model.sp_mad,
                 org=model._org_score(sc[:, spatial_base:]))
    model.calibration = {name: (float(value.mean()), float(value.std()+EPS)) for name, value in terms.items()}
    diagnostic = dict(fit_frames=len(pf), calibration_frames=len(pc), pca_rank=rank,
                      paper_mdd_contract=paper_contract,
                      moment_dimension=pf.shape[1], spatial_dimension=sf.shape[1],
                      spatial_dispersion_dimension=spatial_base, organization_groups=layers,
                      b2_columns=list(deep_cols),
                      constant_moment_dimensions=int(np.count_nonzero(pf.std(0)==0)),
                      constant_spatial_dimensions=int(np.count_nonzero(sf[:, :spatial_base].std(0)==0)),
                      residual_fit_mean=qmean, residual_fit_std=qstd,
                      residual_calibration=model.residual_calibration,
                      deep_calibration_median=model.l4_med, deep_calibration_mad=model.l4_mad,
                      spatial_calibration_median=model.sp_med, spatial_calibration_mad=model.sp_mad,
                      branch_calibration=model.calibration)
    return model, diagnostic


def save_model(model, path):
    with Path(path).open('wb') as file:
        pickle.dump(model.__dict__, file, protocol=4)


def score_fixed(model, phi, spatial):
    parts = []
    for start in range(0, len(phi), 512):
        n = min(512, len(phi)-start)
        p = np.pad(phi[start:start+n], ((0, 512-n), (0, 0)))
        s = np.pad(spatial[start:start+n], ((0, 512-n), (0, 0)))
        scores = model.score_branches(p, s)
        parts.append({name: values[:n] for name, values in scores.items()})
    result = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise RuntimeError('Nonfinite fresh MDD scores')
    return result
