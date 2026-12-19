"""Saved-descriptor factor grid and submitted-MDD final-normalization ablation.

Diagnostic common scorer is clean-standardized Ledoit-Wolf Mahalanobis, not
relabeled as the submitted MDD. No neural inference or corruption tuning.
"""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from analysis.gpu_fit import ledoit_wolf_precision
from experiments.paper_mdd import MDD,maha_d2,assert_paper_mdd
from experiments.scripts.run_input_full_sequences import windows,save_csv,sha

TRAINED=ROOT/'artifacts/runs/revision/trained_representations_full_sequences'
INPUT=ROOT/'artifacts/runs/revision/input_full_sequences'
RANDOM=ROOT/'artifacts/runs/revision/free_rider_full_sequences'
OUT=ROOT/'artifacts/runs/revision/factor_ablation'
MODES=('input','random','membrane','spike','ann')
BLOCKS=('moments','spatial','combined')
WIDTHS=(1,64,128)
EPS=1e-9


def features(mode,sid,family='clean',severity=0,trained_bank=None,input_bank=None):
    if mode=='input':
        if input_bank is not None:
            lane=CONDITIONS.index([family,severity])
            return input_bank['phi'][:,lane],input_bank['spatial'][:,lane]
        with np.load(INPUT/'features'/f'{sid}_clean.npz') as b:
            return b['phi'],b['spatial']
    if mode=='random':
        with np.load(RANDOM/'random/features'/f'{sid}_{family}_L{severity}.npz') as b:
            return b['phi'],b['spatial']
    if trained_bank is not None:
        return trained_bank[mode+'_phi'],trained_bank[mode+'_spatial']
    with np.load(TRAINED/'features'/f'{sid}_{family}_L{severity}.npz') as b:
        return b[mode+'_phi'],b[mode+'_spatial']


def block(p,s,name):
    if name=='moments': return p
    if name=='spatial': return s
    if name=='combined': return np.concatenate((p,s),axis=1)
    raise ValueError(name)


def distance(model,x):
    """Fixed 512-row CUDA score shape; geometry cached for all conditions."""
    select=model['columns']
    mu=torch.as_tensor(model['mu'],device='cuda')
    sd=torch.as_tensor(model['sd'],device='cuda')
    location=torch.as_tensor(model['location'],device='cuda')
    precision=torch.as_tensor(model['precision'],device='cuda')
    out=[]
    with torch.inference_mode():
        for at in range(0,len(x),512):
            n=min(512,len(x)-at)
            xb=np.ascontiguousarray(x[at:at+n,select],np.float32)
            if n<512: xb=np.pad(xb,((0,512-n),(0,0)))
            z=(torch.from_numpy(xb).cuda()-mu)/sd-location
            d=((z@precision)*z).sum(1)[:n].cpu().numpy()
            assert np.isfinite(d).all()
            if d.min() < -1e-3:
                raise AssertionError(f'Negative squared distance {d.min()}')
            out.append(np.maximum(d,0))
    return np.concatenate(out)


def fit_geometry(x,cal):
    # Exact constant columns provide no information and destabilize estimates.
    # Mask uses fit data only and is shared between both orientation rules.
    columns=np.flatnonzero(np.ptp(x,axis=0)>0)
    assert len(columns)>0
    xf=np.ascontiguousarray(x[:,columns],np.float32)
    mu=xf.mean(0,dtype=np.float64).astype(np.float32)
    sd=(xf.std(0,dtype=np.float64)+EPS).astype(np.float32)
    standardized=(xf-mu)/sd
    cov=ledoit_wolf_precision(standardized,op=f'Common scorer LW covariance D={len(columns)}')
    result=dict(columns=columns,mu=mu,sd=sd,location=cov.location_.astype(np.float32),
                precision=cov.precision_.astype(np.float32),original_dimension=x.shape[1])
    d=distance(result,cal)
    result['cal_median']=float(np.median(d))
    result['cal_mad']=float(np.median(np.abs(d-result['cal_median']))+EPS)
    return result


def orientations(model,d):
    z=(d.astype(np.float64)-model['cal_median'])/model['cal_mad']
    # Same geometry and calibration references; only absolute value changes.
    return {'upper_tail':z,'two_sided':np.abs(z)}


def paper_path(mode):
    if mode=='input': return INPUT/'input_mdd_pca3.pkl'
    if mode=='random': return RANDOM/'random/mdd.pkl'
    return TRAINED/mode/'mdd.pkl'


def paper_scores(mode,sid):
    directory=INPUT if mode=='input' else RANDOM/'random' if mode=='random' else TRAINED/mode
    with np.load(directory/'scores'/f'{sid}.npz') as b:
        return {k:b[k] for k in b.files}


def fusion_without_final_standardization(model,spatial,saved):
    """Undo final clean mean/std only; preserve all earlier fitted transforms.

    B1 retains fit-residual standardization, B2/spatial retain two-sided
    clean median/MAD, organization retains its fitted ECDF. Since saved B3
    merges dispersion and organization with different scales, recompute those
    two terms from fixed original geometry and verify their standardized max.
    """
    b1=saved['B1']*model.residual_calibration['scale']+model.residual_calibration['offset']
    mean,sd=model.calibration['l4']
    b2=saved['B2']*sd+mean
    raw_sp,raw_org,restored_b3=[],[],[]
    for at in range(0,len(spatial),512):
        n=min(512,len(spatial)-at)
        s=np.pad(spatial[at:at+n],((0,512-n),(0,0)))
        d=maha_d2(model._std_spatial(s),model.sp_mu,model.sp_P,'cuda')[:n]
        sp=np.abs(d-model.sp_med)/model.sp_mad
        org=model._org_score(s[:,model.sp_base:])[:n]
        a,b=model.calibration['spatial'];norm_sp=(sp-a)/b
        a,b=model.calibration['org'];norm_org=(org-a)/b
        restored_b3.append(np.maximum(norm_sp,norm_org))
        raw_sp.append(sp);raw_org.append(org)
    restored=np.concatenate(restored_b3)
    np.testing.assert_allclose(restored,saved['B3'],rtol=1e-5,atol=1e-4)
    original=np.maximum.reduce([saved['B1'],saved['B2'],saved['B3']])
    np.testing.assert_array_equal(original,saved['fused'])
    return np.maximum.reduce([b1,b2,np.concatenate(raw_sp),np.concatenate(raw_org)]),float(np.max(np.abs(restored-saved['B3'])))


def auc(neg,pos):
    value=float(roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg,pos]))
    ordered=np.sort(neg)
    independent=float(np.mean((np.searchsorted(ordered,pos,side='left')+np.searchsorted(ordered,pos,side='right'))/(2*len(neg))))
    assert abs(value-independent)<1e-12
    return value


def report(protocol):
    metrics=[]
    original_diffs=[]
    for sid in protocol['pools']['final']:
        with np.load(OUT/'scores'/f'{sid}.npz') as bank:
            for mode in MODES:
                keys=[(f'{mode}_{b}_{o}',b,o,'common_mahalanobis') for b in BLOCKS for o in ('upper_tail','two_sided')]
                keys += [(f'{mode}_mdd_{variant}','paper_full',variant,'submitted_mdd') for variant in ('standardized','no_final_standardization')]
                for key,featureset,rule,scorer in keys:
                    values=bank[key]
                    for lane,(family,severity) in enumerate(CONDITIONS[1:],1):
                        for w in WIDTHS:
                            neg,pos=windows(values[0],w),windows(values[lane],w)
                            metrics.append(dict(mode=mode,features=featureset,rule=rule,scorer=scorer,recording=sid,
                                                family=family,severity=severity,window=w,auroc=auc(neg,pos)))
    save_csv(OUT/'within_recording_auroc.csv',metrics)
    lookup={(r['mode'],r['features'],r['rule'],r['recording'],r['family'],r['severity'],r['window']):r['auroc'] for r in metrics}
    ids=protocol['pools']['final']
    draws=np.random.default_rng(42).integers(0,len(ids),(2000,len(ids)))
    selections=[('ALL',0)]+[('MACRO',s) for s in range(1,6)]+[tuple(c) for c in CONDITIONS[1:]]
    summaries=[];paired=[];vectors={}
    for family,severity in selections:
        selected=[(c,s) for c,s in CONDITIONS[1:] if (family in ('ALL','MACRO') or c==family) and (severity==0 or s==severity)]
        for w in WIDTHS:
            for mode in MODES:
                configurations=[(b,o) for b in BLOCKS for o in ('upper_tail','two_sided')]+[('paper_full',v) for v in ('standardized','no_final_standardization')]
                for b,o in configurations:
                    vals=np.array([np.mean([lookup[mode,b,o,sid,c,s,w] for c,s in selected]) for sid in ids])
                    vectors[mode,b,o,family,severity,w]=vals
                    ci=np.quantile(vals[draws].mean(1),[.025,.975])
                    summaries.append(dict(mode=mode,features=b,rule=o,family=family,severity=severity,window=w,
                                          mean_auroc=float(vals.mean()),ci_low=float(ci[0]),ci_high=float(ci[1])))
    def difference(label,a,b,family,severity,w):
        delta=vectors[a + (family,severity,w)]-vectors[b + (family,severity,w)]
        ci=np.quantile(delta[draws].mean(1),[.025,.975])
        paired.append(dict(comparison=label,family=family,severity=severity,window=w,mean_gap=float(delta.mean()),ci_low=float(ci[0]),ci_high=float(ci[1])))
    for family,severity in selections:
        for w in WIDTHS:
            for mode in MODES:
                for rule in ('upper_tail','two_sided'):
                    difference(f'{mode}: combined minus moments ({rule})',(mode,'combined',rule),(mode,'moments',rule),family,severity,w)
                    difference(f'{mode}: spatial minus moments ({rule})',(mode,'spatial',rule),(mode,'moments',rule),family,severity,w)
                for b in BLOCKS:
                    difference(f'{mode}: two-sided minus upper-tail ({b})',(mode,b,'two_sided'),(mode,b,'upper_tail'),family,severity,w)
                difference(f'{mode}: MDD final standardization effect',(mode,'paper_full','standardized'),(mode,'paper_full','no_final_standardization'),family,severity,w)
            for baseline in ('input','random','spike','ann'):
                for b in BLOCKS:
                    for o in ('upper_tail','two_sided'):
                        difference(f'membrane minus {baseline} ({b}, {o})',('membrane',b,o),(baseline,b,o),family,severity,w)
    save_csv(OUT/'summary.csv',summaries);save_csv(OUT/'paired_differences.csv',paired)
    # Exact paper reference check against previously reported matched runs.
    previous=list(csv.DictReader((TRAINED/'summary.csv').open()))
    checked=0
    for r in previous:
        key=(r['mode'],'paper_full','standardized',r['family'],int(r['severity']),int(r['window']))
        assert abs(float(vectors[key].mean())-float(r['mean_auroc']))<1e-12
        checked+=1
    table={(r['mode'],r['features'],r['rule'],r['family'],r['severity'],r['window']):r for r in summaries}
    lines=['# Representation, features and scoring: saved-descriptor ablation','',
           'Common-scorer diagnostic: clean-standardized Ledoit-Wolf Mahalanobis; '
           'this is not relabeled as paper MDD. Upper-tail and two-sided scoring '
           'share identical clean-fitted geometry. All 12 full test recordings, '
           'all 30 conditions, no neural rerun. Persistence features are retained '
           'in spatial/combined arms. Original full MDD is a separate reference.','']
    for family,severity,title in [('ALL',0,'All 30 settings'),('MACRO',5,'S5 mean')]:
        for w in WIDTHS:
            lines += [f'## {title}, W={w}','','| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD without final standardization |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
            for mode in MODES:
                configs=[(b,o) for b in BLOCKS for o in ('upper_tail','two_sided')]+[('paper_full',v) for v in ('standardized','no_final_standardization')]
                lines.append('| '+mode+' | '+' | '.join(f'{table[mode,b,o,family,severity,w]["mean_auroc"]:.3f}' for b,o in configs)+' |')
            lines.append('')
    lines += ['## Interpretation','',
              '- Descriptor blocks: original pooled binwise moments; complete spatial dispersion/organization/persistence; concatenation of both. Spatial-only MDD branch removal is not used as a substitute for this feature intervention.',
              '- Every representation/block has independently clean-fitted standardization and covariance. Exactly constant columns are removed using fitting data only. Upper-tail versus two-sided rules hold this geometry fixed.',
              '- Two-sided means absolute deviation from the clean calibration median, scaled by clean MAD. Upper-tail uses the signed version; larger distance is more anomalous. Positive scalar normalization alone cannot change single-score mean-window AUROC.',
              '- Fusion intervention removes only final branch calibration mean/std before maximum. PCA fit-residual normalization, two-sided deep/spatial median/MAD and organization ECDF are retained. This is not a completely uncalibrated detector.',
              '- Feature-set covariance dimension changes with the block. Spatial concatenation is not a strictly nested model and shrinkage is refit. Native representation dimensions differ; ANN singleton-bin constants remain a comparability limitation.',
              '- Intervals are 2000 paired whole-recording percentile bootstrap draws, seed42. They do not include fitting or random-seed uncertainty; pointwise intervals are not multiple-testing adjusted.',
              '- Tables for every corruption/severity/window and paired effects are in summary.csv and paired_differences.csv. Do not select the best diagnostic configuration using final-set results and present it as the original corruption-blind method.','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(status='pass',independently_checked_aurocs=len(metrics),
                                                        original_mdd_summaries_reproduced=checked,paired_bootstrap_draws=2000),indent=2))
    print('\n'.join(lines),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report-only',action='store_true');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    source=json.loads((TRAINED/'protocol.json').read_text());assert source['status']=='complete'
    global CONDITIONS
    CONDITIONS=source['conditions']
    if args.report_only:
        report(source);return
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.smoke:
        from sklearn.covariance import LedoitWolf
        rng=np.random.default_rng(42)
        x=rng.normal(size=(1024,12)).astype(np.float32);x[:,0]=1
        cal=rng.normal(size=(128,12)).astype(np.float32);cal[:,0]=1
        model=fit_geometry(x,cal)
        z=(x[:,model['columns']]-model['mu'])/model['sd']
        baseline=LedoitWolf().fit(z)
        np.testing.assert_allclose(model['precision'],baseline.precision_,rtol=1e-5,atol=1e-6)
        d=distance(model,cal)
        q=(cal[:,model['columns']]-model['mu'])/model['sd']-baseline.location_
        expected=np.einsum('ni,ij,nj->n',q,baseline.precision_,q)
        np.testing.assert_allclose(d,expected,rtol=1e-5,atol=1e-5)
        np.testing.assert_array_equal(orientations(model,d)['two_sided'],np.abs(orientations(model,d)['upper_tail']))
        maximum=0.
        for mode in MODES:
            sid=source['pools']['final'][0]
            if mode=='input':
                with np.load(INPUT/'features'/f'{sid}_all31.npz') as bank: p,s=bank['phi'][:,0],bank['spatial'][:,0]
            else: p,s=features(mode,sid)
            saved={k:v[0] for k,v in paper_scores(mode,sid).items()}
            value,error=fusion_without_final_standardization(MDD(paper_path(mode)),s,saved)
            assert np.isfinite(value).all()
            maximum=max(maximum,error)
        (OUT/'smoke_verification.json').write_text(json.dumps(dict(status='pass',sklearn_geometry_and_distance_parity='rtol1e-5',
                                                                   constant_fit_column_removed=True,all_five_mdd_fusion_reconstruction=True,
                                                                   maximum_B3_reconstruction_error=maximum,script_sha256=sha(Path(__file__))),indent=2))
        print('Smoke passed; maximum B3 reconstruction error',maximum,flush=True);return
    validation=json.loads((OUT/'smoke_verification.json').read_text());assert validation['status']=='pass'
    assert validation['script_sha256']==sha(Path(__file__))
    fingerprint=dict(script_sha256=sha(Path(__file__)),source_protocol_sha256=sha(TRAINED/'protocol.json'),
                     covariance_sha256=sha(CODE/'analysis/gpu_fit.py'),paper_contract=assert_paper_mdd())
    protocol=dict(status='running',pools=source['pools'],conditions=CONDITIONS,widths=WIDTHS,
                  representations=MODES,features=BLOCKS,orientation=['upper_tail','two_sided'],
                  common_scorer='clean-standardized Ledoit-Wolf squared Mahalanobis; exact fit-constant columns excluded',
                  two_sided='abs(distance - clean calibration median) / clean calibration MAD',
                  upper_tail='(distance - clean calibration median) / clean calibration MAD',
                  fusion_ablation='Remove final branch mean/std only; retain all fixed geometry, two-sided transforms and org ECDF',
                  neural_inference=False,fit_frames=source['fit_frames'],calibration_frames=source['calibration_frames'],
                  test_frames_per_condition=source['test_frames_per_condition'],fingerprint=fingerprint,
                  independence='No test/corruption labels used for geometry, masks, references or hyperparameters')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for name in ('models','scores'): (OUT/name).mkdir(exist_ok=True)
    started=time.perf_counter()
    def progress(**kwargs):
        kwargs['seconds_this_invocation']=time.perf_counter()-started
        (OUT/'progress.json').write_text(json.dumps(kwargs,indent=2));print(json.dumps(kwargs),flush=True)
    models={}
    for mode in MODES:
        progress(stage='loading_clean_descriptors',mode=mode)
        pools={}
        for pool in ('fit','calib'):
            parts=[features(mode,sid) for sid in source['pools'][pool]]
            pools[pool]=tuple(np.concatenate([v[i] for v in parts]) for i in (0,1))
        for b in BLOCKS:
            model_path=OUT/'models'/f'{mode}_{b}.pkl'
            if model_path.exists():
                bundle=pickle.load(model_path.open('rb'))
                assert bundle['fingerprint']==fingerprint
                model=bundle['model']
            else:
                progress(stage='fitting_clean_geometry',mode=mode,features=b)
                xf=block(*pools['fit'],b);xc=block(*pools['calib'],b)
                model=fit_geometry(xf,xc)
                with model_path.open('wb') as f: pickle.dump(dict(fingerprint=fingerprint,model=model),f,protocol=4)
                with model_path.open('rb') as f: restored=pickle.load(f)['model']
                np.testing.assert_array_equal(distance(model,xc[:512]),distance(restored,xc[:512]))
                del xf,xc
            models[mode,b]=model
            progress(stage='geometry_ready',mode=mode,features=b,kept_dimensions=len(model['columns']),removed_constants=model['original_dimension']-len(model['columns']))
        del pools,parts
    paper={mode:MDD(paper_path(mode)) for mode in MODES}
    for sid in source['pools']['final']:
        path=OUT/'scores'/f'{sid}.npz';meta=path.with_suffix('.json')
        if path.exists() and meta.exists() and json.loads(meta.read_text())==fingerprint:
            progress(stage='recording_cached',recording=sid);continue
        with np.load(INPUT/'features'/f'{sid}_all31.npz') as bank:
            input_bank={k:bank[k] for k in ('phi','spatial')}
        originals={mode:paper_scores(mode,sid) for mode in MODES}
        result={};maxerr=0.
        for lane,(family,severity) in enumerate(CONDITIONS):
            with np.load(TRAINED/'features'/f'{sid}_{family}_L{severity}.npz') as bank:
                trained_bank={k:bank[k] for k in bank.files if k.endswith('_phi') or k.endswith('_spatial')}
            for mode in MODES:
                p,s=features(mode,sid,family,severity,trained_bank,input_bank)
                for b in BLOCKS:
                    model=models[mode,b];scores=orientations(model,distance(model,block(p,s,b)))
                    for o,values in scores.items(): result.setdefault(f'{mode}_{b}_{o}',[]).append(values)
                saved={k:v[lane] for k,v in originals[mode].items()}
                raw,error=fusion_without_final_standardization(paper[mode],s,saved);maxerr=max(maxerr,error)
                result.setdefault(f'{mode}_mdd_standardized',[]).append(saved['fused'])
                result.setdefault(f'{mode}_mdd_no_final_standardization',[]).append(raw)
            progress(stage='scored_condition',recording=sid,family=family,severity=severity,lane=lane)
        np.savez_compressed(path,**{k:np.stack(v) for k,v in result.items()})
        meta.write_text(json.dumps(fingerprint,indent=2))
        progress(stage='recording_saved',recording=sid,max_B3_parity_error=maxerr)
    progress(stage='reporting_and_verifying')
    report(source)
    protocol.update(status='complete',seconds_this_invocation=time.perf_counter()-started)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))


if __name__=='__main__':
    try: main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'failure.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc()),indent=2))
        raise
