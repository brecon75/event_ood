"""Exploratory diversity and supervised transfer, separate from clean-only MDD.

Run with HybridDetection/.venv/Scripts/python.exe analysis/corruptions/corruption_diversity.py.
Uses one mean descriptor per recording. No frame or recording crosses pools.
"""
from project_paths import ROOT as PROJECT_ROOT, CODE

import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import sys, json, hashlib, warnings
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.vmem_utils import load_pt, pool_ranges

ROOT = PROJECT_ROOT
DATA = ROOT/'artifacts/samples/phi'
OUT = ROOT/'artifacts/runs/geometry'
CORRS = ['hot_pixel','event_flood','temporal_jitter','polarity_flip','event_rate_shift','spatial_dropout']
REPS = ['phi','phi_spatial']
SEED = 20260910

def cosine(a, b):
    den = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    return np.divide(np.sum(a*b, axis=-1), den, out=np.full_like(den, np.nan), where=den>1e-12)

def paired_auc(clean, corrupt, draws):
    # Weighted Mann-Whitney statistic, with half-credit for tied scores.
    # Each bootstrap draw uses the same recording multiplicities in both classes.
    n=len(clean)
    counts=np.stack([np.bincount(i,minlength=n) for i in draws]).astype(float)
    win=(corrupt[:,None]>clean[None,:]).astype(float)
    win+=.5*(corrupt[:,None]==clean[None,:])
    values=np.einsum('bi,bi->b',counts@win,counts)/draws.shape[1]**2
    return float(win.mean()), *np.quantile(values,[.025,.975])

def summarize(run, baseline):
    path = DATA/f'{run}.pt'
    stat = path.stat()
    tag = {'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    cache = OUT/f'{run}_means.npz'
    meta = OUT/f'{run}_source.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())==tag:
        with np.load(cache) as z:
            return {k:z[k] for k in REPS}
    d = load_pt(path)
    if d['seq_lens'] != baseline['seq_lens'] or d['done_seqs'] != baseline['done_seqs']:
        raise ValueError(f'{run}: recording metadata mismatch')
    edges = np.r_[0,np.cumsum(d['seq_lens'])]
    result = {}
    for rep in REPS:
        x = d[rep].numpy()
        assert len(x)==edges[-1]
        result[rep] = np.stack([x[a:b].mean(0,dtype=np.float64) for a,b in zip(edges[:-1],edges[1:])])
        assert np.isfinite(result[rep]).all()
    np.savez_compressed(cache,**result)
    meta.write_text(json.dumps(tag))
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol = {'status':'exploratory; previously examined final pool',
        'unit':'one mean descriptor per recording; equal recording weight',
        'representations':REPS,'severities':[1,2,3,4,5],
        'probe':'L2 logistic regression C=1, balanced classes, clean-fit StandardScaler; train all severities in fit pool',
        'bootstrap':'1000 paired final-recording draws, conditional on fitted model',
        'geometry':'clean-fit recording-mean scaling; recording-level and mean-signature cosine',
        'seed':SEED,'rate_direction':'inferred from current extractor RNG default_rng([42, sequence_id]); not saved acquisition metadata',
        'scope':'existing realizations only; no new host extraction; no input-statistics or repeated-corruption-seed experiment',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    baseline = load_pt(DATA/'clean.pt')
    lens = baseline['seq_lens']; ids = np.array(baseline['done_seqs'])
    edges = np.r_[0,np.cumsum(lens)]
    pools = {k:np.flatnonzero((edges[:-1]>=a)&(edges[1:]<=b)) for k,(a,b) in pool_ranges(sum(lens),lens).items()}
    assert len(set(pools['fit']) & set(pools['final']))==0
    protocol['pool_sequence_ids']={k:ids[v].tolist() for k,v in pools.items()}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    clean = summarize('clean',baseline)
    runs = {}
    for c in CORRS:
        for s in range(1,6):
            print(f'Recording means: {c} L{s}',flush=True)
            runs[c,s]=summarize(f'{c}_L{s}',baseline)
    fit, final = pools['fit'],pools['final']
    directions = np.array(['under' if np.random.default_rng([42,int(i)]).integers(0,2)==0 else 'over' for i in ids])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(final),size=(1000,len(final)))
    geo, transfers, rates, individual = [],[],[],[]
    for rep in REPS:
        scaler = StandardScaler().fit(clean[rep][fit])
        zclean = scaler.transform(clean[rep])
        z = {k:scaler.transform(v[rep]) for k,v in runs.items()}
        for s in range(1,6):
            shifts = {c:z[c,s][final]-zclean[final] for c in CORRS}
            for a,b in combinations(CORRS,2):
                per = cosine(shifts[a],shifts[b]); valid=np.isfinite(per)
                boot=np.nanmean(np.abs(per[draws]),axis=1)
                geo.append(dict(representation=rep,severity=s,a=a,b=b,
                    mean_signature_cosine=float(cosine(shifts[a].mean(0),shifts[b].mean(0))),
                    mean_abs_recording_cosine=float(np.nanmean(abs(per))),
                    median_abs_recording_cosine=float(np.nanmedian(abs(per))),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),valid_recordings=int(valid.sum())))
                individual.extend(dict(representation=rep,severity=s,a=a,b=b,sequence_id=int(i),cosine=float(v)) for i,v in zip(ids[final],per))
            for direction in ['under','over']:
                mask=directions[final]==direction
                for c in CORRS:
                    if c=='event_rate_shift': continue
                    a=shifts['event_rate_shift'][mask]; b=shifts[c][mask]
                    rates.append(dict(representation=rep,severity=s,direction=direction,other=c,n=int(mask.sum()),
                        mean_signature_cosine=float(cosine(a.mean(0),b.mean(0))),mean_abs_recording_cosine=float(np.nanmean(abs(cosine(a,b))))))
        for source in CORRS:
            print(f'Transfer probe: {rep} / {source}',flush=True)
            x=np.concatenate([zclean[fit]]+[z[source,s][fit] for s in range(1,6)])
            y=np.r_[np.zeros(len(fit)),np.ones(len(fit)*5)]
            model=LogisticRegression(C=1,class_weight='balanced',max_iter=3000,solver='lbfgs')
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                model.fit(x,y)
            neg=model.decision_function(zclean[final])
            for target in CORRS:
                for s in range(1,6):
                    pos=model.decision_function(z[target,s][final])
                    auc,lo,hi=paired_auc(neg,pos,draws)
                    transfers.append(dict(representation=rep,train_corruption=source,eval_corruption=target,severity=s,auroc=auc,ci_low=lo,ci_high=hi))
        pd.DataFrame(transfers).to_csv(OUT/'transfer.csv',index=False)
    pd.DataFrame(geo).to_csv(OUT/'geometry.csv',index=False)
    pd.DataFrame(individual).to_csv(OUT/'recording_cosines.csv',index=False)
    pd.DataFrame(rates).to_csv(OUT/'rate_direction.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.DataFrame(transfers)
    fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
    for ax,rep in zip(axes,REPS):
        m=df[(df.representation==rep)&(df.severity==5)].pivot(index='train_corruption',columns='eval_corruption',values='auroc').reindex(index=CORRS,columns=CORRS).to_numpy()
        im=ax.imshow(m,vmin=0,vmax=1,cmap='viridis')
        for i in range(6):
            for j in range(6): ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',color='white' if m[i,j]<.65 else 'black')
        ax.set(xticks=range(6),yticks=range(6),xticklabels=CORRS,yticklabels=CORRS,title=f'{rep}: L5 AUROC',xlabel='Evaluation corruption',ylabel='Training corruption')
        plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    fig.colorbar(im,ax=axes,label='AUROC (fixed score direction)')
    fig.savefig(OUT/'transfer_L5.png',dpi=180)
    fig.savefig(OUT/'transfer_L5.pdf')
    print(f'Complete: {OUT}',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
