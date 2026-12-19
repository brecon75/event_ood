"""Frozen submitted MDD on twenty final-pool histogram stress-test recordings."""
from project_paths import ROOT as PROJECT_ROOT, CODE

from experiments.paths import GEN1_TEST

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import tables
import torch
from sklearn.metrics import roc_auc_score

ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'HybridDetection')]
from experiments.paper_mdd import MDD,assert_paper_mdd
from experiments.scripts.run_free_rider import build,Extractor,state_hash
from experiments.parallel_stem_descriptors import ParallelStemDescriptors
from experiments.histogram_sensor_stress import HistogramStress,SCHEDULES,DESCRIPTIONS
from experiments.fit_submitted_mdd import score_fixed
from experiments.scripts.run_input_full_sequences import windows

MODEL=CODE/'conference_code/models/mdd.pkl'
MODEL_SHA='018537d10c0df23b53ed37fca8aee0edc2f7307851652cec279ec52ec6f844f2'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csvsave(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def select(count):
    historical=json.loads((ROOT/'artifacts/reference/manifest.json').read_text())
    edges=np.r_[0,np.cumsum(historical['seq_lens'])]
    lo,hi=historical['ranges']['final']
    candidates=[(sid,n,int(a),int(b)) for sid,n,a,b in zip(historical['done_seqs'],historical['seq_lens'],edges[:-1],edges[1:])
                if a>=lo and b<=hi and n>=768]
    assert len(candidates)>=count
    chosen=[candidates[i] for i in np.linspace(0,len(candidates)-1,count,dtype=int)]
    labels=sorted((GEN1_TEST).glob('*/labels_v2/labels.npz'))
    result=[]
    for sid,n,a,b in chosen:
        folder=labels[sid].parent.parent
        path=folder/'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
        with tables.open_file(str(path)) as file:assert file.root.data.shape==(n,20,240,304)
        result.append(dict(recording=sid,name=folder.name,frames=n,path=str(path),canonical_frame_range=[a,b],
                           bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
    return result,historical['ranges']


def summarize(out,protocol):
    rows=[]
    for source in protocol['sources']:
        sid=source['recording']
        with np.load(out/'scores'/f'{sid}_clean.npz') as z:clean=z['fused']
        for family,severity in protocol['conditions'][1:]:
            with np.load(out/'scores'/f'{sid}_{family}_S{severity}.npz') as z:branches={k:z[k] for k in ('B1','B2','B3','fused')}
            for width in [1,64,128]:
                neg=windows(clean,width)
                for branch,values in branches.items():
                    # All branch AUROCs must use the matching clean branch.
                    if branch=='fused':a=neg
                    else:
                        with np.load(out/'scores'/f'{sid}_clean.npz') as z:a=windows(z[branch],width)
                    b=windows(values,width)
                    auc=float(roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b]))
                    sorted_clean=np.sort(a)
                    rank=float(np.mean((np.searchsorted(sorted_clean,b,'left')+np.searchsorted(sorted_clean,b,'right'))/(2*len(a))))
                    assert abs(auc-rank)<1e-12
                    rows.append(dict(recording=sid,family=family,severity=severity,window=width,branch=branch,
                                     n_clean=len(a),n_corrupt=len(b),auroc=auc))
    csvsave(out/'within_recording_auroc.csv',rows)
    summary=[]
    for family in SCHEDULES:
        for severity in range(1,6):
            for width in [1,64,128]:
                for branch in ['B1','B2','B3','fused']:
                    values=np.array([r['auroc'] for r in rows if r['family']==family and r['severity']==severity and r['window']==width and r['branch']==branch])
                    assert len(values)==len(protocol['sources'])
                    summary.append(dict(family=family,severity=severity,window=width,branch=branch,
                                        mean_auroc=float(values.mean()),median_recording_auroc=float(np.median(values)),recordings=len(values)))
    csvsave(out/'summary.csv',summary)
    lines=['# Frozen MDD: histogram sensor stress-test approximations','',
           f"{len(protocol['sources'])} sequences; {sum(s['evaluated_frames'] for s in protocol['sources']):,} clean frames. No MDD fit/calibration or task-weight changes.",
           '', '| Family | Severity | W=1 | W=64 | W=128 |','|---|---:|---:|---:|---:|']
    for family in SCHEDULES:
        for severity in range(1,6):
            vals=[next(r['mean_auroc'] for r in summary if r['family']==family and r['severity']==severity and r['window']==w and r['branch']=='fused') for w in [1,64,128]]
            lines.append('| '+family+f' | S{severity} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    lines+=['','## Scope','',
            '- Additional histogram approximations, not v2e or physically calibrated sensor simulations. Parameters frozen before scoring; all severities reported.',
            '- Frozen submitted MDD and original checkpoint; independent B=1 neural resets, causal descriptor persistence from frame0, reset at recording/condition boundaries.',
            '- Final-pool membership is checked against the preserved canonical split. These recordings have been used in prior exploratory analyses; this is not a fresh untouched confirmatory dataset.',
            '- AUROC is computed within recording, then averaged equally across recordings. W64/W128 use nonoverlapping means with at-least-half-window tails.',
            '- No detection-delay or task mAP measurement, and no new threshold calibration. Branch scores, corruption coverage and all conditions are retained.',
            '- See validation.json for numerical batching/capture parity. The frozen scorer is unchanged.',
            '', 'Schedules and implementation details are in protocol.json.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts/runs/revision/histogram_sensor_stress_20')
    parser.add_argument('--sequences',type=int,default=20)
    parser.add_argument('--frames',type=int,default=0,help='0=full sequences; positive=explicit prefix pilot')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke',action='store_true',help='Validation only; no experiment outcomes')
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    sources,ranges=select(args.sequences)
    for source in sources:source['evaluated_frames']=min(source['frames'],args.frames) if args.frames else source['frames']
    conditions=[['clean',0]]+[[family,s] for family in SCHEDULES for s in range(1,6)]
    protocol=dict(status='prepared',sources=sources,conditions=conditions,schedules=SCHEDULES,operator_definitions=DESCRIPTIONS,
        canonical_ranges=ranges,split_manifest_sha256=sha(ROOT/'artifacts/reference/manifest.json'),
        frozen_mdd_sha256=sha(MODEL),checkpoint_sha256=sha(ROOT/'HybridDetection/gen1_mAP36.ckpt'),
        contract=assert_paper_mdd(),prefix_frames=args.frames or None,refitting=False,
        selection='Twenty evenly spaced eligible canonical final-pool recording IDs; minimum768frames; independent of new outcomes.',
        purpose='Exploratory new histogram corruption families; not physical realism validation.',
        operators_sha256=sha(CODE/'experiments/histogram_sensor_stress.py'),
        extractor_sha256=sha(CODE/'experiments/parallel_stem_descriptors.py'),
        runner_sha256=sha(Path(__file__)),windows=[1,64,128])
    assert protocol['frozen_mdd_sha256']==MODEL_SHA
    fingerprint=sha_bytes=json.dumps({k:v for k,v in protocol.items() if k!='status'},sort_keys=True)
    protocol['fingerprint']=hashlib.sha256(sha_bytes.encode()).hexdigest()
    protocol_path=out/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())['fingerprint']==protocol['fingerprint'],'Changed experiment requires a new output directory'
    else:protocol_path.write_text(json.dumps(protocol,indent=2))
    if args.prepare_only:print('Protocol frozen:',protocol_path);return
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    stem=build('trained',42);identity=state_hash(stem);model=MDD(MODEL)
    # Validate every operator's range, reproducibility and frozen neural path.
    with tables.open_file(sources[0]['path']) as f:sample=torch.from_numpy(f.root.data[:32]).cuda()
    plans=[HistogramStress(family,5,sources[0]['recording']) for family in SCHEDULES]
    sample_batches=[torch.stack([frame]+[p.apply(frame,i) for p in plans]) for i,frame in enumerate(sample)]
    for family in SCHEDULES:
        for severity in range(1,6):
            plan=HistogramStress(family,severity,sources[0]['recording'])
            a=plan.apply(sample[0],0);b=plan.apply(sample[0],0)
            assert torch.equal(a,b) and a.dtype==torch.uint8 and a.min()>=0 and a.max()<=10
            if family=='throughput_thinning':assert (a<=sample[0]).all()
            if family=='refractory_cap':assert (a.reshape(2,10,240,304).sum(0)<=plan.value).all()
    reference=[]
    for lane in range(5):
        e=Extractor(stem);e.new_sequence();reference.append([e.frame(batch[lane]) for batch in sample_batches])
    e=ParallelStemDescriptors(stem,5,vectorized=True);e.capture(sample_batches[0]);observed=[e.replay(batch) for batch in sample_batches]
    validation=dict(operator_replay_cases=20,serial_vs_optimized={})
    for lane in range(5):
        p=np.stack([v[0] for v in reference[lane]]);s=np.stack([v[1] for v in reference[lane]])
        po=np.stack([v[0][lane] for v in observed]);so=np.stack([v[1][lane] for v in observed])
        np.testing.assert_allclose(po,p,atol=2e-5,rtol=2e-5);np.testing.assert_allclose(so,s,atol=2e-5,rtol=2e-5)
        before=score_fixed(model,p,s);after=score_fixed(model,po,so)
        np.testing.assert_allclose(after['fused'],before['fused'],atol=2e-5,rtol=2e-5)
        validation['serial_vs_optimized'][str(lane)]=dict(max_abs_phi=float(abs(po-p).max()),max_abs_spatial=float(abs(so-s).max()),
            max_abs_fused=float(abs(before['fused']-after['fused']).max()))
    validation.update(status='pass',frames_per_lane=32,unchanged_stem_state=state_hash(stem)==identity,
                      precision='AMP FP16 neural forward; FP32 descriptors; independent reset semantics preserved; batching may change rounding',
                      frozen_mdd_sha256=sha(MODEL))
    (out/'validation.json').write_text(json.dumps(validation,indent=2))
    if args.smoke:print(json.dumps(validation,indent=2));return
    del e,reference,observed,sample_batches
    torch.cuda.empty_cache()
    (out/'scores').mkdir(exist_ok=True);(out/'features').mkdir(exist_ok=True)
    started=time.perf_counter();protocol['status']='running';protocol_path.write_text(json.dumps(protocol,indent=2))
    done_frames=0;coverage=[]
    def progress(**kw):
        kw.update(elapsed_s=time.perf_counter()-started,completed_frame_conditions=done_frames)
        (out/'progress.json').write_text(json.dumps(kw,indent=2));print(json.dumps(kw),flush=True)
    for source in sources:
        sid=source['recording'];n=source['evaluated_frames']
        stat=Path(source['path']).stat();assert stat.st_size==source['bytes'] and stat.st_mtime_ns==source['mtime_ns']
        with tables.open_file(source['path']) as f:
            for group_start in range(0,len(conditions),7):
                group=conditions[group_start:group_start+7]
                names=['clean' if family=='clean' else f'{family}_S{severity}' for family,severity in group]
                if all((out/'scores'/f'{sid}_{name}.npz').exists() for name in names):done_frames+=n*len(group);continue
                plans=[None if family=='clean' else HistogramStress(family,severity,sid) for family,severity in group]
                initial=torch.from_numpy(f.root.data[0]).cuda()
                e=ParallelStemDescriptors(stem,len(group),vectorized=True)
                e.capture(torch.stack([initial if p is None else p.apply(initial,0) for p in plans]))
                phi=np.empty((n,len(group),2112),np.float32);spatial=np.empty((n,len(group),1488),np.float32)
                counts=np.zeros((n,len(group),3),np.float64)
                raw_hash=hashlib.sha256()
                progress(recording=sid,group=names,frame=0,total=n)
                for at in range(0,n,8):
                    clean=f.root.data[at:min(n,at+8)];raw_hash.update(clean.tobytes())
                    chunk=torch.from_numpy(clean).cuda()
                    for offset,frame in enumerate(chunk):
                        t=at+offset
                        batch=torch.stack([frame if p is None else p.apply(frame,t) for p in plans])
                        phi[t],spatial[t]=e.replay(batch)
                        counts[t,:,0]=batch.sum((1,2,3),dtype=torch.float64).cpu().numpy()
                        counts[t,:,1]=(batch!=frame).sum((1,2,3)).cpu().numpy()
                        counts[t,:,2]=(batch.to(torch.int16)-frame.to(torch.int16)).abs().sum((1,2,3)).cpu().numpy()
                        done_frames+=len(group)
                    if at%64==0:progress(recording=sid,group=names,frame=min(n,at+8),total=n)
                assert e.n==n and int(e.counter.item())==n
                assert np.isfinite(phi).all() and np.isfinite(spatial).all()
                for lane,name in enumerate(names):
                    features=out/'features'/f'{sid}_{name}.npz'
                    np.savez_compressed(features,phi=phi[:,lane],spatial=spatial[:,lane],clean_input_sha256=raw_hash.hexdigest())
                    branches=score_fixed(model,phi[:,lane],spatial[:,lane])
                    path=out/'scores'/f'{sid}_{name}.npz'
                    tmp=path.with_suffix('.partial.npz')
                    np.savez_compressed(tmp,**branches,input_counts=counts[:,lane],clean_input_sha256=raw_hash.hexdigest());tmp.replace(path)
                progress(recording=sid,group=names,stage='saved',frames=n)
                e.monitor._v.clear();e.monitor._pers_acc.clear()
                e.monitor._compact_spatial_stats=None
                from spikingjelly.clock_driven import functional
                functional.reset_net(stem)
                del e,phi,spatial
                gc.collect();torch.cuda.empty_cache()
        assert sha(MODEL)==MODEL_SHA and state_hash(stem)==identity
    summarize(out,protocol)
    protocol.update(status='complete',seconds=time.perf_counter()-started,unchanged_stem_state=True)
    protocol_path.write_text(json.dumps(protocol,indent=2))
    progress(stage='complete')


if __name__=='__main__':main()
