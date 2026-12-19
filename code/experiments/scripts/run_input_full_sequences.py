"""Full-sequence Input-MDD: paper scorer, PCA-3, all six families x S1-S5.

Network-free input statistics, using unchanged descriptor methods. Independent
vmap lanes accelerate conditions/recordings; time and persistence stay causal.
"""
from project_paths import ROOT as PROJECT_ROOT, CODE

from contextlib import ExitStack
from experiments.paths import GEN1_TEST

import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tables
import torch
from sklearn.metrics import roc_auc_score
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from experiments.input_histograms import ParallelInputMonitor,fit_input_mdd
from experiments.fit_submitted_mdd import save_model,score_fixed,MDD
from experiments.paper_mdd import assert_paper_mdd
from event_corruption.corrupt.registry import CORRUPTIONS
from experiments.input_geometry import sample_params,corrupt_chunk,validate_chunk_equivalence
from experiments.input_cuda_corruptions import CudaCorruptionPlan

WIDTHS=(1,8,16,32,64,128,256)
CHUNK=8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path,rows):
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def windows(values,width):
    # Paper tail rule: keep partial windows containing at least half of W.
    minimum=max(1,width//2)
    return np.array([np.mean(values[i:i+width],dtype=np.float64)
                     for i in range(0,len(values),width) if len(values[i:i+width])>=minimum])


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    started=time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    contract=assert_paper_mdd()
    # Check corruption operators before extraction.
    validate_chunk_equivalence()
    out=ROOT/'artifacts/runs/revision/input_full_sequences'
    (out/'features').mkdir(parents=True,exist_ok=True)
    (out/'scores').mkdir(exist_ok=True)
    historical=json.loads((ROOT/'artifacts/reference/manifest.json').read_text())
    labels=sorted((GEN1_TEST).glob('*/labels_v2/labels.npz'))
    edges=np.r_[0,np.cumsum(historical['seq_lens'])]
    pools={}
    for pool,count in [('fit',12),('calib',8),('final',12)]:
        a,b=historical['ranges'][pool]
        candidates=[(sid,n) for sid,n,lo,hi in zip(historical['done_seqs'],historical['seq_lens'],edges[:-1],edges[1:])
                    if lo>=a and hi<=b and n>=768]
        if len(candidates)<count:
            raise RuntimeError('Not enough standard-length recordings in canonical pool')
        pools[pool]=[candidates[i][0] for i in np.linspace(0,len(candidates)-1,count,dtype=int)]
    assert not(set(pools['fit'])&set(pools['calib']) or set(pools['fit'])&set(pools['final']) or set(pools['calib'])&set(pools['final']))
    sources={}
    for pool,ids in pools.items():
        for sid in ids:
            sequence=labels[sid].parent.parent
            path=sequence/'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
            with tables.open_file(str(path)) as file:
                n,channels,height,width=map(int,file.root.data.shape)
            expected=historical['seq_lens'][historical['done_seqs'].index(sid)]
            assert n==expected and (channels,height,width)==(20,240,304)
            stat=path.stat()
            sources[sid]=dict(pool=pool,recording=sid,name=sequence.name,frames=n,path=str(path),
                              h5_bytes=stat.st_size,h5_mtime_ns=stat.st_mtime_ns)
    conditions=[('clean',0)]+[(name,severity) for name in CORRUPTIONS for severity in range(1,6)]
    condition_names=['clean']+[f'{name}_L{severity}' for name,severity in conditions[1:]]
    fingerprint=dict(adapter_sha256=sha(CODE/'experiments/input_histograms.py'),
                     descriptor_sha256=sha(CODE/'vmem_benchmark/monitor.py'),
                     corruption_chunk_sha256=sha(CODE/'experiments/input_geometry.py'),
                     torch=torch.__version__,seed=42,precision='float32',persistence='full recording from frame zero')
    manifest=dict(status='running',paper_mdd=contract,pca_rank=3,moment_dimensions=6,spatial_dimensions=24,
                  b2='all six global input moments; no deepest input layer',
                  pools=pools,sources=list(sources.values()),conditions=conditions,condition_names=condition_names,
                  selection='12 fit / 8 calibration / 12 final recordings evenly spaced inside original paper pools; minimum 768 frames, chosen by ID/length only',
                  full_sequences=True,prefix_cap=None,warmup_exclusion=0,persistence_reset='recording/run boundaries only',
                  evaluation='AUROC inside each recording, then equal-recording averages; never pool test scores across recordings',
                  windows=list(WIDTHS),tail_rule='Retain last partial score window when its length is at least W/2 (minimum one frame)',
                  fit_frames=sum(sources[i]['frames'] for i in pools['fit']),
                  calibration_frames=sum(sources[i]['frames'] for i in pools['calib']),
                  test_frames_per_condition=sum(sources[i]['frames'] for i in pools['final']),
                  fingerprint=fingerprint,vectorization_validation=validation,
                  quantile_batching=dict(implementation='Same native torch.quantile with explicit independent lane axis; no approximation',
                                         source_sha256=sha(CODE/'experiments/input_quantile_batching.py'),
                                         cache_equivalence='Validated bit-exact versus original vmap fallback; descriptor/corruption definitions unchanged'),
                  cuda_corruptions=cuda_validation,
                  input_hashes='Clean full-sequence pixel bytes and original CPU corruption parameters are hashed; optimized GPU-corrupted streams are not copied back just to compute pixel-byte hashes. Earlier CPU caches can include full corrupted byte hashes.',
                  neural_forward='Forbidden by PLIF constructor/forward guards; no host model/checkpoint loaded',
                  bootstrap='2000 paired whole-recording draws, seed 42; equal weighting of recordings and conditions',
                  scope='Input-MDD control using the submitted scorer and explicit input-dimension adaptation; not the complete membrane-contribution comparison or sensor realism validation',
                  cache='Validate source size/mtime, frame count and descriptor/corruption code/version fingerprint before reuse')
    (out/'protocol.json').write_text(json.dumps(manifest,indent=2))
    print('Full-sequence pools:',pools,flush=True)
    print('Frames fit/calib/test per condition:',manifest['fit_frames'],manifest['calibration_frames'],manifest['test_frames_per_condition'],flush=True)

    def cache_path(sid,test=False):
        return out/'features'/f'{sid}_{"all31" if test else "clean"}.npz'

    def key_for(sid,test=False):
        return dict(fingerprint=fingerprint,source=sources[sid],conditions=conditions if test else [('clean',0)])

    def valid_cache(sid,test=False):
        path=cache_path(sid,test)
        meta=path.with_suffix('.json')
        # JSON normalizes tuples to lists.
        return path.exists() and meta.exists() and json.loads(meta.read_text())==json.loads(json.dumps(key_for(sid,test)))

    def progress(text,**fields):
        elapsed=time.perf_counter()-started
        print(f'{text}; elapsed {elapsed:.1f}s',flush=True)
        (out/'progress.json').write_text(json.dumps(dict(elapsed=elapsed,**fields),indent=2))

    def extract_clean_group(ids):
        pending=[i for i in ids if not valid_cache(i)]
        if not pending:
            progress('Clean group cached',recordings=ids)
            return
        nmax=max(sources[i]['frames'] for i in pending)
        monitors=ParallelInputMonitor(len(pending))
        arrays={sid:(np.empty((sources[sid]['frames'],6),np.float32),np.empty((sources[sid]['frames'],24),np.float32)) for sid in pending}
        hashes={sid:hashlib.sha256() for sid in pending}
        with ExitStack() as stack:
            readers={sid:stack.enter_context(tables.open_file(sources[sid]['path'])) for sid in pending}
            zero=np.zeros((20,240,304),np.uint8)
            for start in range(0,nmax,CHUNK):
                chunks={sid:readers[sid].root.data[start:min(start+CHUNK,sources[sid]['frames'])] if start<sources[sid]['frames'] else None for sid in pending}
                for sid,chunk in chunks.items():
                    if chunk is not None:
                        hashes[sid].update(chunk.tobytes())
                for offset in range(min(CHUNK,nmax-start)):
                    batch=np.stack([chunks[sid][offset] if chunks[sid] is not None and offset<len(chunks[sid]) else zero for sid in pending])
                    p,s=monitors.frame(batch)
                    for lane,sid in enumerate(pending):
                        if start+offset<sources[sid]['frames']:
                            arrays[sid][0][start+offset]=p[lane]
                            arrays[sid][1][start+offset]=s[lane]
                if start%128==0:
                    progress('Extracting full clean recordings',pool=sources[pending[0]]['pool'],recordings=pending,frame=start,total=nmax)
        for sid,(p,s) in arrays.items():
            assert np.isfinite(p).all() and np.isfinite(s).all()
            path=cache_path(sid)
            np.savez_compressed(path,phi=p,spatial=s,input_sha256=np.array(hashes[sid].hexdigest()))
            path.with_suffix('.json').write_text(json.dumps(key_for(sid),indent=2))
            progress('Full clean recording completed',recording=sid,frames=len(p))

    for pool in ['fit','calib']:
        ids=pools[pool]
        for offset in range(0,len(ids),8):
            extract_clean_group(ids[offset:offset+8])
    def load_pool(pool):
        p,s=[],[]
        for sid in pools[pool]:
            with np.load(cache_path(sid)) as bank:
                p.append(bank['phi']);s.append(bank['spatial'])
        return np.concatenate(p),np.concatenate(s)
    pf,sf=load_pool('fit');pc,sc=load_pool('calib')
    model,fit_diagnostics=fit_input_mdd(pf,sf,pc,sc)
    model_path=out/'input_mdd_pca3.pkl'
    save_model(model,model_path)
    loaded=MDD(model_path)
    cal_scores=score_fixed(model,pc,sc)
    restored_scores=score_fixed(loaded,pc,sc)
    for branch in cal_scores:
        np.testing.assert_array_equal(cal_scores[branch],restored_scores[branch])
    model=loaded
    (out/'fit_diagnostics.json').write_text(json.dumps(dict(**fit_diagnostics,model_sha256=sha(model_path),serialization_score_parity='bit_exact'),indent=2))
    cal_parts={}
    at=0
    for sid in pools['calib']:
        n=sources[sid]['frames']
        cal_parts[sid]={b:v[at:at+n] for b,v in cal_scores.items()}
        at+=n
    np.savez_compressed(out/'calibration_scores.npz',**{f's{sid}_{b}':v for sid,d in cal_parts.items() for b,v in d.items()})
    thresholds={(w,alpha):float(np.quantile(np.concatenate([windows(v['fused'],w) for v in cal_parts.values()]),1-alpha))
                for w in WIDTHS for alpha in (.01,.05)}
    progress('Paper Input-MDD fitted, calibrated and serialization-checked',stage='fitted')
    del pf,sf,pc,sc

    def extract_test(sid):
        path=cache_path(sid,True)
        if valid_cache(sid,True):
            progress('Full test recording cached',recording=sid)
            return
        n=sources[sid]['frames']
        p=np.empty((n,31,6),np.float32)
        s=np.empty((n,31,24),np.float32)
        changed=np.empty((n,31),bool)
        clean_hash=hashlib.sha256()
        params=[None]+[sample_params(c,severity,42,sid,(n,20,240,304)) for c,severity in conditions[1:]]
        plans=[None]+[CudaCorruptionPlan(c,plan,(n,20,240,304)) for (c,severity),plan in zip(conditions[1:],params[1:])]
        monitor=ParallelInputMonitor(31)
        with tables.open_file(sources[sid]['path']) as file:
            for start in range(0,n,CHUNK):
                clean=file.root.data[start:min(start+CHUNK,n)]
                clean_hash.update(clean.tobytes())
                clean_device=torch.from_numpy(clean).cuda()
                corrupted=[clean_device]+[plan.apply(clean_device,start) for plan in plans[1:]]
                changed[start:start+len(clean)]=torch.stack([torch.any(value!=clean_device,dim=(1,2,3)) for value in corrupted],dim=1).cpu().numpy()
                for offset in range(len(clean)):
                    pp,ss=monitor.frame(torch.stack([value[offset] for value in corrupted]))
                    p[start+offset],s[start+offset]=pp,ss
                if start%64==0:
                    progress('Extracting full test sequence, all 31 lanes',recording=sid,frame=start,total=n)
                del corrupted,clean,clean_device
        assert monitor.n==n and np.isfinite(p).all() and np.isfinite(s).all()
        def json_value(value):
            if isinstance(value,np.ndarray):
                return value.tolist()
            if isinstance(value,np.generic):
                return value.item()
            raise TypeError(type(value).__name__)
        parameter_hashes=[hashlib.sha256(json.dumps(plan,default=json_value,sort_keys=True).encode()).hexdigest() for plan in params]
        np.savez_compressed(path,phi=p,spatial=s,changed=changed,clean_input_sha256=np.array(clean_hash.hexdigest()),
                            corruption_parameter_sha256=np.array(parameter_hashes))
        path.with_suffix('.json').write_text(json.dumps(key_for(sid,True),indent=2))
        progress('Full test recording completed',recording=sid,frames=n,conditions=31)

    metrics,operating,coverage=[],[],[]
    for sid in pools['final']:
        extract_test(sid)
        with np.load(cache_path(sid,True)) as bank:
            p,s,changed=bank['phi'],bank['spatial'],bank['changed']
        n=len(p)
        # Condition-major score bank, retaining every recording frame.
        predicted=score_fixed(model,p.transpose(1,0,2).reshape(-1,6),s.transpose(1,0,2).reshape(-1,24))
        scored={b:v.reshape(31,n) for b,v in predicted.items()}
        np.savez_compressed(out/'scores'/f'{sid}.npz',**scored)
        for lane,(family,severity) in enumerate(conditions[1:],1):
            for w in WIDTHS:
                affected=windows(changed[:,lane].astype(float),w)>0
                coverage.append(dict(recording=sid,family=family,severity=severity,window=w,n_windows=len(affected),
                                     directly_affected_windows=int(affected.sum()),changed_frames=int(changed[:,lane].sum()),total_frames=n))
                for branch in ['B1','B2','B3','fused']:
                    neg,pos=windows(scored[branch][0],w),windows(scored[branch][lane],w)
                    auc=float(roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg,pos]))
                    metrics.append(dict(recording=sid,family=family,severity=severity,window=w,branch=branch,
                                        n_clean=len(neg),n_corrupt=len(pos),auroc=auc))
                    if branch=='fused':
                        for alpha in (.01,.05):
                            threshold=thresholds[(w,alpha)]
                            operating.append(dict(recording=sid,family=family,severity=severity,window=w,nominal_calibration_fpr=alpha,
                                                  threshold=threshold,clean_fpr=float(np.mean(neg>threshold)),tpr=float(np.mean(pos>threshold))))
        save_csv(out/'within_recording_auroc.csv',metrics)
        save_csv(out/'operating_points.csv',operating)
        save_csv(out/'input_coverage.csv',coverage)
        progress('Full recording scored for all 30 conditions',recording=sid,stage='scored')
    rng=np.random.default_rng(42)
    draws=rng.integers(0,len(pools['final']),(2000,len(pools['final'])))
    summaries=[]
    selections=[('ALL',0)]+[('MACRO',s) for s in range(1,6)]+[(c,s) for c in CORRUPTIONS for s in range(1,6)]
    for family,severity in selections:
        for w in WIDTHS:
            values=[]
            for sid in pools['final']:
                chosen=[r['auroc'] for r in metrics if r['recording']==sid and r['window']==w and r['branch']=='fused'
                        and (family in ('ALL','MACRO') or r['family']==family) and (severity==0 or r['severity']==severity)]
                values.append(np.mean(chosen))
            values=np.array(values)
            samples=values[draws].mean(1)
            summaries.append(dict(family=family,severity=severity,window=w,mean_auroc=float(values.mean()),
                                  ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),
                                  n_recordings=len(values),min_recording=float(values.min()),max_recording=float(values.max())))
    save_csv(out/'summary.csv',summaries)
    manifest.update(status='complete',seconds=time.perf_counter()-started,
                    test_condition_frames=manifest['test_frames_per_condition']*31,
                    all_descriptor_rows=manifest['fit_frames']+manifest['calibration_frames']+manifest['test_frames_per_condition']*31,
                    model_sha256=sha(model_path),peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (out/'protocol.json').write_text(json.dumps(manifest,indent=2))
    report=['# Full-sequence input-histogram MDD', '',
            'Paper-pinned submitted MDD scorer, PCA rank 3. No task network or PLIF execution.',
            f"12 full fit recordings ({manifest['fit_frames']} frames); 8 full calibration recordings ({manifest['calibration_frames']} frames); 12 full test recordings ({manifest['test_frames_per_condition']} frames per condition).",
            'Canonical paper pools are recording-disjoint. Every frame is processed; persistence resets only at recording boundaries.',
            'No warm-up/prefix exclusion. No cross-recording score pooling for AUROC.', '',
            '## W=64 mean within-recording AUROC', '',
            '| Corruption | S1 | S2 | S3 | S4 | S5 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for family in list(CORRUPTIONS)+['MACRO']:
        values=[next(r['mean_auroc'] for r in summaries if r['family']==family and r['severity']==severity and r['window']==64) for severity in range(1,6)]
        report.append('| '+family+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    report+=['','## All-condition mean by score window','','| Window | Mean AUROC | Recording-bootstrap 95% interval |',
             '| ---: | ---: | --- |']
    for row in summaries:
        if row['family']=='ALL':
            report.append(f"| {row['window']} | {row['mean_auroc']:.3f} | [{row['ci_low']:.3f}, {row['ci_high']:.3f}] |")
    report+=['','## Scope and reproducibility','',
             '- Same submitted MDD class and unchanged descriptor/persistence methods, parameterized for 6 input moments, 4 dispersion statistics and one 20-entry organization block.',
             '- B2 uses all global input moments because input has no deep layer. This and PCA rank 3 are explicit dimensional adaptations, not literal identity to the 2112-D membrane monitor.',
             '- Parallel lanes are independent conditions/recordings; frames stay chronological. Validation checks original sequential descriptors within float32 rounding and exact persistence maps/statistics.',
             '- Features and scores cover complete recordings. Partial aggregation tails follow the paper rule, retaining tails at least half the window length.',
             '- Calibrated operating points are in operating_points.csv; AUROC alone does not validate false-alarm control.',
             '- Intermittent corruption windows with no directly modified input are included, not selected away; input_coverage.csv reports their counts.',
             '- This is an input-monitor experiment. Earlier small membrane pilots use different data/history budgets and cannot be directly compared to these numbers.',
             '- The submitted benchmark corrupts histograms after preprocessing; this experiment does not establish raw-event sensor realism.',
             f"- Total descriptor rows: {manifest['all_descriptor_rows']:,}; elapsed {manifest['seconds']:.1f}s."]
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report),flush=True)


if __name__=='__main__':
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    # An accidental network path must fail, not silently contaminate the input
    # baseline. Descriptor-only backend construction does not instantiate nodes.
    from experiments.input_quantile_batching import batch_quantiles
    with patch.object(MultiStepParametricLIFNode,'__init__',side_effect=RuntimeError('PLIF construction forbidden for input baseline')), \
         patch.object(MultiStepParametricLIFNode,'forward',side_effect=RuntimeError('PLIF forward forbidden for input baseline')), \
         batch_quantiles():
        main()
