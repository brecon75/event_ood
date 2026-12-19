"""Full-sequence matched trained membrane/spike/ANN MDD experiment."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import tables
import torch
from sklearn.metrics import roc_auc_score

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from experiments.trained_representations import TrainedExtractor,SPECS
from experiments.scripts.run_free_rider import cached_clean_hash,state_hash
from experiments.scripts.run_input_full_sequences import windows,save_csv,sha
from experiments.fit_submitted_mdd import fit_submitted,save_model,score_fixed,MDD
from experiments.paper_mdd import assert_paper_mdd
from experiments.input_cuda_corruptions import CudaCorruptionPlan
from experiments.input_geometry import sample_params

INPUT=ROOT/'artifacts/runs/revision/input_full_sequences'
RANDOM=ROOT/'artifacts/runs/revision/free_rider_full_sequences'
OUT=ROOT/'artifacts/runs/revision/trained_representations_full_sequences'
WIDTHS=(1,64,128)
MODES=('input','random','membrane','spike','ann')


def compare(source):
    """Compute and independently verify within-recording metrics on saved scores."""
    rows=[]
    checks=0
    max_error=0.
    sources={s['recording']:s for s in source['sources']}
    for mode in MODES:
        directory=INPUT/'scores' if mode=='input' else RANDOM/'random/scores' if mode=='random' else OUT/mode/'scores'
        for sid in source['pools']['final']:
            with np.load(directory/f'{sid}.npz') as bank:
                scores=bank['fused']
            assert scores.shape==(31,sources[sid]['frames']) and np.isfinite(scores).all()
            for lane,(family,severity) in enumerate(source['conditions'][1:],1):
                for width in WIDTHS:
                    neg,pos=windows(scores[0],width),windows(scores[lane],width)
                    auc=float(roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg,pos]))
                    ordered=np.sort(neg)
                    independent=float(np.mean((np.searchsorted(ordered,pos,side='left')+np.searchsorted(ordered,pos,side='right'))/(2*len(neg))))
                    max_error=max(max_error,abs(auc-independent))
                    assert abs(auc-independent)<1e-12
                    checks+=1
                    rows.append(dict(mode=mode,recording=sid,family=family,severity=severity,window=width,
                                     n_clean=len(neg),n_corrupt=len(pos),auroc=auc))
    save_csv(OUT/'within_recording_auroc.csv',rows)
    ids=source['pools']['final']
    draws=np.random.default_rng(42).integers(0,len(ids),(2000,len(ids)))
    summaries,gaps=[],[]
    selections=[('ALL',0)]+[('MACRO',s) for s in range(1,6)]+[tuple(c) for c in source['conditions'][1:]]
    # Index once rather than repeatedly scan every condition for each group.
    by_key={(r['mode'],r['recording'],r['family'],r['severity'],r['window']):r['auroc'] for r in rows}
    for family,severity in selections:
        selected=[(c,s) for c,s in source['conditions'][1:] if
                  (family in ('ALL','MACRO') or c==family) and (severity==0 or s==severity)]
        for width in WIDTHS:
            vals={}
            for mode in MODES:
                values=np.array([np.mean([by_key[mode,sid,c,s,width] for c,s in selected]) for sid in ids])
                vals[mode]=values
                interval=np.quantile(values[draws].mean(1),[.025,.975])
                summaries.append(dict(mode=mode,family=family,severity=severity,window=width,mean_auroc=float(values.mean()),
                                      ci_low=float(interval[0]),ci_high=float(interval[1]),n_recordings=len(ids)))
            for a,b in [('membrane','spike'),('membrane','ann'),('membrane','random'),('membrane','input'),('spike','input'),('ann','input')]:
                delta=vals[a]-vals[b]
                interval=np.quantile(delta[draws].mean(1),[.025,.975])
                gaps.append(dict(comparison=a+' minus '+b,family=family,severity=severity,window=width,
                                 mean_gap=float(delta.mean()),ci_low=float(interval[0]),ci_high=float(interval[1])))
    save_csv(OUT/'summary.csv',summaries)
    save_csv(OUT/'paired_differences.csv',gaps)
    table={(r['mode'],r['family'],r['severity'],r['window']):r['mean_auroc'] for r in summaries}
    report=['# Matched trained representations versus input and random SNN','',
            '12 full fit / 8 full calibration / 12 full test recordings; all six corruption families '
            'at five severities. Each MDD independently fit/calibrated on the same clean recordings. '
            'Full-recording persistence; per-frame PLIF reset; no-LSTM trained checkpoint. '
            'Every AUROC is within one recording, then equally averaged across recordings.','',
            'One trained backbone/FPN forward supplies membrane, actual binary spikes and '
            'three FPN outputs before the detector head. No task output or corruption labels '
            'are used to fit the monitors. Input uses PCA-3; other representations use PCA-64.','']
    for family,severity,title in [('ALL',0,'All 30 conditions'),('MACRO',5,'S5 mean')]:
        report += [f'## {title}','','| W | Input | Random SNN | Trained membrane | Trained spikes | ANN |',
                   '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for w in WIDTHS:
            report.append(f'| {w} | '+' | '.join(f'{table[m,family,severity,w]:.3f}' for m in MODES)+' |')
        report.append('')
    for w in WIDTHS:
        report += [f'## S5 W={w}','','| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN |',
                   '| --- | ---: | ---: | ---: | ---: | ---: |']
        for c,s in source['conditions'][1:]:
            if s==5:
                report.append('| '+c+' | '+' | '.join(f'{table[m,c,5,w]:.3f}' for m in MODES)+' |')
        report.append('')
    report += ['## Interpretation limits','',
               '- Membrane/spike monitors match layers, channel counts, descriptor code, score code, '
               'clean budgets and execution policy. Binary-spike moment dependencies are retained.',
               '- ANN has one step per frame. Original binwise variance/kurtosis entries are constant; '
               'no synthetic time axis or alternate spatial-moment definition is introduced. '
               'ANN uses three maps rather than four and differs in depth, receptive field and dimension.',
               '- ANN B2 uses the coarsest FPN map; membrane/spike B2 uses the last PLIF layer. '
               'Input B2 uses all six global moments. These adaptations are explicit.',
               '- The host PLIF first axis is the B=1 axis: this experiment follows the packaged '
               'extractor and does not establish benefits from ten sequential PLIF integration steps.',
               '- Random uses one initialization seed. Bootstrap intervals capture recording variability. '
               'Paper tables are historical and are not substituted for the matched trained arm.',
               '- AUROC does not establish threshold transfer or deployment readiness.','']
    (OUT/'RESULTS.md').write_text('\n'.join(report),encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(status='pass',independently_checked_fused_aurocs=checks,
                                                        maximum_auroc_error=max_error,matched_recordings=True,
                                                        full_sequences=True,condition_count=31,widths=WIDTHS),indent=2))
    print('\n'.join(report),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    source=json.loads((INPUT/'protocol.json').read_text())
    assert source['status']=='complete'
    assert json.loads((RANDOM/'protocol.json').read_text())['status']=='complete'
    if args.report_only:
        compare(source)
        return
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if not (OUT/'smoke_verification.json').exists():
        from experiments.validation.trained_representations import main as check_extractor
        check_extractor()
    smoke=json.loads((OUT/'smoke_verification.json').read_text())
    assert smoke['status']=='pass'
    assert smoke['extractor_sha256']==sha(CODE/'experiments/trained_representations.py')
    assert smoke['monitor_sha256']==sha(CODE/'vmem_benchmark/monitor.py')
    if not (OUT/'fit_smoke_verification.json').exists():
        from experiments.validation.trained_mdd_fit import main as check_fit
        check_fit()
    fit_smoke=json.loads((OUT/'fit_smoke_verification.json').read_text())
    assert fit_smoke['status']=='pass'
    assert fit_smoke['extractor_sha256']==smoke['extractor_sha256']
    assert fit_smoke['fitter_sha256']==sha(CODE/'experiments/fit_submitted_mdd.py')
    if not (ROOT/'artifacts/provenance/input_cuda_corruption_validation.json').exists():
        from experiments.validation.input_cuda_corruptions import main as check_corruptions
        check_corruptions()
    cuda_validation=json.loads((ROOT/'artifacts/provenance/input_cuda_corruption_validation.json').read_text())
    assert cuda_validation['result']=='bit_exact' and cuda_validation['cases']==180
    assert cuda_validation['source_sha256']==sha(CODE/'experiments/input_cuda_corruptions.py')
    extractor=TrainedExtractor()
    identity=state_hash(extractor.host)
    assert identity==smoke['host_state_sha256']
    fingerprint={str(path.relative_to(ROOT)):sha(path) for path in [
        CODE/'experiments/trained_representations.py',Path(__file__),CODE/'vmem_benchmark/monitor.py',
        CODE/'experiments/input_cuda_corruptions.py',CODE/'experiments/input_geometry.py',
        CODE/'experiments/fit_submitted_mdd.py',CODE/'analysis/gpu_fit.py',
        ROOT/'HybridDetection/models/detection/spiking_backbone/spike_model_no_lstm.py',
        ROOT/'HybridDetection/models/detection/spiking_backbone/attention.py',
        ROOT/'HybridDetection/models/detection/spiking_backbone/network_blocks.py',
        ROOT/'HybridDetection/models/detection/yolox_extension/models/yolo_pafpn.py']}
    fingerprint.update(host_state_sha256=identity,torch=torch.__version__,precision='AMP float16 forward / float32 descriptors')
    manifest=dict(status='running',paper_mdd=assert_paper_mdd(),pools=source['pools'],sources=source['sources'],
                  conditions=source['conditions'],widths=WIDTHS,specs=SPECS,pca_rank=64,
                  input_pca_rank=3,checkpoint_sha256=smoke['checkpoint_sha256'],host='v1_attention_no_lstm, FPN depth .33',
                  full_sequences=True,warmup_exclusion=0,corruption_seed=42,
                  neuron_state='Reset PLIF before each B=1 frame, matching completed input/random protocol',
                  descriptor_state='Separate persistence for each representation/recording/condition; reset at recording start only',
                  ann_maps=['fpn.C3_p3 output (stride8)','fpn.C3_n3 output (stride16)','fpn.C3_n4 output (stride32)'],
                  ann_temporal_limitation='Singleton bin; temporal variance floor and kurtosis are constant',
                  execution='One backbone + FPN forward per frame supplies all three representations; detector head unnecessary',
                  evaluation='Within-recording AUROC then equal-recording mean; paper partial-window tail rule',
                  fingerprint=fingerprint,smoke_verification=smoke,fit_smoke_verification=fit_smoke,
                  input_protocol_sha256=sha(INPUT/'protocol.json'),random_protocol_sha256=sha(RANDOM/'protocol.json'),
                  bootstrap='2000 paired whole-recording resamples, seed42',
                  fit_frames=source['fit_frames'],calibration_frames=source['calibration_frames'],
                  test_frames_per_condition=source['test_frames_per_condition'],all_forward_frames=source['all_descriptor_rows'])
    (OUT/'protocol.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'features').mkdir(exist_ok=True)
    for mode in SPECS:
        (OUT/mode/'scores').mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    sources={s['recording']:s for s in source['sources']}
    def progress(**data):
        data['seconds_this_invocation']=time.perf_counter()-started
        (OUT/'progress.json').write_text(json.dumps(data,indent=2))
        print(json.dumps(data),flush=True)

    def features(sid,family='clean',severity=0):
        info=sources[sid]
        n=info['frames']
        path=OUT/'features'/f'{sid}_{family}_L{severity}.npz'
        meta=path.with_suffix('.json')
        key=dict(fingerprint=fingerprint,source=info,family=family,severity=severity,corruption_seed=42)
        if path.exists() and meta.exists() and json.loads(meta.read_text())==key:
            with np.load(path) as bank:
                values={mode:(bank[mode+'_phi'],bank[mode+'_spatial']) for mode in SPECS}
            for mode,(p,s) in values.items():
                assert p.shape==(n,SPECS[mode]['moment']) and s.shape==(n,SPECS[mode]['spatial'])
            return values
        stat=Path(info['path']).stat()
        assert stat.st_size==info['h5_bytes'] and stat.st_mtime_ns==info['h5_mtime_ns']
        plan=None if family=='clean' else CudaCorruptionPlan(family,sample_params(family,severity,42,sid,(n,20,240,304)),(n,20,240,304))
        arrays={mode:(np.empty((n,spec['moment']),np.float32),np.empty((n,spec['spatial']),np.float32)) for mode,spec in SPECS.items()}
        extractor.new_sequence()
        clean_hash=hashlib.sha256()
        with tables.open_file(info['path']) as file:
            assert len(file.root.data)==n
            for at in range(0,n,8):
                clean=file.root.data[at:at+8]
                clean_hash.update(clean.tobytes())
                frames=torch.from_numpy(clean).cuda()
                if plan is not None:
                    frames=plan.apply(frames,at)
                for offset,frame in enumerate(frames):
                    results=extractor.frame(frame)
                    for mode,(p,s) in results.items():
                        arrays[mode][0][at+offset]=p;arrays[mode][1][at+offset]=s
                if at%128==0:
                    progress(stage='extracting',pool=info['pool'],recording=sid,family=family,severity=severity,frame=at,total=n)
        assert all(m._pers_n==n for m in extractor.monitors.values())
        assert state_hash(extractor.host)==identity
        for p,s in arrays.values():
            assert np.isfinite(p).all() and np.isfinite(s).all()
        input_path=INPUT/'features'/f'{sid}_{"all31" if info["pool"]=="final" else "clean"}.npz'
        with np.load(input_path) as bank:
            assert cached_clean_hash(bank,info['pool']=='final')==clean_hash.hexdigest()
        np.savez_compressed(path,**{mode+'_'+kind:values[i] for mode,values in arrays.items() for i,kind in enumerate(('phi','spatial'))},
                            clean_input_sha256=np.array(clean_hash.hexdigest()))
        meta.write_text(json.dumps(key,indent=2))
        progress(stage='features_saved',pool=info['pool'],recording=sid,family=family,severity=severity,frames=n)
        return arrays

    banks={}
    for pool in ('fit','calib'):
        parts=[features(sid) for sid in source['pools'][pool]]
        banks[pool]={mode:tuple(np.concatenate([part[mode][i] for part in parts]) for i in (0,1)) for mode in SPECS}
    models={}
    for mode,spec in SPECS.items():
        progress(stage='clean_fit',mode=mode)
        pf,sf=banks['fit'][mode];pc,sc=banks['calib'][mode]
        model,diagnostics=fit_submitted(pf,sf,pc,sc,rank=64,
                                       deep_cols=list(range(spec['deep_start'],spec['moment'])),spatial_base=spec['dispersion'])
        path=OUT/mode/'mdd.pkl';save_model(model,path)
        loaded=MDD(path)
        a,b=score_fixed(model,pc,sc),score_fixed(loaded,pc,sc)
        for branch in a:
            np.testing.assert_array_equal(a[branch],b[branch])
        models[mode]=loaded
        np.savez_compressed(OUT/mode/'calibration_scores.npz',**a)
        diagnostics.update(serialization_score_parity='bit_exact',model_sha256=sha(path),
                           exactly_constant_moment_dimensions=int(np.count_nonzero(np.ptp(pf,axis=0)==0)),
                           exactly_constant_spatial_dimensions=int(np.count_nonzero(np.ptp(sf,axis=0)==0)))
        (OUT/mode/'fit_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    del banks,parts,pf,sf,pc,sc
    for sid in source['pools']['final']:
        predictions={mode:[] for mode in SPECS}
        for family,severity in source['conditions']:
            values=features(sid,family,severity)
            for mode in SPECS:
                predictions[mode].append(score_fixed(models[mode],*values[mode]))
        for mode,predicted in predictions.items():
            np.savez_compressed(OUT/mode/'scores'/f'{sid}.npz',**{branch:np.stack([r[branch] for r in predicted]) for branch in predicted[0]})
        progress(stage='all_conditions_scored',recording=sid)
    compare(source)
    manifest.update(status='complete',seconds_this_invocation=time.perf_counter()-started)
    (OUT/'protocol.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'failure.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc()),indent=2))
        protocol=OUT/'protocol.json'
        if protocol.exists():
            manifest=json.loads(protocol.read_text());manifest.update(status='failed',error=repr(error))
            protocol.write_text(json.dumps(manifest,indent=2))
        raise
