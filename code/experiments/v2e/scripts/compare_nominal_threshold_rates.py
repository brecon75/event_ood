"""Uncapped v2e nominal-threshold sweep versus both Gen1-C rate directions."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import sys,json,time,logging,gc,subprocess
from pathlib import Path
ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(CODE/'external/v2e')]
import numpy as np
import torch
from v2ecore.emulator import EventEmulator
from experiments.v2e.scripts import compare_gen1c_to_v2e as helper
from conference_code.event_corruption.bins.event_rate_shift import corrupt_event_rate_shift,EVENT_RATE_PARAMS

OUT=ROOT/'artifacts/runs/revision/v2e_nominal_threshold_rates'
BASE=ROOT/'artifacts/runs/revision/gen1c_v2e_uncapped_comparison'
THRESHOLDS=[.05,.1,.15,.2,.3,.4,.5]
BRANCHES={'under':42,'over':0}

def simulate(scene,threshold,dt=.001):
    em=EventEmulator(pos_thres=threshold,neg_thres=threshold,sigma_thres=0.,cutoff_hz=0.,
        leak_rate_hz=0.,shot_noise_rate_hz=0.,refractory_period_s=0.,photoreceptor_noise=False,
        leak_jitter_fraction=0.,noise_rate_cov_decades=0.,seed=42,device='cuda',output_width=304,output_height=240)
    chunks=[]
    for i in range(round(1/dt)+1):
        e=em.generate_events(helper.intensity(i*dt,scene),i*dt)
        if e is not None and len(e):chunks.append(e)
    events=np.concatenate(chunks) if chunks else np.empty((0,4))
    events=events[(events[:,0]>=0)&(events[:,0]<1.)]
    h=helper.histogram(events)
    assert int(h.sum(dtype=np.int64))==len(events)
    del em;gc.collect();torch.cuda.empty_cache()
    return h,len(events)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'histograms').mkdir(exist_ok=True)
    assert subprocess.check_output(['git','-C',str(CODE/'external/v2e'),'rev-parse','HEAD'],text=True).strip()==helper.COMMIT
    assert not subprocess.check_output(['git','-C',str(CODE/'external/v2e'),'diff','--','v2ecore/emulator.py','v2ecore/emulator_utils.py'],text=True)
    assert np.random.default_rng(BRANCHES['under']).integers(0,2)==0
    assert np.random.default_rng(BRANCHES['over']).integers(0,2)==1
    helper.UNCAPPED=True;torch.set_num_threads(2);logging.disable(logging.WARNING)
    protocol=dict(status='running',upstream_commit=helper.COMMIT,seed=42,scenes=['bright','dim'],duration_s=1.,
        thresholds=THRESHOLDS,reference_threshold=.2,thresholds_applied_to='Both ON and OFF nominal thresholds; sigma=0; other nonidealities disabled.',
        parameter_basis='The v2e paper Table1 uses nominal thresholds0.05-0.5. These sweep points are ours, not published severity levels.',
        intensity='Same known analytic bright/dim sequences as the completed uncapped comparison; no brightness reconstruction.',
        histogram='Uncapped uint32, int64 accumulation, original adaptive temporal bin assignments; full raw-event count conserved.',
        dt_s=.001,refined_dt_s=.0005,refined_thresholds=[.05,.5],gen1c_branch_seeds=BRANCHES,
        gen1c_scales=EVENT_RATE_PARAMS,refitting=False,network_inference=False,
        qualification='Both original under/over branches and all five severities retained. Compare realized counts after original rounding, not requested scaling alone.',
        limitations='Two synthetic1secondscenes, one seed, idealized sensor apart from nominal threshold. Not physical calibration or matched faults. Sparse integer bins can make count scaling discontinuous.',
        script_sha256=helper.sha(__file__),helper_sha256=helper.sha(helper.__file__),
        emulator_sha256=helper.sha(CODE/'external/v2e/v2ecore/emulator.py'),
        operator_sha256=helper.sha(CODE/'conference_code/event_corruption/bins/event_rate_shift.py'),
        base_protocol_sha256=helper.sha(BASE/'protocol.json'))
    meta=OUT/'protocol.json';meta.write_text(json.dumps(protocol,indent=2));began=time.perf_counter()
    rows=[];convergence=[]
    for scene in protocol['scenes']:
        with np.load(BASE/'histograms'/f'{scene}_ideal.npz') as z:baseline=z['histograms'];baseline_raw=int(z['raw_events'])
        assert baseline.dtype==np.uint32 and baseline.max()<=255
        assert int(baseline.sum(dtype=np.int64))==baseline_raw
        for threshold in THRESHOLDS:
            dest=OUT/'histograms'/f'{scene}_threshold_{threshold:g}.npz'
            if dest.exists():
                with np.load(dest) as z:h=z['histograms'];raw=int(z['raw_events'])
            else:
                h,raw=(baseline.copy(),baseline_raw) if threshold==.2 else simulate(scene,threshold)
                np.savez_compressed(dest,histograms=h,raw_events=raw)
            assert int(h.sum(dtype=np.int64))==raw
            rows.append(dict(scene=scene,source='v2e',condition='nominal_threshold',parameter=threshold,severity=0,direction='threshold',
                raw_events=raw,**helper.metrics(h,baseline)))
            helper.savecsv(OUT/'measurements.csv',rows)
            print(scene,'threshold',threshold,'count change',100*(rows[-1]['count_ratio']-1),'seconds',round(time.perf_counter()-began),flush=True)
        ts=np.column_stack((np.arange(20)*50000,np.arange(1,21)*50000))
        for direction,seed in BRANCHES.items():
            for severity in range(1,6):
                h=corrupt_event_rate_shift(baseline.astype(np.uint8),ts,severity,np.random.default_rng(seed))
                factor=EVENT_RATE_PARAMS[severity][0 if direction=='under' else 1]
                expected=np.clip(np.rint(baseline.astype(np.float32)*factor),0,255).astype(np.uint8)
                np.testing.assert_array_equal(h,expected)
                rows.append(dict(scene=scene,source='Gen1-C',condition='event_rate_shift',parameter=factor,severity=severity,direction=direction,
                    raw_events=-1,**helper.metrics(h,baseline)))
        for threshold in (.05,.5):
            h,raw=simulate(scene,threshold,.0005)
            with np.load(OUT/'histograms'/f'{scene}_threshold_{threshold:g}.npz') as z:ref=z['histograms']
            convergence.append(dict(scene=scene,threshold=threshold,refined_raw_events=raw,**helper.metrics(h,ref)))
            helper.savecsv(OUT/'sampling_sensitivity.csv',convergence)
        helper.savecsv(OUT/'measurements.csv',rows)
    summary=[]
    for source,parameter,severity,direction in dict.fromkeys((r['source'],r['parameter'],r['severity'],r['direction']) for r in rows):
        group=[r for r in rows if (r['source'],r['parameter'],r['severity'],r['direction'])==(source,parameter,severity,direction)]
        assert len(group)==2
        summary.append(dict(source=source,parameter=parameter,severity=severity,direction=direction,
            mean_count_change_percent=float(np.mean([100*(r['count_ratio']-1) for r in group])),
            minimum_scene_change_percent=float(min(100*(r['count_ratio']-1) for r in group)),
            maximum_scene_change_percent=float(max(100*(r['count_ratio']-1) for r in group))))
    helper.savecsv(OUT/'summary.csv',summary)
    lines=['# Nominal v2e threshold versus Gen1-C event-rate shift','',
        'Same bright/dim synthetic sequences,1second each. All counts uncapped. Reference: ideal v2e with ON/OFF threshold0.2. Percentages are computed per scene and averaged equally.',
        '', '| v2e nominal ON/OFF threshold | Mean activity change |','|---|---:|']
    for r in summary:
        if r['source']=='v2e':lines.append(f"| {r['parameter']:g} | {r['mean_count_change_percent']:+.2f}% |")
    lines+=['','| Gen1-C severity | Under multiplier | Realized change | Over multiplier | Realized change |','|---|---:|---:|---:|---:|']
    for s in range(1,6):
        a=next(r for r in summary if r['source']=='Gen1-C' and r['severity']==s and r['direction']=='under')
        b=next(r for r in summary if r['source']=='Gen1-C' and r['severity']==s and r['direction']=='over')
        lines.append(f"| S{s} | {a['parameter']:g} | {a['mean_count_change_percent']:+.2f}% | {b['parameter']:g} | {b['mean_count_change_percent']:+.2f}% |")
    lines+=['','## Interpretation','',
        'v2e changes event rate through the nominal contrast threshold before generating events. Gen1-C scales and rounds histogram counts after event generation. These are related rate effects, not identical operations or matched physical faults.',
        'Rounding matters: most nominal histogram cells in these stimuli are0or1. Mild factors can round back to the original count; a factor0.5 rounds a count1to0. The nominal percentage implied by a multiplier is therefore not the realized activity change. Both directions and all severities are reported.',
        'No model, descriptor, MDD parameter or original corruption operator was changed. The previous threshold-mismatch sweep varied spatial threshold dispersion; this experiment instead varies the nominal threshold.',
        '', '## Sampling sensitivity','', '| Scene | Threshold | Count change at0.5ms versus1ms |','|---|---:|---:|']
    for r in convergence:lines.append(f"| {r['scene']} | {r['threshold']:g} | {100*(r['count_ratio']-1):+.2f}% |")
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    assert helper.sha(CODE/'external/v2e/v2ecore/emulator.py')==protocol['emulator_sha256']
    assert helper.sha(CODE/'conference_code/event_corruption/bins/event_rate_shift.py')==protocol['operator_sha256']
    assert len(rows)==34 and len(convergence)==4
    protocol.update(status='complete',seconds=time.perf_counter()-began,rows=len(rows),sampling_checks=len(convergence),unchanged_sources=True)
    meta.write_text(json.dumps(protocol,indent=2));print('COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
