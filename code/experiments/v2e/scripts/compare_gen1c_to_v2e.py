"""Direct upstream-v2e comparison on known synthetic intensity sequences."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import sys,json,hashlib,subprocess,time,logging,csv,gc,argparse
from pathlib import Path
ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(CODE/'external/v2e')]
import numpy as np
import torch
from v2ecore.emulator import EventEmulator
from conference_code.event_corruption.gen1.representations import StackedHistogram
from conference_code.event_corruption.bins.registry import apply_corruption,CORRUPTIONS

OUT=ROOT/'artifacts/runs/revision/gen1c_v2e_physical_comparison'
COMMIT='cac638444557a224ba6ee5c29260916f152c00bd'
UNCAPPED=False
SCHEDULES={'threshold_sigma':[.01,.02,.03,.05,.08],
           'bandwidth_hz':[300,150,60,30,10],
           'leak_hz':[.01,.03,.1,.3,1.],
           'shot_hz':[.1,.5,1.,5.,10.]}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def intensity(t,scene):
    y,x=np.mgrid[:240,:304]
    # Smooth known brightness, directly sampled; no event reconstruction.
    logvalue=np.log(110. if scene=='bright' else 8.)
    logvalue=logvalue+.55*np.sin(2*np.pi*(x/48.-8*t))+.25*np.sin(2*np.pi*(y/64.+3*t))
    return np.clip(np.rint(np.exp(logvalue)),1,255).astype(np.uint8)

def histogram(events):
    maker=StackedHistogram(10,240,304,count_cutoff=10,fastmode=True)
    result=np.empty((20,20,240,304),np.uint32 if UNCAPPED else np.uint8)
    events=events[np.argsort(events[:,0],kind='stable')]
    for i in range(20):
        a,b=np.searchsorted(events[:,0],[i*.05,(i+1)*.05],side='left');e=events[a:b]
        x=torch.from_numpy(e[:,1].astype(np.int64));y=torch.from_numpy(e[:,2].astype(np.int64))
        pol=torch.from_numpy((e[:,3]>0).astype(np.int64));t=torch.from_numpy(np.rint(e[:,0]*1e6).astype(np.int64))
        if UNCAPPED:
            # Match original adaptive temporal bins, but accumulate in int64
            # without count clipping or uint8 wrap-around.
            if not len(e):result[i]=0;continue
            ti=(((t-t[0])/max(t[-1]-t[0],1))*10).floor().clamp(max=9).long()
            indices=x+304*y+240*304*ti+10*240*304*pol
            counts=torch.bincount(indices,minlength=20*240*304).reshape(20,240,304).numpy()
            assert int(counts.sum(dtype=np.int64))==len(e)
            assert counts.max()<=np.iinfo(np.uint32).max
            result[i]=counts.astype(np.uint32)
            # The legacy constructor wraps uint8 before capping. Verify the
            # same pixel/polarity/bin assignments independently against it.
            np.testing.assert_array_equal(maker.construct(x,y,pol,t).numpy(),np.minimum(counts%256,10).astype(np.uint8))
        else:
            result[i]=maker.construct(x,y,pol,t).numpy()
    return result

def simulate(scene,case,dt=.001):
    cfg=dict(pos_thres=.2,neg_thres=.2,sigma_thres=0.,cutoff_hz=0.,leak_rate_hz=0.,
             shot_noise_rate_hz=0.,refractory_period_s=0.,photoreceptor_noise=False,
             leak_jitter_fraction=0.,noise_rate_cov_decades=0.,seed=42,device='cuda',output_width=304,output_height=240)
    family=case['family'];value=case['value']
    key={'threshold_sigma':'sigma_thres','bandwidth_hz':'cutoff_hz','leak_hz':'leak_rate_hz','shot_hz':'shot_noise_rate_hz'}
    if family in key:cfg[key[family]]=value
    em=EventEmulator(**cfg)
    if family in ('official_clean','official_noisy'):em.set_dvs_params(family.split('_')[1])
    chunks=[]
    for i in range(round(1/dt)+1):
        e=em.generate_events(intensity(i*dt,scene),i*dt)
        if e is not None and len(e):chunks.append(e)
    events=np.concatenate(chunks) if chunks else np.empty((0,4))
    events=events[(events[:,0]>=0)&(events[:,0]<1.)]
    h=histogram(events)
    del em;gc.collect();torch.cuda.empty_cache()
    return h,len(events),cfg

def metrics(h,ref):
    x=h.astype(np.int64);r=ref.astype(np.int64)
    total=float(x.sum(dtype=np.int64));base=float(r.sum(dtype=np.int64));den=max(base,1)
    mass=x.sum((0,1),dtype=np.float64).ravel();sort=np.sort(mass)
    top=sort[-max(1,round(len(sort)*.01)):].sum()/max(total,1)
    d=np.abs(x-r);active=(x>0)|(r>0)
    temporal=x.reshape(20,2,10,240,304).sum((1,3,4),dtype=np.float64)
    rt=r.reshape(20,2,10,240,304).sum((1,3,4),dtype=np.float64)
    profile=temporal/np.maximum(temporal.sum(1,keepdims=True),1)
    rp=rt/np.maximum(rt.sum(1,keepdims=True),1)
    spatial=x.sum(1,dtype=np.float64);sr=r.sum(1,dtype=np.float64)
    occupancy=(spatial>0).mean()
    assert total>=0 and base>=0 and 0<=top<=1
    return dict(count_ratio=total/den,relative_l1=float(d.sum(dtype=np.int64)/den),
        changed_active_fraction=float(np.count_nonzero(d)/max(np.count_nonzero(active),1)),
        temporal_profile_l1=float(np.abs(profile-rp).sum(1).mean()),
        spatial_l1=float(np.abs(spatial-sr).sum()/den),top1_percent_mass_fraction=float(top),
        on_fraction=float(x[:,:10].sum(dtype=np.int64)/max(total,1)),active_pixel_fraction=float(occupancy),
        cells_above_clean_cap=int((x>10).sum()),max_cell=int(x.max()))

def main():
    global OUT,UNCAPPED
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--uncapped',action='store_true')
    args=parser.parse_args();UNCAPPED=args.uncapped
    if UNCAPPED:OUT=ROOT/'artifacts/runs/revision/gen1c_v2e_uncapped_comparison'
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'histograms').mkdir(exist_ok=True)
    assert subprocess.check_output(['git','-C',str(CODE/'external/v2e'),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(CODE/'external/v2e'),'diff','--','v2ecore/emulator.py','v2ecore/emulator_utils.py'],text=True)
    torch.set_num_threads(2);logging.disable(logging.WARNING)
    cases=[dict(family='ideal',severity=0,value=0),dict(family='official_clean',severity=0,value=0),dict(family='official_noisy',severity=0,value=0)]
    cases += [dict(family=f,severity=s,value=v) for f,vs in SCHEDULES.items() for s,v in enumerate(vs,1)]
    protocol=dict(status='running',upstream_commit=COMMIT,seed=42,scenes=['bright','dim'],duration_seconds=1.,
        frames_per_scene=20,sampling_dt_s=.001,refined_dt_s=.0005,conditions=cases,
        intensity='Analytic moving log-sinusoidal gratings at mean intensity110 or8, amplitudes .55/.25, spatial periods48/64px, temporal frequencies8/3Hz; rounded uint8.',
        histogram=('Uncapped uint32 counts, int64 accumulation; original adaptive temporal bin assignments, 240x304, 10 bins per polarity, 50ms, half-open windows; assignments verified against original constructor.' if UNCAPPED else 'Unchanged StackedHistogram, 240x304, 10 bins per polarity, 50ms, cutoff10, fastmode=True; half-open windows.'),
        uncapped=UNCAPPED,
        comparisons='All six unchanged Gen1-C operators S1-S5 applied to the paired ideal v2e histograms. Compare each v2e condition to the same ideal baseline. Official noisy also compared to official clean.',
        schedule='Custom one-factor sweeps, not official v2e severity levels. Official clean/noisy use upstream set_dvs_params. Noise settings include upstream defaults/preset values.',
        limitations='Controlled synthetic brightness, not recorded Gen1 intensity; two scenes and one random seed. 1s clips make fixed-per-sequence flood burst coverage unrepresentative of full recordings. No physical calibration or one-to-one mapping for all six families; no task/MDD inference.',
        analysis_note='Count reductions explicitly use int64 on Windows to avoid overflow for flood values. Cached upstream histogram banks are reused unchanged.',
        script_sha256=sha(__file__),upstream_emulator_sha256=sha(CODE/'external/v2e/v2ecore/emulator.py'),
        operators_sha256={f:sha(CODE/f'conference_code/event_corruption/bins/{f}.py') for f in CORRUPTIONS})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[];convergence=[];started=time.perf_counter()
    for scene in protocol['scenes']:
        bank={}
        for c in cases:
            name=c['family']+(f"_S{c['severity']}" if c['severity'] else '')
            path=OUT/'histograms'/f'{scene}_{name}.npz'
            if path.exists():
                with np.load(path) as z:h=z['histograms'];raw=int(z['raw_events'])
            else:
                h,raw,cfg=simulate(scene,c);np.savez_compressed(path,histograms=h,raw_events=raw)
            assert h.dtype==(np.uint32 if UNCAPPED else np.uint8)
            if c['family']=='ideal':baseline=h.copy()
            if c['family'] in ('ideal','official_clean','official_noisy'):bank[c['family']]=h.copy()
            rows.append(dict(scene=scene,source='v2e',family=c['family'],severity=c['severity'],parameter=c['value'],reference='ideal',raw_events=raw,**metrics(h,baseline)))
            print(scene,name,raw,'events',round(time.perf_counter()-started,1),'s',flush=True)
            savecsv(OUT/'measurements.csv',rows)
        rows.append(dict(scene=scene,source='v2e',family='official_noisy_vs_clean',severity=0,parameter=0,reference='official_clean',raw_events=-1,**metrics(bank['official_noisy'],bank['official_clean'])))
        timestamps=np.column_stack((np.arange(20)*50000,np.arange(1,21)*50000))
        for family in CORRUPTIONS:
            for s in range(1,6):
                assert baseline.max()<=255,'Original Gen1-C input contract requires uint8; do not silently truncate.'
                corrupted=apply_corruption(baseline.astype(np.uint8),timestamps,family,s,np.random.default_rng(42))
                assert corrupted.dtype==np.uint8 and corrupted.shape==baseline.shape
                rows.append(dict(scene=scene,source='Gen1-C',family=family,severity=s,parameter=-1,reference='ideal',raw_events=-1,**metrics(corrupted,baseline)))
        for family in ('ideal','official_noisy'):
            case=next(c for c in cases if c['family']==family)
            h,raw,_=simulate(scene,case,.0005)
            convergence.append(dict(scene=scene,family=family,refined_raw_events=raw,**metrics(h,bank[family])))
        savecsv(OUT/'measurements.csv',rows);savecsv(OUT/'sampling_convergence.csv',convergence)
    summary=[]
    for source,family,severity in dict.fromkeys((r['source'],r['family'],r['severity']) for r in rows):
        group=[r for r in rows if (r['source'],r['family'],r['severity'])==(source,family,severity)]
        summary.append(dict(source=source,family=family,severity=severity,**{k:float(np.mean([r[k] for r in group])) for k in metrics(baseline,baseline)}))
    savecsv(OUT/'summary.csv',summary)
    lines=['# Gen1-C compared with direct upstream v2e','',
        'Two known synthetic intensity scenes, 1 second each; no event-to-brightness reconstruction, network execution or MDD refitting. Every condition is retained. These measurements describe simulator agreement, not real-camera calibration.',
        '', '| Source | Condition | S | Count change | Relative L1 | Temporal L1 | Top 1% mass | Max cell |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['source']} | {r['family']} | {r['severity']} | {100*(r['count_ratio']-1):+.1f}% | {r['relative_l1']:.3f} | {r['temporal_profile_l1']:.3f} | {100*r['top1_percent_mass_fraction']:.1f}% | {r['max_cell']:.0f} |")
    lines+=['','## Interpretation and limits','',
        '- Count ratio and relative L1 quantify magnitude; temporal profile L1 and spatial concentration distinguish different structures. Matching these summaries alone does not prove physical equivalence.',
        ('- v2e histogram counts are uncapped and stored in uint32, with int64 accumulation and count-conservation checks. Original bin assignments are independently verified. Gen1-C operators retain their original internal255cap; the input baseline fits uint8 without truncation.' if UNCAPPED else '- v2e histograms cannot exceed10 after the original constructor. Gen1-C hot/flood values can exceed10 because they are injected after construction; that is a representation-range mismatch regardless of scene or simulator settings.'),
        '- Uniform count scaling, bin-block shifts, polarity swaps and rectangular erasure do not reproduce the full threshold/bandwidth/noise models. The simulator comparison does not calibrate these operators.',
        '- The one-factor schedules are ours; their severity labels do not correspond to Gen1-C severity labels. Official noisy-vs-clean is separately retained.',
        '- Short synthetic clips do not establish real-world frequency or full-recording flood behavior. Other illumination, motion, seeds and device settings can change the results.',
        '- Sampling convergence compares1ms to0.5ms for ideal/noisy only. Quantized input and stochastic event realization can change, so this is a sensitivity check rather than a guarantee of continuous-time convergence.',
        '', '## Sampling sensitivity','', '| Scene | Condition | Refined count change | Relative L1 |','|---|---|---:|---:|']
    for r in convergence:lines.append(f"| {r['scene']} | {r['family']} | {100*(r['count_ratio']-1):+.2f}% | {r['relative_l1']:.3f} |")
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    protocol.update(status='complete',seconds=time.perf_counter()-started)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));print('COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
