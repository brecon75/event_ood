"""Fifty additional complete held-out recordings, frozen monitors/thresholds, S5 flood."""
from project_paths import ROOT as PROJECT_ROOT, CODE

from experiments.paths import GEN1_TEST

import argparse,csv,gc,hashlib,json,sys,time
from pathlib import Path
ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'HybridDetection')]
import numpy as np
import tables,torch
from experiments.scripts.run_free_rider import build,Extractor,state_hash
from experiments.parallel_stem_descriptors import ParallelStemDescriptors
from experiments.input_histograms import InputHistogramMonitor,ParallelInputMonitor
from experiments.input_quantile_batching import batch_quantiles
from experiments.fit_submitted_mdd import MDD,score_fixed
from experiments.input_cuda_corruptions import CudaCorruptionPlan
from experiments.input_geometry import sample_params
from experiments.scripts.replay_two_tier_alarms import alarm_masks,starts,episodes,event_result,save_csv,SYSTEMS

BASE=ROOT/'artifacts/runs/revision/two_tier_alarm_replay'
INPUT=ROOT/'artifacts/runs/revision/input_full_sequences'
TRAINED=ROOT/'artifacts/runs/revision/trained_representations_full_sequences'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection(count,previous):
    h=json.loads((ROOT/'artifacts/reference/manifest.json').read_text())
    edges=np.r_[0,np.cumsum(h['seq_lens'])];lo,hi=h['ranges']['final']
    candidates=[(sid,n,int(a),int(b)) for sid,n,a,b in zip(h['done_seqs'],h['seq_lens'],edges[:-1],edges[1:])
                if a>=lo and b<=hi and n>=768 and sid not in previous]
    assert len(candidates)>=count
    chosen=[candidates[i] for i in np.linspace(0,len(candidates)-1,count,dtype=int)]
    labels=sorted((GEN1_TEST).glob('*/labels_v2/labels.npz'))
    result=[]
    for sid,n,a,b in chosen:
        folder=labels[sid].parent.parent
        path=folder/'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
        with tables.open_file(path) as f:assert f.root.data.shape==(n,20,240,304)
        result.append(dict(recording=sid,frames=n,name=folder.name,path=str(path),canonical_frame_range=[a,b],
            bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
    return result,h['ranges']


def summarize(out,protocol,configs):
    event_rows=[];false_rows=[];allmasks={}
    for s in protocol['sources']:
        sid=s['recording'];n=s['frames']
        t=np.load(Path(s['path']).with_name('timestamps_us.npy'))
        assert t.shape==(n,2) and np.all(t[:,1]-t[:,0]==50000) and np.all(t[1:,0]==t[:-1,1])
        with np.load(out/'scores'/f'{sid}.npz') as z:fast=z['input_fused'];mem=z['membrane_fused']
        mask=np.zeros(n,bool)
        centers=sample_params('event_flood',5,42,sid,(n,20,240,304))[0]
        for c,y,x in centers:mask[max(0,int(c)-2):min(n,int(c)+3)]=True
        intervals=episodes(mask);saved={}
        for c in configs:
            budget=c['budget'];clean=alarm_masks(fast[0],mem[0],c);flood=alarm_masks(fast[1],mem[1],c)
            for system,a in clean.items():
                minutes=float((t[-1,1]-t[0,0])/60e6)
                false_rows.append(dict(recording=sid,budget=budget,system=system,frames=n,minutes=minutes,
                    alarm_frames=int(a.sum()),alarm_starts=int(starts(a).sum())))
                saved[f'alpha{budget}_{system}_clean']=a
            for system,a in flood.items():
                saved[f'alpha{budget}_{system}_flood']=a
                for index,(lo,hi) in enumerate(intervals):
                    next_start=intervals[index+1][0] if index+1<len(intervals) else n
                    r=event_result(a,lo,hi,next_start,t)
                    r.update(recording=sid,budget=budget,system=system,severity=5,episode=index,
                        clean_counterpart_new_alarm_during=bool(starts(clean[system])[lo:hi].any()))
                    event_rows.append(r)
            np.savez_compressed(out/'alarm_masks'/f'{sid}.npz',**saved)
    save_csv(out/'flood_episodes.csv',event_rows);save_csv(out/'clean_false_alarms.csv',false_rows)
    summary=[]
    for c in configs:
        budget=c['budget']
        for system in SYSTEMS:
            rr=[r for r in event_rows if r['budget']==budget and r['system']==system]
            ff=[r for r in false_rows if r['budget']==budget and r['system']==system]
            d=[r['delay_ms'] for r in rr if r['new_alarm_during']]
            summary.append(dict(budget=budget,system=system,recordings=len(protocol['sources']),episodes=len(rr),
                any_warning_fraction=float(np.mean([r['alarm_present_during'] for r in rr])),
                new_warnings=sum(r['new_alarm_during'] for r in rr),
                preexisting=sum(r['already_active_before_onset'] for r in rr),
                no_warning_during=sum(not r['alarm_present_during'] for r in rr),
                new_warning_median_ms=float(np.median(d)) if d else '',
                new_warning_p90_ms=float(np.quantile(d,.9)) if d else '',
                late_only=sum(r['late_new_alarm'] for r in rr),
                clean_alarm_frame_fraction=sum(r['alarm_frames'] for r in ff)/sum(r['frames'] for r in ff),
                clean_alarm_starts_per_minute=sum(r['alarm_starts'] for r in ff)/sum(r['minutes'] for r in ff),
                clean_minutes=sum(r['minutes'] for r in ff),
                equal_recording_warning_fraction=float(np.mean([np.mean([r['alarm_present_during'] for r in rr if r['recording']==s['recording']]) for s in protocol['sources']]))))
    save_csv(out/'summary.csv',summary)
    report=['# Expanded held-out two-tier alarm test','',
        f"{len(protocol['sources'])} additional complete recordings; {sum(s['frames'] for s in protocol['sources']):,} clean frames and matched S5 flood frames. "
        'Recording IDs are separate from the original 12 alarm-test recordings, every clean fitting/calibration recording and alarm-calibration recordings. '
        'All recordings come from the canonical final pool. Network weights, both MDD monitors and all alarm thresholds remain frozen. '
        'The primary clean-calibration alarm-frame budget remains 1%; no threshold is adjusted on these test recordings.','',
        '| Alarm | Any warning during S5 flood | New warnings | Already active before onset | No warning during flood | Median / P90 new-warning delay | Clean alarm frames | Clean alarm starts/min |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['budget']!=.01:continue
        med=f"{r['new_warning_median_ms']:.0f}" if r['new_warning_median_ms']!='' else '—'
        q=f"{r['new_warning_p90_ms']:.0f}" if r['new_warning_p90_ms']!='' else '—'
        report.append(f"| {r['system']} | {r['any_warning_fraction']:.1%} | {r['new_warnings']}/{r['episodes']} | {r['preexisting']} | {r['no_warning_during']} | {med} / {q} ms | {r['clean_alarm_frame_fraction']:.2%} | {r['clean_alarm_starts_per_minute']:.2f} |")
    report+=['','The any-warning column includes warnings already active when a later burst begins. New-warning delay is conditional on a new alert, not an unconditional latency guarantee. '
        'Delays use frame-start to decision-frame-end timestamps and exclude compute/communication time. W64 is a trailing window updated each frame, with no slow-path decision during the first63 frames. '
        'Clean frame false-alarm probability and alarm starts/minute are different metrics; only the former was constrained on the separate calibration pool. '
        'All three original clean-calibration budgets (0.1%,1%,5%) are retained in summary.csv. '
        'This expansion tests clean and S5 floods only; it does not enlarge the earlier sustained-corruption evaluation. '
        'Recording selection is independent of new alarm outcomes. The final pool was examined during earlier paper development.','']
    (out/'RESULTS.md').write_text('\n'.join(report),encoding='utf-8')
    print('\n'.join(report),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--sequences',type=int,default=50)
    parser.add_argument('--smoke-only',action='store_true');args=parser.parse_args()
    out=ROOT/f'artifacts/runs/revision/two_tier_alarm_heldout_{args.sequences}'
    out.mkdir(parents=True,exist_ok=True)
    for folder in ('scores','alarm_masks','features'):(out/folder).mkdir(exist_ok=True)
    original=json.loads((BASE/'protocol.json').read_text());assert original['status']=='complete'
    sources,ranges=selection(args.sequences,original['test_recordings'])
    trained=json.loads((TRAINED/'protocol.json').read_text());inp=json.loads((INPUT/'protocol.json').read_text())
    forbidden=set(trained['pools']['fit']+trained['pools']['calib']+inp['pools']['fit']+inp['pools']['calib']+original['calibration_recordings'])
    ids=[s['recording'] for s in sources];assert not set(ids)&forbidden
    assert not set(ids)&set(original['test_recordings'])
    frozen_paths=[INPUT/'input_mdd_pca3.pkl',TRAINED/'membrane/mdd.pkl',ROOT/'HybridDetection/gen1_mAP36.ckpt',BASE/'protocol.json',
        ROOT/'artifacts/reference/manifest.json',CODE/'vmem_benchmark/monitor.py',CODE/'experiments/parallel_stem_descriptors.py',
        CODE/'experiments/input_histograms.py',CODE/'experiments/input_cuda_corruptions.py',CODE/'experiments/scripts/replay_two_tier_alarms.py']
    hashes={str(path.relative_to(ROOT)):sha(path) for path in frozen_paths}
    for path in (INPUT/'input_mdd_pca3.pkl',TRAINED/'membrane/mdd.pkl'):
        assert hashes[str(path.relative_to(ROOT))]==original['source_sha256'][str(path.relative_to(ROOT))]
    protocol=dict(status='prepared',sources=sources,conditions=[['clean',0],['event_flood',5]],
        canonical_ranges=ranges,excluded_original_test_recordings=original['test_recordings'],
        forbidden_clean_fit_calibration_recordings=sorted(forbidden),test_recordings=ids,
        disjoint_from_monitor_fit_calibration_and_alarm_calibration=True,
        selection='50 evenly spaced canonical-final recordings not in original12; minimum768frames; IDs/lengths only.',
        full_sequences=True,prefix_frames=None,frozen_source_sha256=hashes,
        configurations=original['configurations'],inference='AMP FP16 front-end only; fixed-weight original independent B1 reset semantics; two independent clean/flood lanes.',
        refitting=False,alarm_recalibration=False,seed=42,runner_sha256=sha(Path(__file__)))
    fingerprint=hashlib.sha256(json.dumps({k:v for k,v in protocol.items() if k!='status'},sort_keys=True).encode()).hexdigest()
    protocol['fingerprint']=fingerprint;meta=out/'protocol.json'
    if meta.exists():assert json.loads(meta.read_text())['fingerprint']==fingerprint
    else:meta.write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    stem=build('trained',42);identity=state_hash(stem)
    monitors=dict(input=MDD(INPUT/'input_mdd_pca3.pkl'),membrane=MDD(TRAINED/'membrane/mdd.pkl'))
    # Stress the optimized path with both zero-history and saturated flood frames.
    s=sources[0]
    with tables.open_file(s['path']) as f:sample=torch.from_numpy(f.root.data[:72]).cuda()
    params=sample_params('event_flood',5,42,s['recording'],(s['frames'],20,240,304))
    plan=CudaCorruptionPlan('event_flood',params,(s['frames'],20,240,304))
    flood=plan.apply(sample,0);synthetic=sample.clone();synthetic[:8,:,40:100,50:126]=255
    batch=torch.stack((sample,synthetic),dim=1)
    reference=[];input_reference=[]
    for lane in range(2):
        e=Extractor(stem);e.new_sequence();im=InputHistogramMonitor()
        reference.append([e.frame(frame) for frame in batch[:,lane]])
        input_reference.append([im.frame(frame) for frame in batch[:,lane]])
    e=ParallelStemDescriptors(stem,2,vectorized=True);e.capture(batch[0]);im=ParallelInputMonitor(2)
    observed=[];input_observed=[]
    for pair in batch:
        observed.append(e.replay(pair))
        with batch_quantiles():input_observed.append(im.frame(pair))
    validation={}
    for lane in range(2):
        for mode,ref,obs in [('membrane',reference,observed),('input',input_reference,input_observed)]:
            p=np.stack([v[0] for v in ref[lane]]);sp=np.stack([v[1] for v in ref[lane]])
            po=np.stack([v[0][lane] for v in obs]);so=np.stack([v[1][lane] for v in obs])
            np.testing.assert_allclose(po,p,atol=2e-5,rtol=2e-5);np.testing.assert_allclose(so,sp,atol=2e-5,rtol=2e-5)
            before=score_fixed(monitors[mode],p,sp)['fused'];after=score_fixed(monitors[mode],po,so)['fused']
            np.testing.assert_allclose(after,before,atol=2e-5,rtol=2e-5)
            validation[f'{mode}_lane{lane}']=dict(max_abs_moments=float(abs(po-p).max()),
                max_abs_spatial=float(abs(so-sp).max()),max_abs_fused=float(abs(after-before).max()))
    validation.update(status='pass',frames_per_lane=72,saturated_flood_probe=True,weights_unchanged=state_hash(stem)==identity)
    (out/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation),flush=True)
    del e,im,observed,input_observed,reference,input_reference,batch,sample,synthetic,flood
    gc.collect();torch.cuda.empty_cache()
    if args.smoke_only:return
    start=time.perf_counter();protocol['status']='running';meta.write_text(json.dumps(protocol,indent=2))
    for index,s in enumerate(sources):
        sid=s['recording'];n=s['frames'];dest=out/'scores'/f'{sid}.npz';cache_meta=dest.with_suffix('.json')
        if dest.exists() and cache_meta.exists() and json.loads(cache_meta.read_text())['fingerprint']==fingerprint:
            print('Cached',sid,flush=True);continue
        stat=Path(s['path']).stat();assert stat.st_size==s['bytes'] and stat.st_mtime_ns==s['mtime_ns']
        plan=CudaCorruptionPlan('event_flood',sample_params('event_flood',5,42,sid,(n,20,240,304)),(n,20,240,304))
        with tables.open_file(s['path']) as f:
            initial=torch.from_numpy(f.root.data[0]).cuda()
            e=ParallelStemDescriptors(stem,2,vectorized=True);e.capture(torch.stack((initial,plan.apply(initial[None],0)[0])))
            im=ParallelInputMonitor(2)
            mp=np.empty((n,2,2112),np.float32);ms=np.empty((n,2,1488),np.float32)
            ip=np.empty((n,2,6),np.float32);iss=np.empty((n,2,24),np.float32)
            rawhash=hashlib.sha256()
            for at in range(0,n,8):
                raw=f.root.data[at:min(n,at+8)];rawhash.update(raw.tobytes())
                chunk=torch.from_numpy(raw).cuda();corrupted=plan.apply(chunk,at)
                for offset,(frame,fault) in enumerate(zip(chunk,corrupted)):
                    pair=torch.stack((frame,fault));mp[at+offset],ms[at+offset]=e.replay(pair)
                    with batch_quantiles():ip[at+offset],iss[at+offset]=im.frame(pair)
                if at%256==0:
                    progress=dict(recording=sid,completed_recordings=index,total_recordings=len(sources),frame=at,total=n,
                        elapsed_seconds=round(time.perf_counter()-start,1))
                    (out/'progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
        values={}
        for mode,p,sp in [('input',ip,iss),('membrane',mp,ms)]:
            assert np.isfinite(p).all() and np.isfinite(sp).all()
            for lane in range(2):
                predicted=score_fixed(monitors[mode],p[:,lane],sp[:,lane])
                for branch,v in predicted.items():values.setdefault(mode+'_'+branch,[]).append(v)
        np.savez_compressed(dest,**{k:np.stack(v) for k,v in values.items()})
        np.savez_compressed(out/'features'/f'{sid}.npz',input_phi=ip,input_spatial=iss,membrane_phi=mp,membrane_spatial=ms)
        cache_meta.write_text(json.dumps(dict(fingerprint=fingerprint,source=s,clean_pixels_sha256=rawhash.hexdigest()),indent=2))
        assert state_hash(stem)==identity
        del e,im,mp,ms,ip,iss,chunk,corrupted,pair,initial
        gc.collect();torch.cuda.empty_cache()
        print('Completed',index+1,'/',len(sources),'recording',sid,'seconds',round(time.perf_counter()-start,1),flush=True)
    for rel,h in hashes.items():assert sha(ROOT/rel)==h
    protocol.update(status='complete',elapsed_seconds=time.perf_counter()-start,weights_unchanged=True,
        source_files_unchanged=True,clean_test_frames=sum(s['frames'] for s in sources))
    meta.write_text(json.dumps(protocol,indent=2))
    summarize(out,protocol,original['configurations'])


if __name__=='__main__':main()
