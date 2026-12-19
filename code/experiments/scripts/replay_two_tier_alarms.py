"""Clean-calibrated causal input/membrane alarm replay; no inference or refitting."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from experiments.input_geometry import sample_params
from event_corruption.corrupt.event_flood import BURST_RADIUS

INPUT=ROOT/'artifacts/runs/revision/input_full_sequences'
TRAINED=ROOT/'artifacts/runs/revision/trained_representations_full_sequences'
OUT=ROOT/'artifacts/runs/revision/two_tier_alarm_replay'
WIDTH=64
BUDGETS=(.001,.01,.05)
SYSTEMS=('input_W1','membrane_W64','combined')


def save_csv(path,rows):
    assert rows
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def trailing(values,width=WIDTH):
    values=np.asarray(values,np.float64)
    result=np.full(len(values),-np.inf)
    if len(values)>=width:
        # Sum each short window directly: subtracting long prefix sums loses
        # small clean scores after the very large flood-score spikes.
        result[width-1:]=np.lib.stride_tricks.sliding_window_view(values,width).mean(axis=-1,dtype=np.float64)
    return result


def starts(mask):
    return mask & ~np.r_[False,mask[:-1]]


def episodes(mask):
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def calibrate(clean,budget):
    fast=np.concatenate([a for a,b in clean])
    slow=np.concatenate([trailing(b) for a,b in clean])
    mu_f,sd_f=float(fast.mean()),max(float(fast.std()),1e-12)
    valid=slow[np.isfinite(slow)]
    mu_s,sd_s=float(valid.mean()),max(float(valid.std()),1e-12)
    joint=np.maximum((fast-mu_f)/sd_f,(slow-mu_s)/sd_s)
    return dict(budget=budget,fast_threshold=float(np.quantile(fast,1-budget,method='higher')),
        slow_threshold=float(np.quantile(slow,1-budget,method='higher')),
        joint_threshold=float(np.quantile(joint,1-budget,method='higher')),
        fast_mean=mu_f,fast_std=sd_f,slow_mean=mu_s,slow_std=sd_s,
        calibration_frames=len(fast),slow_available_frames=len(valid))


def alarm_masks(fast,membrane,config):
    slow=trailing(membrane)
    zf=(fast-config['fast_mean'])/config['fast_std']
    zs=(slow-config['slow_mean'])/config['slow_std']
    result=dict(input_W1=fast>config['fast_threshold'],
        membrane_W64=slow>config['slow_threshold'],
        combined=(zf>config['joint_threshold']) | (zs>config['joint_threshold']))
    assert np.array_equal(result['combined'],np.maximum(zf,zs)>config['joint_threshold'])
    return result


def event_result(alarm,lo,hi,next_start,times):
    rising=starts(alarm)
    during=np.flatnonzero(rising[lo:hi])+lo
    limit=min(len(alarm),next_start,hi+WIDTH)
    late=np.flatnonzero(rising[hi:limit])+hi
    first=int(during[0]) if len(during) else None
    late_first=int(late[0]) if first is None and len(late) else None
    onset=int(times[lo,0])
    delay=lambda at: (int(times[at,1])-onset)/1000 if at is not None else ''
    return dict(start_frame=int(lo),end_frame_exclusive=int(hi),onset_us=onset,
        end_us=int(times[hi-1,1]),duration_ms=(int(times[hi-1,1])-onset)/1000,
        available_at_onset=bool(lo>=WIDTH-1),already_active_before_onset=bool(lo>0 and alarm[lo-1]),
        alarm_present_during=bool(alarm[lo:hi].any()),new_alarm_during=first is not None,
        first_alarm_frame=first if first is not None else '',delay_ms=delay(first),
        late_new_alarm=late_first is not None,late_alarm_frame=late_first if late_first is not None else '',
        late_delay_ms=delay(late_first),late_followup_end_frame=int(limit))


def self_check():
    x=np.arange(1,91,dtype=np.float64)
    y=trailing(x)
    assert np.isneginf(y[:63]).all()
    np.testing.assert_allclose(y[63:],[x[i-63:i+1].mean() for i in range(63,len(x))],atol=1e-12)
    assert np.array_equal(trailing(x[:80]),y[:80])
    assert episodes(np.array([0,1,1,0,1],bool))==[(1,3),(4,5)]
    times=np.c_[np.arange(10)*50000,(np.arange(10)+1)*50000]
    a=np.array([0,0,1,1,0,1,0,0,0,0],bool)
    r=event_result(a,2,4,8,times);assert r['new_alarm_during'] and r['delay_ms']==50.
    r=event_result(a,3,5,8,times);assert r['already_active_before_onset'] and not r['new_alarm_during']
    assert r['late_new_alarm'] and r['late_delay_ms']==150.
    assert not alarm_masks(np.ones(3),np.ones(3),dict(fast_threshold=1.,slow_threshold=1.,
        fast_mean=0.,fast_std=1.,slow_mean=0.,slow_std=1.,joint_threshold=1.))['combined'].any()


def main():
    self_check()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'alarm_masks').mkdir(exist_ok=True)
    p=json.loads((TRAINED/'protocol.json').read_text())
    ip=json.loads((INPUT/'protocol.json').read_text())
    assert p['pools']==ip['pools'] and p['conditions']==ip['conditions']
    assert json.loads((TRAINED/'verification.json').read_text())['matched_recordings']
    assert json.loads((INPUT/'verification.json').read_text())['full_recording_coverage']
    pools=p['pools']; sources={s['recording']:s for s in p['sources']}
    assert not(set(pools['calib'])&set(pools['final']))
    used={}
    def record(path):
        used[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [TRAINED/'protocol.json',INPUT/'protocol.json',
            TRAINED/'membrane/mdd.pkl',INPUT/'input_mdd_pca3.pkl',
            CODE/'experiments/input_geometry.py',CODE/'event_corruption/corrupt/event_flood.py']:
        record(path)
    def times(sid):
        path=Path(sources[sid]['path']).with_name('timestamps_us.npy');record(path)
        t=np.load(path)
        assert t.shape==(sources[sid]['frames'],2)
        assert np.all(t[:,1]-t[:,0]==50000) and np.all(t[1:,0]==t[:-1,1])
        return t
    fpath=INPUT/'calibration_scores.npz';mpath=TRAINED/'membrane/calibration_scores.npz'
    record(fpath);record(mpath)
    clean=[];cal_times={};at=0
    with np.load(fpath) as fi,np.load(mpath) as me:
        m=me['fused']
        for sid in pools['calib']:
            n=sources[sid]['frames'];a=fi[f's{sid}_fused'].copy();b=m[at:at+n].copy();at+=n
            assert len(a)==len(b)==n and np.isfinite(a).all() and np.isfinite(b).all()
            clean.append((a,b));cal_times[sid]=times(sid)
        assert at==len(m)
    configs=[calibrate(clean,budget) for budget in BUDGETS]
    protocol=dict(status='running',calibration_recordings=pools['calib'],test_recordings=pools['final'],
        budgets=list(BUDGETS),primary_budget=.01,budget_unit='Fraction of clean 50ms decision frames with alarm active; not alarm episodes/minute.',
        calibration='Thresholds from clean calibration only, higher quantile, strict greater-than. Combined max of clean-standardized input W1 and membrane trailing W64 scores; calibrate joint max at same budget.',
        startup='Fast available from frame0; slow unavailable until frame63. No state/window crosses recording boundaries. All frames included in false-alarm exposure.',
        window='Causal trailing64, updated each frame; distinct from paper nonoverlapping W64 AUROC windows.',
        episodes='Union of original seed42 flood intervals, merge overlaps and adjacent intervals. All S1-S5 retained.',
        detection='New alarm rising edge during flood, delay from first corrupted frame start to alarm frame end. Already-active and any-alarm coverage reported separately.',
        late='First new alarm after flood end but before next flood, at most64 additional frames. Not credited as during-flood detection.',
        latency='Observation time only; excludes compute/communication latency. Existing model, descriptor, scoring and clean-fit parameters unchanged.',
        sustained='Per-recording mean fraction of alarm-active frames for non-flood corrupted recordings; not event-onset delay.',
        host='Original reset-per-frame matched experiment; no PLIF carry results.',
        severity_selection='All five original severities; primary S5 specified before replay.',
        configurations=configs,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    meta=OUT/'protocol.json';meta.write_text(json.dumps(protocol,indent=2))
    false_rows=[];event_rows=[];coverage=[];schedules=[];clean_alarms={}
    def false_metrics(pool,sid,t,masks,budget):
        exposure=(t[-1,1]-t[0,0])/60e6
        for system,a in masks.items():
            false_rows.append(dict(pool=pool,recording=sid,budget=budget,system=system,frames=len(a),
                alarm_frames=int(a.sum()),alarm_starts=int(starts(a).sum()),minutes=float(exposure),
                alarm_frame_fraction=float(a.mean()),alarm_starts_per_minute=float(starts(a).sum()/exposure)))
    for config in configs:
        for sid,(a,b) in zip(pools['calib'],clean):
            masks=alarm_masks(a,b,config)
            false_metrics('calibration',sid,cal_times[sid],masks,config['budget'])
        for system in SYSTEMS:
            selected=[r for r in false_rows if r['pool']=='calibration' and r['budget']==config['budget'] and r['system']==system]
            assert sum(r['alarm_frames'] for r in selected)/sum(r['frames'] for r in selected)<=config['budget']+1e-12
    for sid in pools['final']:
        n=sources[sid]['frames'];t=times(sid)
        fi_path=INPUT/'scores'/f'{sid}.npz';me_path=TRAINED/'membrane/scores'/f'{sid}.npz'
        record(fi_path);record(me_path)
        with np.load(fi_path) as z:fi=z['fused'].copy()
        with np.load(me_path) as z:me=z['fused'].copy()
        assert fi.shape==me.shape==(31,n) and np.isfinite(fi).all() and np.isfinite(me).all()
        saved={}
        for config in configs:
            budget=config['budget'];clean_masks=alarm_masks(fi[0],me[0],config)
            clean_alarms[sid,budget]=clean_masks
            false_metrics('test',sid,t,clean_masks,budget)
            for system,a in clean_masks.items():saved[f'alpha{budget}_{system}_clean']=a
            for lane,(family,severity) in enumerate(p['conditions'][1:],1):
                masks=alarm_masks(fi[lane],me[lane],config)
                for system,a in masks.items():
                    saved[f'alpha{budget}_{system}_{family}_S{severity}']=a
                    if family!='event_flood':
                        coverage.append(dict(recording=sid,budget=budget,system=system,family=family,severity=severity,
                            alarm_frame_fraction=float(a.mean()),any_alarm=bool(a.any())))
                if family!='event_flood':continue
                params=sample_params(family,severity,42,sid,(n,20,240,304))
                raw,ph,pw,add=params;mask=np.zeros(n,bool)
                for center,y,x in raw:
                    mask[max(0,int(center)-BURST_RADIUS):min(n,int(center)+BURST_RADIUS+1)]=True
                spans=episodes(mask)
                if budget==BUDGETS[0]:
                    schedules.append(dict(recording=sid,severity=severity,raw_bursts=len(raw),merged_episodes=len(spans),
                        active_frames=int(mask.sum()),patch_height=ph,patch_width=pw,added_count=add,
                        centers=[int(c) for c,y,x in raw],intervals=[[int(a),int(b)] for a,b in spans]))
                for index,(lo,hi) in enumerate(spans):
                    next_start=spans[index+1][0] if index+1<len(spans) else n
                    for system,a in masks.items():
                        r=event_result(a,lo,hi,next_start,t)
                        r.update(recording=sid,budget=budget,system=system,severity=severity,episode=index,
                            clean_counterpart_new_alarm_during=bool(starts(clean_masks[system])[lo:hi].any()))
                        event_rows.append(r)
        np.savez_compressed(OUT/'alarm_masks'/f'{sid}.npz',**saved)
        print('Replayed recording',sid,flush=True)
    save_csv(OUT/'clean_false_alarms.csv',false_rows)
    save_csv(OUT/'flood_episodes.csv',event_rows)
    save_csv(OUT/'sustained_per_recording.csv',coverage)
    (OUT/'flood_schedules.json').write_text(json.dumps(schedules,indent=2))
    false_summary=[];summary=[];sustained=[]
    for budget in BUDGETS:
        for system in SYSTEMS:
            for pool in ('calibration','test'):
                rr=[r for r in false_rows if r['budget']==budget and r['system']==system and r['pool']==pool]
                false_summary.append(dict(budget=budget,system=system,pool=pool,
                    frames=sum(r['frames'] for r in rr),minutes=sum(r['minutes'] for r in rr),
                    alarm_frame_fraction=sum(r['alarm_frames'] for r in rr)/sum(r['frames'] for r in rr),
                    alarm_starts_per_minute=sum(r['alarm_starts'] for r in rr)/sum(r['minutes'] for r in rr)))
            for severity in range(1,6):
                rr=[r for r in event_rows if r['budget']==budget and r['system']==system and r['severity']==severity]
                d=[r['delay_ms'] for r in rr if r['new_alarm_during']]
                hit=sum(r['new_alarm_during'] for r in rr)
                summary.append(dict(budget=budget,system=system,severity=severity,episodes=len(rr),new_detections=hit,
                    during_flood_fraction=hit/len(rr),no_new_alarm_during=len(rr)-hit,
                    no_alarm_during=sum(not r['alarm_present_during'] for r in rr),
                    delay_median_ms=float(np.median(d)) if d else '',delay_p90_ms=float(np.quantile(d,.9)) if d else '',
                    late_only=sum(r['late_new_alarm'] for r in rr),preexisting=sum(r['already_active_before_onset'] for r in rr),
                    any_alarm_during_fraction=float(np.mean([r['alarm_present_during'] for r in rr])),
                    mean_recording_detection_fraction=float(np.mean([np.mean([r['new_alarm_during'] for r in rr if r['recording']==sid]) for sid in pools['final']])),
                    clean_counterpart_new_alarm_during=sum(r['clean_counterpart_new_alarm_during'] for r in rr)))
            for family in [c for c,s in p['conditions'][1:] if s==5 and c!='event_flood']:
                rr=[r for r in coverage if r['budget']==budget and r['system']==system and r['family']==family and r['severity']==5]
                sustained.append(dict(budget=budget,system=system,family=family,severity=5,
                    mean_alarm_frame_fraction=float(np.mean([r['alarm_frame_fraction'] for r in rr])),
                    recordings_with_any_alarm=sum(r['any_alarm'] for r in rr),recordings=len(rr)))
    save_csv(OUT/'flood_summary.csv',summary);save_csv(OUT/'false_alarm_summary.csv',false_summary)
    save_csv(OUT/'sustained_summary.csv',sustained)
    first_summary=[]
    for budget in BUDGETS:
        for system in SYSTEMS:
            rr=[r for r in event_rows if r['budget']==budget and r['system']==system
                and r['severity']==5 and r['episode']==0]
            assert len(rr)==len(pools['final'])
            first_summary.append(dict(budget=budget,system=system,episodes=len(rr),
                new_detections=sum(r['new_alarm_during'] for r in rr),
                preexisting=sum(r['already_active_before_onset'] for r in rr),
                no_alarm_during=sum(not r['alarm_present_during'] for r in rr),
                before_slow_startup=sum(not r['available_at_onset'] for r in rr),
                detected_delays_ms=[r['delay_ms'] for r in rr if r['new_alarm_during']]))
    (OUT/'first_flood_summary.json').write_text(json.dumps(first_summary,indent=2))
    report=['# Two-tier alarm replay','',
        'Existing frozen matched input/membrane monitor scores; no network inference or MDD refitting. '
        '8 clean calibration recordings; 12 held-out complete test recordings. '
        'Primary operating point: at most 1% alarm-active clean calibration frames for every system. '
        'Thresholds fixed before test replay; additional 0.1% and 5% budgets retained in CSVs.','',
        '## Event flood S5','',
        '| Alarm | Any warning during flood | New warnings during flood | Already active before onset | No warning during flood | Median / P90 new-warning delay | Test clean alarm frames | Test false-alarm starts/min |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for system in SYSTEMS:
        r=next(r for r in summary if r['budget']==.01 and r['system']==system and r['severity']==5)
        f=next(r for r in false_summary if r['budget']==.01 and r['system']==system and r['pool']=='test')
        med=f"{r['delay_median_ms']:.0f} ms" if r['delay_median_ms']!='' else '—'
        q=f"{r['delay_p90_ms']:.0f} ms" if r['delay_p90_ms']!='' else '—'
        report.append(f"| {system} | {r['any_alarm_during_fraction']:.1%} | {r['new_detections']}/{r['episodes']} | {r['preexisting']} | {r['no_alarm_during']} | {med} / {q} | {f['alarm_frame_fraction']:.2%} | {f['alarm_starts_per_minute']:.2f} |")
    report+=['', 'Repeated bursts may arrive while the system is already warning. No new warning is not necessarily a missed flood: the any-warning and no-warning columns distinguish this. New-warning delay is conditional on a new alert, not an unconditional latency guarantee.', '',
        '## First S5 flood in each recording', '',
        '| Alarm | New warnings | Already active before onset | No warning during flood |',
        '|---|---:|---:|---:|']
    for r in first_summary:
        if r['budget']==.01:
            report.append(f"| {r['system']} | {r['new_detections']}/{r['episodes']} | {r['preexisting']} | {r['no_alarm_during']} |")
    startup=next(r['before_slow_startup'] for r in first_summary if r['budget']==.01)
    report+=['',f'{startup}/12 first floods start before the trailing64 membrane window is available. The fast path covers this startup period. This first-flood comparison therefore does not isolate performance after both paths are initialized.']
    report+=['','## S5 sustained-condition alarm coverage','',
        'Fraction of frames with alarm active, averaged equally across recordings; not onset-detection rates.','',
        '| Corruption | Input W1 | Membrane W64 | Combined |','|---|---:|---:|---:|']
    for family in [c for c,s in p['conditions'][1:] if s==5 and c!='event_flood']:
        vals=[next(r['mean_alarm_frame_fraction'] for r in sustained if r['budget']==.01 and r['system']==system and r['family']==family) for system in SYSTEMS]
        report.append('| '+family+' | '+' | '.join(f'{v:.1%}' for v in vals)+' |')
    report+=['','## Definitions and limits','',
        '- Fast alarm: input MDD W1; slow alarm: causal trailing mean of 64 membrane scores, updated every frame. Combined alarm is OR of its two clean-calibrated branches.',
        '- The shared calibration budget controls alarm-active frames, not the number of alarm episodes. Test alarm starts/minute are measured separately; test rates need not equal calibration rates.',
        '- Delay starts at the first corrupted frame start and ends at the alarm frame end. Minimum observable delay is 50 ms. Compute/communication time is excluded.',
        '- Overlapping/adjacent injected bursts are merged into one episode. Only new alarm starts during that episode count as detections; alarms already active before onset are recorded separately. Late alarms are not credited.',
        '- Median/P90 delay is conditional on detection and must be read with the missed-event count. Scores after a flood can retain descriptor history.',
        '- Sustained-condition coverage includes whole-recording effects and startup; it is not task mAP or AUROC. No new task-performance claim is inferred from this replay.',
        '- The two-tier detector uses clean-only threshold calibration. Its combination may improve or worsen individual failure coverage at the matched budget; no test labels tune the fusion.',
        '']
    (OUT/'RESULTS.md').write_text('\n'.join(report),encoding='utf-8')
    for rel,sha in used.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==sha
    protocol.update(status='complete',source_sha256=used,source_files_unchanged=True,
        test_frames_per_condition=sum(sources[sid]['frames'] for sid in pools['final']),
        event_rows=len(event_rows),calibration_frames=sum(len(a) for a,b in clean))
    meta.write_text(json.dumps(protocol,indent=2))
    print('\n'.join(report),flush=True)


if __name__=='__main__':main()
