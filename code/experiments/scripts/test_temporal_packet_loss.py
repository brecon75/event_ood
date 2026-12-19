"""Exploratory temporal packet loss; fixed schedule, all outcomes retained."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import sys,json,time,gc,hashlib
from pathlib import Path
ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'HybridDetection')]
import numpy as np
import torch,tables
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from experiments.scripts.evaluate_histogram_stress_map import labels,detect,metric,csvsave,BASE
from experiments.scripts.run_free_rider import build,state_hash
from experiments.parallel_stem_descriptors import ParallelStemDescriptors
from experiments.paper_mdd import MDD
from experiments.fit_submitted_mdd import score_fixed
from experiments.scripts.run_input_full_sequences import windows
from spinnaker_deployment.model import ExactHybrid

OUT=ROOT/'artifacts/runs/revision/temporal_packet_loss_7x256'
SCHEDULE=[1,2,4,6,8]
def corrupt(x,k,sid,t):
    # A deterministic rotating contiguous outage, same bins for both polarities.
    start=(42+sid*37+t*7)%(11-k)
    y=x.clone().reshape(2,10,240,304)
    y[:,start:start+k]=0
    return y.reshape_as(x)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'scores').mkdir(exist_ok=True);(OUT/'detections').mkdir(exist_ok=True)
    p=json.loads((BASE/'protocol.json').read_text());ids=p['completed_recordings']
    sources=[s for s in p['sources'] if s['recording'] in ids]
    protocol=dict(status='prepared',recordings=ids,frames=256,schedule_missing_5ms_bins=SCHEDULE,
        definition='Zero one contiguous interval within each 50ms histogram, same interval for ON/OFF. Start=(42+37*recording+7*frame) mod (11-k). No inter-frame hardware queue simulation.',
        purpose='Exploratory pipeline packet-loss stress, not v2e or physical sensor calibration. Chosen after earlier corruption outcomes.',
        qualification='At least 5 absolute mAP points loss; report all five conditions regardless of outcome.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),frozen_mdd_sha256=p['frozen_mdd_sha256'],
        reference_protocol_sha256=hashlib.sha256((BASE/'protocol.json').read_bytes()).hexdigest())
    meta=OUT/'protocol.json';meta.write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    began=time.perf_counter();model=ExactHybrid().cuda().eval();identity=model.neural_state_hash()
    for s in sources:
        sid=s['recording'];lab=labels(s)
        with tables.open_file(s['path']) as f:
            for sev,k in enumerate(SCHEDULE,1):
                dest=OUT/'detections'/f'{sid}_S{sev}.npz'
                if dest.exists():continue
                dt=[];gt=[];raw=[]
                with torch.inference_mode():
                    for t,ts,g in lab:
                        x=torch.from_numpy(f.root.data[t]).cuda();y=corrupt(x,k,sid,t)
                        assert (y<=x).all() and y.dtype==x.dtype
                        with torch.autocast('cuda',dtype=torch.float16):pred=model(F.pad(y[None].float(),(0,16,0,16)),integrated=False)
                        assert torch.isfinite(pred).all()
                        dt.append(detect(pred,ts,g.dtype));gt.append(g);raw.append(pred[0].float().cpu().numpy())
                np.savez_compressed(dest,detections=np.concatenate(dt),groundtruth=np.concatenate(gt),raw_predictions=np.stack(raw))
        print('task predictions',sid,flush=True)
    assert model.neural_state_hash()==identity
    del model;gc.collect();torch.cuda.empty_cache()
    pooled=[]
    for sev,k in enumerate(SCHEDULE,1):
        dt=[];gt=[]
        for sid in ids:
            with np.load(OUT/'detections'/f'{sid}_S{sev}.npz') as z:dt.append(z['detections']);gt.append(z['groundtruth'])
        ap=metric(dt,gt,OUT/f'task_S{sev}.txt')['AP']
        pooled.append(ap);print('TASK',sev,ap,flush=True)
    csvsave(OUT/'task_map.csv',[dict(severity=i+1,missing_bins=k,map=v) for i,(k,v) in enumerate(zip(SCHEDULE,pooled))])
    stem=build('trained',42);identity=state_hash(stem);mdd=MDD(CODE/'conference_code/models/mdd.pkl')
    for s in sources:
        sid=s['recording']
        if all((OUT/'scores'/f'{sid}_S{i}.npz').exists() for i in range(1,6)):continue
        with tables.open_file(s['path']) as f:
            initial=torch.from_numpy(f.root.data[0]).cuda()
            e=ParallelStemDescriptors(stem,5,vectorized=True)
            e.capture(torch.stack([corrupt(initial,k,sid,0) for k in SCHEDULE]))
            phi=np.empty((256,5,2112),np.float32);spatial=np.empty((256,5,1488),np.float32)
            for t in range(256):
                x=torch.from_numpy(f.root.data[t]).cuda()
                phi[t],spatial[t]=e.replay(torch.stack([corrupt(x,k,sid,t) for k in SCHEDULE]))
                if t%64==0:print('MDD',sid,t,'seconds',round(time.perf_counter()-began),flush=True)
            assert np.isfinite(phi).all() and np.isfinite(spatial).all()
            for lane in range(5):
                np.savez_compressed(OUT/'scores'/f'{sid}_S{lane+1}.npz',**score_fixed(mdd,phi[:,lane],spatial[:,lane]))
            e.monitor._v.clear();e.monitor._pers_acc.clear();e.monitor._compact_spatial_stats=None
            from spikingjelly.clock_driven import functional
            functional.reset_net(stem);del e,phi,spatial;gc.collect();torch.cuda.empty_cache()
    assert state_hash(stem)==identity
    clean=float(json.loads((BASE/'task_performance/protocol.json').read_text())['clean_pooled_map'])
    rows=[]
    for sev,(k,ap) in enumerate(zip(SCHEDULE,pooled),1):
        row=dict(severity=sev,missing_bins=k,map=ap,map_drop_pp=100*(clean-ap),qualifies=100*(clean-ap)>=5)
        for w in [1,64,128]:
            auc=[]
            for sid in ids:
                with np.load(BASE/'scores'/f'{sid}_clean.npz') as z:a=windows(z['fused'],w)
                with np.load(OUT/'scores'/f'{sid}_S{sev}.npz') as z:b=windows(z['fused'],w)
                auc.append(roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b]))
            row[f'auroc_W{w}']=float(np.mean(auc))
        rows.append(row)
    csvsave(OUT/'all_conditions.csv',rows)
    lines=['# Temporal packet loss: exploratory histogram stress','',f'Clean mAP {100*clean:.2f}%; seven previously explored 256-frame prefixes. Frozen checkpoint and MDD. Not v2e.', '', '| Severity | Missing bins | mAP | Loss (pp) | >=5 pp | AUROC W1 | W64 | W128 |','|---|---:|---:|---:|---|---:|---:|---:|']
    for r in rows:lines.append(f"| S{r['severity']} | {r['missing_bins']}/10 | {100*r['map']:.2f}% | {r['map_drop_pp']:.2f} | {r['qualifies']} | {r['auroc_W1']:.3f} | {r['auroc_W64']:.3f} | {r['auroc_W128']:.3f} |")
    lines+=['','All five severities retained. Task-conditioned subset is exploratory and uses task labels. No model changes, MDD refit, score flips or calibration changes. W64/W128 contain only four/two windows per recording. Uses previously validated parallel descriptor implementation; no new independent serial parity experiment.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    protocol.update(status='complete',seconds=time.perf_counter()-began,unchanged_neural_state=True)
    assert hashlib.sha256((CODE/'conference_code/models/mdd.pkl').read_bytes()).hexdigest()==protocol['frozen_mdd_sha256']
    meta.write_text(json.dumps(protocol,indent=2));print(json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':main()
