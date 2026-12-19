"""Matched task mAP and frozen-MDD results, with a predeclared task-loss gate."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import numpy as np
import tables
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = PROJECT_ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'HybridDetection')]
from spinnaker_deployment.model import ExactHybrid
from models.detection.yolox.utils.boxes import postprocess
from utils.evaluation.prophesee.evaluation import evaluate_list
from experiments.histogram_sensor_stress import HistogramStress
from experiments.scripts.run_input_full_sequences import windows

BASE=ROOT/'artifacts/runs/revision/histogram_sensor_stress_20x256'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csvsave(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def labels(source):
    path=Path(source['path']);base=path.parents[2]
    mapping=np.load(path.parent/'objframe_idx_2_repr_idx.npy')
    timestamps=np.load(base/'labels_v2/timestamps_us.npy')
    with np.load(base/'labels_v2/labels.npz') as z:boxes=z['labels'];starts=z['objframe_idx_2_label_idx']
    result=[]
    for j,index in enumerate(mapping):
        if index>=source['evaluated_frames'] or timestamps[j]<500000:continue
        stop=starts[j+1] if j+1<len(starts) else len(boxes)
        gt=boxes[starts[j]:stop].copy()
        if not len(gt):continue
        assert len(np.unique(gt['t']))==1
        assert abs(int(gt['t'][0])-int(timestamps[j]))<=1
        result.append((int(index),int(gt['t'][0]),gt))
    assert result and len({r[0] for r in result})==len(result)
    return result


def detect(prediction,timestamp,dtype):
    result=postprocess(prediction.clone().float(),2,conf_thre=.1,nms_thre=.45)[0]
    if result is None:return np.empty(0,dtype=dtype)
    values=result.cpu().numpy();boxes=np.zeros(len(values),dtype=dtype)
    boxes['t']=timestamp;boxes['x']=values[:,0];boxes['y']=values[:,1]
    boxes['w']=values[:,2]-values[:,0];boxes['h']=values[:,3]-values[:,1]
    boxes['class_id']=values[:,6];boxes['class_confidence']=values[:,4]*values[:,5]
    return boxes


def metric(detections,groundtruth,path):
    log=io.StringIO()
    with contextlib.redirect_stdout(log):
        value=evaluate_list(detections,groundtruth,height=240,width=304,camera='gen1',
                            apply_bbox_filters=True,downsampled_by_2=False,return_aps=True)
    path.write_text(log.getvalue())
    return {k:float(v) for k,v in value.items()}


def mdd_auc(sid,name,width):
    with np.load(BASE/'scores'/f'{sid}_clean.npz') as z:a=windows(z['fused'],width)
    with np.load(BASE/'scores'/f'{sid}_{name}.npz') as z:b=windows(z['fused'],width)
    return float(roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b]))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--drop-pp',type=float,default=5.)
    parser.add_argument('--out',type=Path,default=BASE/'task_performance')
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    (out/'detections').mkdir(exist_ok=True);(out/'evaluation_logs').mkdir(exist_ok=True)
    source_protocol=json.loads((BASE/'protocol.json').read_text())
    assert source_protocol['status']=='stopped_by_user'
    assert sha(CODE/'experiments/histogram_sensor_stress.py')==source_protocol['operators_sha256']
    assert sha(CODE/'conference_code/models/mdd.pkl')==source_protocol['frozen_mdd_sha256']
    ids=source_protocol['completed_recordings']
    sources=[s for s in source_protocol['sources'] if s['recording'] in ids]
    label_bank={s['recording']:labels(s) for s in sources}
    conditions=source_protocol['conditions']
    protocol=dict(status='prepared',recordings=ids,prefix_frames=256,
        labeled_frames={sid:len(v) for sid,v in label_bank.items()},conditions=conditions,
        meaningful_drop_percentage_points=args.drop_pp,
        qualification='Pooled clean mAP minus pooled corrupted mAP >= drop_pp/100; criterion fixed before evaluating predictions. Full unfiltered results retained.',
        task_metric='Prophesee Gen1 COCO AP IoU .50:.95, standard bbox and first .5s filters; pooled recording streams primary, per-recording AP also retained.',
        postprocess=dict(confidence=.1,nms=.45,source='HybridDetection/config/model/hybrid_yolox/default.yaml'),
        precision='AMP FP16, independent B1 reset per labeled frame; no model/monitor fitting.',
        alignment='Original objframe_idx_2_repr_idx and label timestamps; operator seed uses absolute original frame index. Only labeled task frames inferred; saved MDD uses all chronological256frames.',
        source_protocol_sha256=sha(BASE/'protocol.json'),checkpoint_sha256=sha(ROOT/'HybridDetection/gen1_mAP36.ckpt'),
        frozen_mdd_sha256=sha(CODE/'conference_code/models/mdd.pkl'),operators_sha256=sha(CODE/'experiments/histogram_sensor_stress.py'),
        script_sha256=sha(Path(__file__)),
        limitations='Seven prefixes only. Task-conditioned reporting uses task labels and is not an unfiltered or design-blind generalization claim. W128 has only two windows per recording.')
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();protocol['fingerprint']=fingerprint
    meta=out/'protocol.json'
    if meta.exists():assert json.loads(meta.read_text())['fingerprint']==fingerprint
    else:meta.write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    model=ExactHybrid().cuda().eval();identity=model.neural_state_hash()
    began=time.perf_counter();completed=0
    protocol['status']='running';meta.write_text(json.dumps(protocol,indent=2))
    for source in sources:
        sid=source['recording'];frames=label_bank[sid]
        with tables.open_file(source['path']) as h:
            clean_frames={index:torch.from_numpy(h.root.data[index]).cuda() for index,_,_ in frames}
        for family,severity in conditions:
            name='clean' if family=='clean' else f'{family}_S{severity}'
            dest=out/'detections'/f'{sid}_{name}.npz'
            if dest.exists():continue
            plan=None if family=='clean' else HistogramStress(family,severity,sid)
            with np.load(BASE/'scores'/f'{sid}_{name}.npz') as z:expected_counts=z['input_counts']
            predicted=[];truth=[];indices=[];timestamps=[];raw_predictions=[]
            with torch.inference_mode():
                for index,timestamp,gt in frames:
                    clean=clean_frames[index];hist=clean if plan is None else plan.apply(clean,index)
                    counts=torch.stack([hist.sum(dtype=torch.float64),(hist!=clean).sum().to(torch.float64),
                                        (hist.to(torch.int16)-clean.to(torch.int16)).abs().sum().to(torch.float64)]).cpu().numpy()
                    np.testing.assert_array_equal(counts,expected_counts[index])
                    x=F.pad(hist[None].float(),(0,16,0,16))
                    with torch.autocast('cuda',dtype=torch.float16):prediction=model(x,integrated=False)
                    assert torch.isfinite(prediction).all()
                    predicted.append(detect(prediction,timestamp,gt.dtype));truth.append(gt)
                    indices.append(index);timestamps.append(timestamp);raw_predictions.append(prediction[0].float().cpu().numpy())
            tmp=dest.with_suffix('.partial.npz')
            np.savez_compressed(tmp,detections=np.concatenate(predicted),groundtruth=np.concatenate(truth),
                                frames=np.array(indices),timestamps=np.array(timestamps),raw_predictions=np.stack(raw_predictions))
            tmp.replace(dest);completed+=len(frames)
            state=dict(recording=sid,condition=name,labeled_frames=len(frames),completed_labeled_predictions=completed,elapsed_s=time.perf_counter()-began)
            (out/'progress.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
        assert model.neural_state_hash()==identity
    # Evaluate all conditions first. The task-loss gate is a separate final view.
    pooled=[];per_recording=[]
    for family,severity in conditions:
        name='clean' if family=='clean' else f'{family}_S{severity}'
        dt=[];gt=[]
        for source in sources:
            sid=source['recording']
            with np.load(out/'detections'/f'{sid}_{name}.npz') as z:a,b=z['detections'],z['groundtruth']
            dt.append(a);gt.append(b)
            result=metric([a],[b],out/'evaluation_logs'/f'{sid}_{name}.txt')
            per_recording.append(dict(recording=sid,family=family,severity=severity,**result))
        result=metric(dt,gt,out/'evaluation_logs'/f'pooled_{name}.txt')
        pooled.append(dict(family=family,severity=severity,**result))
        print('TASK',name,result,flush=True)
    csvsave(out/'task_per_recording.csv',per_recording);csvsave(out/'task_pooled.csv',pooled)
    assert 'AP' in pooled[0],pooled[0]
    clean=pooled[0]['AP'];joined=[]
    for item in pooled[1:]:
        family,severity=item['family'],item['severity'];name=f'{family}_S{severity}'
        drop=100*(clean-item['AP'])
        row=dict(family=family,severity=severity,clean_map=clean,corrupted_map=item['AP'],
                 map_drop_pp=drop,relative_map_drop_percent=100*(clean-item['AP'])/clean if clean>0 else 0.,
                 meets_task_loss_cutoff=bool(drop>=args.drop_pp),recordings=len(ids))
        for w in [1,64,128]:row[f'frozen_mdd_auroc_W{w}']=float(np.mean([mdd_auc(sid,name,w) for sid in ids]))
        joined.append(row)
    csvsave(out/'all_conditions.csv',joined)
    qualified=[r for r in joined if r['meets_task_loss_cutoff']]
    if qualified:csvsave(out/'qualified_conditions.csv',qualified)
    else:(out/'qualified_conditions.csv').write_text(','.join(joined[0])+'\n')
    lines=['# Task degradation and frozen MDD: matched stopped-pilot prefixes','',
           f"Seven sequences x256frames; {sum(len(v) for v in label_bank.values())} labeled task frames per condition after the initial0.5s exclusion. Clean pooled mAP: **{clean*100:.2f}%**.",
           '',f'Primary meaningful-degradation cutoff: **at least{args.drop_pp:g}percentage points of absolute mAP loss**, agreed before task scoring.',
           '', '| Family | Severity | Corrupted mAP | Drop (pp) | Qualifies | MDD W1 | MDD W64 | MDD W128 |','|---|---:|---:|---:|---|---:|---:|---:|']
    for r in joined:
        lines.append(f"| {r['family']} | S{r['severity']} | {r['corrupted_map']*100:.2f}% | {r['map_drop_pp']:+.2f} | {'yes' if r['meets_task_loss_cutoff'] else 'no'} | {r['frozen_mdd_auroc_W1']:.3f} | {r['frozen_mdd_auroc_W64']:.3f} | {r['frozen_mdd_auroc_W128']:.3f} |")
    lines+=['','## Task-conditioned view','',f'{len(qualified)}of20conditions meet the predeclared cutoff. See qualified_conditions.csv; all other rows remain above and in all_conditions.csv.',
            'This is a task-conditioned analysis, not a replacement for the unfiltered results or evidence of physical severity calibration. mAP is pooled over labeled frames; MDD AUROC is computed within each recording across all256frames and then averaged equally. W64/W128 have only4/2windows per recording.',
            '', 'The detector uses the unchanged strict-loaded checkpoint, matching no-LSTM architecture, original confidence0.1/NMS0.45, and Prophesee Gen1 bbox filters. No MDD scores were recomputed or refitted. Regenerated histogram count/change diagnostics match saved MDD inputs exactly at every evaluated labeled frame. Raw predictions and per-recording task AP are retained.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    protocol.update(status='complete',seconds=time.perf_counter()-began,unchanged_neural_state=model.neural_state_hash()==identity,
                    qualifying_conditions=len(qualified),clean_pooled_map=clean)
    meta.write_text(json.dumps(protocol,indent=2));print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
