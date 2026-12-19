"""Real-checkpoint GPU checks before the full matched representation run."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import tables
import torch

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from experiments.trained_representations import TrainedExtractor,SPECS
from experiments.scripts.run_free_rider import build,Extractor,state_hash
from experiments.input_histograms import descriptor_backend
from experiments.input_cuda_corruptions import CudaCorruptionPlan
from experiments.input_geometry import sample_params
from experiments.scripts.run_input_full_sequences import sha
from vmem_benchmark.monitor import VmemMonitor

OUT=ROOT/'artifacts/runs/revision/trained_representations_full_sequences'


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/'artifacts/runs/revision/input_full_sequences/protocol.json').read_text())
    source=next(s for s in protocol['sources'] if s['recording']==212)
    with tables.open_file(source['path']) as file:
        clean=file.root.data[:8]
    extractor=TrainedExtractor()
    initial=state_hash(extractor.host)
    stem=build('trained',42)
    reference=Extractor(stem)
    hooked=VmemMonitor(extractor.host.backbone)
    hooked.set_valid_frac((240/256,304/320))
    batches=[('clean',torch.from_numpy(clean).cuda())]
    for name,severity in [('hot_pixel',5),('temporal_jitter',5),('spatial_dropout',5)]:
        plan=CudaCorruptionPlan(name,sample_params(name,severity,42,212,(source['frames'],20,240,304)),(source['frames'],20,240,304))
        batches.append((name,plan.apply(torch.from_numpy(clean).cuda(),0)))
    records=[]
    repeated=None
    for name,frames in batches:
        extractor.new_sequence();reference.new_sequence();hooked.new_sequence()
        manual={m:descriptor_backend() for m in ('spike','ann')}
        for monitor in manual.values():
            monitor.set_valid_frac((240/256,304/320))
        start=time.perf_counter()
        outputs=[]
        for frame in frames:
            hooked.reset()
            result=extractor.frame(frame)
            expected=reference.frame(frame)
            # Full ANN/LSTM tail cannot alter the stem's membrane descriptors.
            for a,b in zip(result['membrane'],expected):
                np.testing.assert_array_equal(a,b)
            hp,hs=hooked.collect_phi_and_spatial()
            np.testing.assert_array_equal(result['membrane'][0],hp[0].cpu().numpy())
            np.testing.assert_array_equal(result['membrane'][1],hs[0].cpu().numpy())
            for key in ('spike','ann'):
                manual[key]._v=extractor.last_maps[key]
                with torch.inference_mode():
                    p=manual[key].collect_phi()
                    s=manual[key].collect_phi_spatial()
                np.testing.assert_allclose(result[key][0],p[0].cpu().numpy(),rtol=1e-6,atol=1e-7)
                np.testing.assert_allclose(result[key][1],s[0].cpu().numpy(),rtol=1e-6,atol=1e-7)
                for index in manual[key]._pers_acc:
                    torch.testing.assert_close(manual[key]._pers_acc[index],extractor.monitors[key]._pers_acc[index],rtol=0,atol=0)
            # Spike hooks capture actual binary outputs, not membrane proxies.
            for index,values in extractor.last_maps['spike'].items():
                s=values[0]
                assert torch.all((s==0)|(s==1))
                torch.testing.assert_close(s,hooked._spikes[index][0],rtol=0,atol=0)
            for key,(p,s) in result.items():
                assert np.isfinite(p).all() and np.isfinite(s).all()
            # Singleton ANN: variance floor and kurtosis constants per channel.
            for index in range(3):
                p=result['ann'][0][index*768:(index+1)*768]
                np.testing.assert_allclose(p[256:512],1e-8,rtol=1e-5,atol=1e-12)
                np.testing.assert_array_equal(p[512:],-3.)
            assert all(m._pers_n==len(outputs)+1 for m in extractor.monitors.values())
            outputs.append(result)
        records.append(dict(condition=name,frames=len(frames),seconds=time.perf_counter()-start))
        if name=='clean':
            repeated=outputs
    extractor.new_sequence()
    for i,frame in enumerate(batches[0][1]):
        result=extractor.frame(frame)
        for key in SPECS:
            for a,b in zip(result[key],repeated[i][key]):
                np.testing.assert_array_equal(a,b)
    assert state_hash(extractor.host)==initial
    assert extractor.h_c==[None,None], 'Selected checkpoint has no ConvLSTM'
    for hook in hooked._hooks:
        hook.remove()
    result=dict(status='pass',cases=records,membrane_stem_and_hook_parity='bit_exact',
                spike_binary_output_hook_parity='bit_exact',
                descriptor_standalone_parity='rtol 1e-6 / atol 1e-7',
                persistence_map_parity='bit_exact',reset_replay_parity='bit_exact',
                frozen_neural_state=True,host_backbone='v1_attention_no_lstm',ann_singleton_constant_moments_verified=True,
                specs=SPECS,extractor_sha256=sha(CODE/'experiments/trained_representations.py'),
                monitor_sha256=sha(CODE/'vmem_benchmark/monitor.py'),
                checkpoint_sha256=sha(ROOT/'HybridDetection/gen1_mAP36.ckpt'),
                host_state_sha256=initial)
    (OUT/'smoke_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
