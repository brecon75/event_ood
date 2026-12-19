"""Bitwise checks of every submitted family/severity against original CPU code."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from experiments.input_geometry import sample_params,corrupt_chunk
from event_corruption.corrupt.registry import CORRUPTIONS,apply_corruption
from experiments.input_cuda_corruptions import CudaCorruptionPlan


def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(42)
    cases=0
    for sid in [0,11,212]:
        for shape,start,count in [((9,20,32,32),0,9),((1192,20,240,304),64,8)]:
            clean=rng.integers(0,256,(count,)+shape[1:],dtype=np.uint8)
            device=torch.from_numpy(clean).cuda()
            for name in CORRUPTIONS:
                for severity in range(1,6):
                    params=sample_params(name,severity,42,sid,shape)
                    expected=corrupt_chunk(clean,name,params,start)
                    if start==0:
                        np.testing.assert_array_equal(expected,apply_corruption(clean,None,name,severity,np.random.default_rng([42,sid])))
                    plan=CudaCorruptionPlan(name,params,shape)
                    actual=plan.apply(device,start).cpu().numpy()
                    np.testing.assert_array_equal(actual,expected,err_msg=f'{sid}/{name}/{severity}/{shape}')
                    cases+=1
            np.testing.assert_array_equal(device.cpu().numpy(),clean)
    report=dict(cases=cases,result='bit_exact',clean_inputs='unchanged',
                source_sha256=hashlib.sha256((CODE/'experiments/input_cuda_corruptions.py').read_bytes()).hexdigest(),
                reference='Original registry on complete synthetic recordings; original chunk implementation with full-recording draws on Gen1-size inputs',
                count_range='0..255, including clipping, overlaps, rounding and uint8 extremes')
    (ROOT/'artifacts/provenance/input_cuda_corruption_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
