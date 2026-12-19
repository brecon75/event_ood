"""Catch dimensional/constant-feature failures using disjoint real clean pools."""
from project_paths import ROOT as PROJECT_ROOT, CODE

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
from experiments.fit_submitted_mdd import fit_submitted,save_model,score_fixed,MDD
from experiments.scripts.run_input_full_sequences import sha


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    out=ROOT/'artifacts/runs/revision/trained_representations_full_sequences'
    source=json.loads((ROOT/'artifacts/runs/revision/input_full_sequences/protocol.json').read_text())
    sources={s['recording']:s for s in source['sources']}
    extract=TrainedExtractor()
    banks={}
    started=time.perf_counter()
    for pool,count in [('fit',48),('calib',16)]:
        parts={mode:[] for mode in SPECS}
        for sid in source['pools'][pool][:2]:
            extract.new_sequence()
            with tables.open_file(sources[sid]['path']) as file:
                frames=torch.from_numpy(file.root.data[:count]).cuda()
            for frame in frames:
                values=extract.frame(frame)
                for mode in SPECS:
                    parts[mode].append(values[mode])
        banks[pool]={mode:tuple(np.stack([pair[i] for pair in values]) for i in (0,1)) for mode,values in parts.items()}
    extraction_seconds=time.perf_counter()-started
    diagnostics={}
    for mode,spec in SPECS.items():
        pf,sf=banks['fit'][mode];pc,sc=banks['calib'][mode]
        model,diag=fit_submitted(pf,sf,pc,sc,rank=64,deep_cols=list(range(spec['deep_start'],spec['moment'])),spatial_base=spec['dispersion'])
        path=out/f'smoke_{mode}_mdd.pkl'
        save_model(model,path)
        a,b=score_fixed(model,pc,sc),score_fixed(MDD(path),pc,sc)
        for branch in a:
            assert np.isfinite(a[branch]).all()
            np.testing.assert_array_equal(a[branch],b[branch])
        diagnostics[mode]=dict(fit=96,calibration=32,rank=64,score_finite=True,serialization_parity='bit_exact',
                               exactly_constant_moments=int(np.count_nonzero(np.ptp(pf,axis=0)==0)))
        print(mode,diagnostics[mode],flush=True)
    result=dict(status='pass',extraction_seconds_128_frames=extraction_seconds,
                fit_ids=source['pools']['fit'][:2],calib_ids=source['pools']['calib'][:2],diagnostics=diagnostics,
                extractor_sha256=sha(CODE/'experiments/trained_representations.py'),
                fitter_sha256=sha(CODE/'experiments/fit_submitted_mdd.py'))
    (out/'fit_smoke_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
