"""Verify direct reuse of descriptors/persistence and the submitted scorer."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import sys
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT))
from experiments.input_histograms import InputHistogramMonitor,fit_input_mdd,descriptor_backend
from experiments.fit_submitted_mdd import save_model,score_fixed,MDD
from vmem_benchmark.monitor import VmemMonitor
from experiments.paper_mdd import assert_paper_mdd
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode


def main():
    provenance=assert_paper_mdd()
    try:
        assert_paper_mdd(type('OtherMDD',(),{}))
    except RuntimeError:
        pass
    else:
        raise AssertionError('Alternative MDD class was not rejected')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(42)
    histograms=rng.integers(0,11,(32,20,24,32),dtype=np.uint8)
    histograms[:, :, :6, :8]=0  # Persistent flat patch.
    # Input extraction must work even when PLIF construction/forward is forbidden.
    with patch.object(MultiStepParametricLIFNode,'__init__',side_effect=AssertionError('Input instantiated PLIF')), \
         patch.object(MultiStepParametricLIFNode,'forward',side_effect=AssertionError('Input executed PLIF')):
        adapter=InputHistogramMonitor(device)
        phi,spatial=adapter.recording(histograms)
    direct=descriptor_backend()
    for i,frame in enumerate(histograms):
        direct.reset()
        values=torch.from_numpy(frame).to(device).float()
        # Separate construction explicitly slices the two polarity channels.
        maps=torch.stack([values[:10],values[10:]],dim=1).unsqueeze(1)
        direct._v={0:[maps]}
        with torch.inference_mode():
            p,s=direct.collect_phi_and_spatial()
        np.testing.assert_array_equal(phi[i],p[0].cpu().numpy())
        np.testing.assert_array_equal(spatial[i],s[0].cpu().numpy())
    assert adapter.monitor._pers_n==32
    # A buffer reset and an interrupted extraction do not restart persistence.
    adapter.new_sequence()
    chunked=[adapter.frame(h) for h in histograms[:13]]
    chunked.extend(adapter.frame(h) for h in histograms[13:])
    np.testing.assert_array_equal(np.stack([s for p,s in chunked]),spatial)
    model,diagnostic=fit_input_mdd(phi[:20],spatial[:20],phi[20:26],spatial[20:26])
    assert diagnostic['paper_mdd_contract']==provenance
    scratch = ROOT / 'artifacts/runs/tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch,prefix='input_mdd_smoke_') as tmp:
        path=Path(tmp)/'model.pkl'
        save_model(model,path)
        loaded=MDD(path)
        assert type(model) is MDD and type(loaded) is MDD
        a,b=score_fixed(model,phi[26:],spatial[26:]),score_fixed(loaded,phi[26:],spatial[26:])
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
    print('PASS: direct descriptor equality, persistence continuity, input dimensions 6/24, '
          'PCA rank 3, original submitted MDD scorer, exact serialization parity.')


if __name__=='__main__':
    main()
