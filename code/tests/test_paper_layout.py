"""Scorer identity, import compatibility and feature-shape tests."""
from project_paths import ROOT as PROJECT_ROOT, CODE

from pathlib import Path

import numpy as np
import pytest
import torch


def test_frozen_paper_identity():
    from experiments.paper_mdd import assert_paper_mdd
    assert assert_paper_mdd()['scorer_class'] == 'conference_code.analysis.mdd.MDD'


def test_compatibility_names_share_one_implementation():
    import analysis.vmem_utils as old_utils
    import conference_code.analysis.vmem_utils as utils
    from vmem_benchmark.monitor import VmemMonitor
    from conference_code.vmem_benchmark.monitor import VmemMonitor as CanonicalMonitor
    from event_corruption.corrupt.registry import apply_corruption
    from conference_code.event_corruption.bins.registry import apply_corruption as canonical_apply
    assert old_utils is utils
    assert VmemMonitor is CanonicalMonitor
    assert apply_corruption is canonical_apply


def test_retained_sequence_boundaries():
    path = PROJECT_ROOT / 'artifacts/samples/phi/clean.pt'
    if not path.exists():
        pytest.skip('Optional local sample bank is not distributed with source-only checkouts')
    bank = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    assert bank['done_seqs'] == list(range(10))
    assert len(bank['seq_lens']) == 10
    assert sum(bank['seq_lens']) == bank['phi'].shape[0] == bank['phi_spatial'].shape[0]
    assert bank['phi'].shape[1] == 2112
    assert bank['phi_spatial'].shape[1] == 1488


def test_fixed_model_scores_have_expected_branches():
    from conference_code.analysis.mdd import MDD
    model = MDD()
    phi = np.broadcast_to(model.mu_f, (3, len(model.mu_f))).copy()
    spatial = np.zeros((3, 1488), dtype=np.float32)
    result = model.score_branches(phi, spatial)
    assert set(result) == {'B1', 'B2', 'B3', 'fused'}
    np.testing.assert_array_equal(result['fused'], np.maximum.reduce([result[k] for k in ('B1', 'B2', 'B3')]))
