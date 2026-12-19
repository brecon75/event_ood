"""CPU checks of chunked_apply: OOM retries, error propagation and empty input."""
import numpy as np
import torch
import pytest

from analysis.vmem_utils import chunked_apply


# chunked_apply: OOM auto-halving

def test_chunked_apply_halves_until_it_fits():
    """A fn that 'OOMs' on chunks > 64 rows must drive the chunk size down and
    still produce the correct full-length result."""
    succeeded = []

    def fn(chunk):
        n = chunk.shape[0]
        if n > 64:
            raise RuntimeError("CUDA out of memory")   # simulated OOM
        succeeded.append(n)
        return chunk.sum(dim=1)

    X = np.random.default_rng(0).random((500, 4)).astype(np.float32)
    out = chunked_apply(fn, X, "cpu", init_chunk=512, min_chunk=8)

    assert out.shape == (500,)
    assert np.allclose(out, X.sum(axis=1), atol=1e-5)
    assert succeeded and max(succeeded) <= 64        # every successful call fit the budget


def test_chunked_apply_raises_when_below_min_chunk():
    """If even min_chunk can't fit, the OOM must surface (not hang or corrupt)."""
    def fn(chunk):
        raise RuntimeError("CUDA out of memory")

    X = np.zeros((10, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="out of memory"):
        chunked_apply(fn, X, "cpu", init_chunk=8, min_chunk=8)


def test_chunked_apply_non_oom_error_propagates():
    """A genuine bug (not OOM) must not be silently swallowed by the halving loop."""
    def fn(chunk):
        raise RuntimeError("size mismatch")

    with pytest.raises(RuntimeError, match="size mismatch"):
        chunked_apply(fn, np.zeros((4, 2), dtype=np.float32), "cpu")


def test_chunked_apply_empty_input_preserves_trailing_dims():
    """Empty input must keep a 2-D shape so consumers doing out[:, 1] don't crash."""
    def fn(chunk):
        return torch.stack([chunk.sum(1), chunk.mean(1)], dim=1)   # (m, 2)

    out = chunked_apply(fn, np.zeros((0, 4), dtype=np.float32), "cpu")
    assert out.shape == (0, 2)
