"""Exact torch.quantile batching for this pinned PyTorch vmap environment.

No approximation or changed interpolation: expose the lane axis to the same
torch.quantile operator, whose built-in vmap fallback otherwise loops lanes.
Only the 1-D, dim=None, keepdim=False calls in the existing descriptor method
are intercepted. Unbatched and other calls go directly to the original operator.
"""
from contextlib import contextmanager
from unittest.mock import patch
import torch

ORIGINAL_QUANTILE=torch.quantile


def lane_quantile(input,q,dim=None,keepdim=False,*,interpolation='linear',out=None):
    ft=torch._C._functorch
    if dim is None and not keepdim and out is None and input.ndim==1 and ft.is_batchedtensor(input):
        level=ft.maybe_current_level()
        values,axis=ft._unwrap_batched(input,level)
        if axis is not None:
            values=values.movedim(axis,0)
            result=ORIGINAL_QUANTILE(values,q,dim=1,interpolation=interpolation)
            batch_axis=1 if isinstance(q,torch.Tensor) and q.ndim else 0
            return ft._add_batch_dim(result,batch_axis,level)
    return ORIGINAL_QUANTILE(input,q,dim=dim,keepdim=keepdim,interpolation=interpolation,out=out)


@contextmanager
def batch_quantiles():
    with patch.object(torch,'quantile',lane_quantile):
        yield
