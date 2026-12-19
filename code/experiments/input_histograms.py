"""Use the existing membrane descriptor code directly on input histogram maps.

Input layout: (20,H,W), polarity-major ten bins per polarity. The only adapter
is a reshape/permutation to (10,1,2,H,W). All moment, spatial, flatness and causal
persistence calculations are VmemMonitor.collect_phi_and_spatial unchanged.
"""
import numpy as np
import torch
from vmem_benchmark.monitor import VmemMonitor


def descriptor_backend():
    """Initialize only the state used by the original descriptor methods.

    Do not call the model-monitoring constructor: input extraction has no model,
    neurons, or hooks to discover. The descriptor methods themselves are reused
    unchanged, rather than copied into a second implementation.
    """
    backend=VmemMonitor.__new__(VmemMonitor)
    backend._v={}
    backend._spikes={}
    backend._hooks=[]
    backend._selected=None
    backend.valid_frac=(1.,1.)
    backend.new_sequence()
    return backend


class InputHistogramMonitor:
    moment_dimension = 6
    dispersion_dimension = 4
    organization_dimension = 20
    spatial_dimension = 24

    def __init__(self, device='cuda'):
        self.device = device
        self.monitor = descriptor_backend()
        self.new_sequence()

    def new_sequence(self):
        self.monitor.new_sequence()

    def frame(self, histogram):
        tensor = torch.as_tensor(histogram, device=self.device, dtype=torch.float32)
        if tensor.ndim!=3 or tensor.shape[0]!=20:
            raise ValueError('Expected a (20,H,W) polarity-major histogram')
        # This preserves the exact ON/OFF-bin ordering of the host input.
        maps = tensor.reshape(2,10,*tensor.shape[-2:]).permute(1,0,2,3).unsqueeze(1)
        self.monitor.reset()  # Buffer reset, not a persistence reset.
        self.monitor._v = {0:[maps]}
        with torch.inference_mode():
            phi, spatial = self.monitor.collect_phi_and_spatial()
        return phi[0].cpu().numpy().copy(), spatial[0].cpu().numpy().copy()

    def recording(self, histograms):
        self.new_sequence()
        rows = [self.frame(frame) for frame in histograms]
        phi = np.stack([p for p,s in rows])
        spatial = np.stack([s for p,s in rows])
        if not np.isfinite(phi).all() or not np.isfinite(spatial).all():
            raise RuntimeError('Nonfinite input descriptor')
        assert phi.shape[1]==6 and spatial.shape[1]==24
        assert self.monitor._pers_n==len(histograms)
        return phi,spatial


class ParallelInputMonitor:
    """Run the unchanged descriptor method over independent recording lanes.

    vmap parallelizes lanes, not time. Each lane owns a separate persistence
    map and every call advances one actual frame in all active lanes. Float32
    reduction order can differ slightly from sequential execution; validation
    checks continuous statistics and exact accumulated persistence maps.
    """
    def __init__(self, lanes, height=240, width=304, device='cuda'):
        self.monitor=descriptor_backend()
        self.acc=torch.zeros((lanes,height-2,width-2),device=device)
        self.n=0
        self.device=device
        self.lanes=lanes

    def frame(self, frames):
        tensor=torch.as_tensor(frames,device=self.device,dtype=torch.float32)
        if tensor.ndim!=4 or tensor.shape[:2]!=(self.lanes,20):
            raise ValueError('Expected (lanes,20,H,W) histogram inputs')
        n=self.n
        def one(frame,acc):
            maps=frame.reshape(2,10,*frame.shape[-2:]).permute(1,0,2,3).unsqueeze(1)
            self.monitor._v={0:[maps]}
            self.monitor._pers_acc={0:acc}
            self.monitor._pers_n=n
            phi,spatial=self.monitor.collect_phi_and_spatial()
            return phi[0],spatial[0]
        with torch.inference_mode():
            phi,spatial=torch.vmap(one)(tensor,self.acc)
        self.n+=1
        return phi.cpu().numpy().copy(),spatial.cpu().numpy().copy()


def fit_input_mdd(phi_fit, spatial_fit, phi_calib, spatial_calib):
    from experiments.fit_submitted_mdd import fit_submitted
    # Fixed before evaluation: min(64,floor(D/2))=3, leaving a nonzero residual
    # subspace. B2 uses all six global input moments; input has no deep layer.
    return fit_submitted(phi_fit,spatial_fit,phi_calib,spatial_calib,
                         rank=3,deep_cols=list(range(6)),spatial_base=4)
