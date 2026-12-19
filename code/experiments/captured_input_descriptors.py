"""CUDA capture of the unchanged input descriptor operations, with exact persistence."""
import inspect,textwrap,types
import numpy as np
import torch
from experiments.input_histograms import ParallelInputMonitor
from experiments.input_quantile_batching import batch_quantiles


class CapturedInputMonitor(ParallelInputMonitor):
    def gpu_frame(self,frames):
        tensor=frames.float()
        n=self.counter
        def one(frame,acc):
            maps=frame.reshape(2,10,*frame.shape[-2:]).permute(1,0,2,3).unsqueeze(1)
            self.monitor._v={0:[maps]};self.monitor._pers_acc={0:acc};self.monitor._pers_n=n
            p,s=self.monitor.collect_phi_and_spatial()
            return p[0],s[0]
        with torch.inference_mode(),batch_quantiles():
            return torch.vmap(one)(tensor,self.acc)

    @torch.inference_mode()
    def capture(self,frames):
        from vmem_benchmark import monitor as source
        original=inspect.getsource(source.VmemMonitor._compact_spatial_stats)
        assert 'max(1, self._pers_n + 1)' in original
        code=textwrap.dedent(original).replace('max(1, self._pers_n + 1)','(self._pers_n + 1).clamp(min=1)')
        code=code.replace('torch.tensor(COH_QUANTS, device=dev)','self._capture_coh_quantiles')
        code=code.replace('torch.tensor(PERS_QUANTS, device=dev)','self._capture_pers_quantiles')
        self.monitor._capture_coh_quantiles=torch.tensor(source.COH_QUANTS,device=frames.device)
        self.monitor._capture_pers_quantiles=torch.tensor(source.PERS_QUANTS,device=frames.device)
        namespace={};exec(code,vars(source),namespace)
        self.monitor._compact_spatial_stats=types.MethodType(namespace['_compact_spatial_stats'],self.monitor)
        self.counter=torch.zeros((),device=frames.device);self.static_input=frames.clone()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.gpu_frame(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        self.acc.zero_();self.counter.zero_();self.n=0
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.static_output=self.gpu_frame(self.static_input)
        self.acc.zero_();self.counter.zero_();self.n=0

    @torch.inference_mode()
    def frame(self,frames):
        from vmem_benchmark.monitor import PERS_THRESH
        self.static_input.copy_(frames);self.graph.replay();self.n+=1
        # Match original Python-scalar division before strict persistence tests.
        spatial=self.static_output[1];r=(self.acc/max(1,self.n)).flatten(1)
        q=torch.quantile(r,self.monitor._capture_pers_quantiles,dim=1).T
        f=torch.stack([(r>threshold).float().mean(1) for threshold in PERS_THRESH],dim=1)
        spatial[:,20:24]=torch.cat((q,f),dim=1)
        return tuple(x.cpu().numpy().copy() for x in self.static_output)
