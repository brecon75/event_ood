"""Independent B=1 neural forwards; vmap only independent descriptor lanes."""
import numpy as np
import torch
from spikingjelly.clock_driven import functional
from experiments.scripts.run_free_rider import Extractor
from experiments.input_histograms import descriptor_backend
from experiments.input_quantile_batching import batch_quantiles


class ParallelStemDescriptors:
    def __init__(self,stem,lanes,vectorized=False):
        self.extractor=Extractor(stem)
        self.monitor=descriptor_backend()
        self.monitor.set_valid_frac((240/256,304/320))
        self.lanes=lanes
        self.vectorized=vectorized
        self.new_sequence()

    def new_sequence(self):
        self.n=0;self.acc=None
        self.extractor.new_sequence()

    def gpu_frame(self,frames):
        assert len(frames)==self.lanes
        maps=[[] for _ in range(4)]
        with torch.inference_mode():
            if self.vectorized:
                functional.reset_net(self.extractor.stem)
                x=self.extractor.padder.pad_tensor_ev_repr(frames.float())
                x=torch.stack((x[:,:10],x[:,10:]),dim=2)
                maps=[]
                with torch.autocast('cuda',dtype=torch.float16):
                    for block in list(self.extractor.stem.features_01)+list(self.extractor.stem.features_23):
                        x=block.convdown(x)
                        shape=x.shape
                        # One PLIF step; all frame/bin pairs are independent lanes.
                        x=block.neuron(x.reshape(1,self.lanes*10,*shape[2:])).reshape(shape)
                        maps.append(block.neuron.v.detach().float().reshape(shape).clone())
            else:
                for frame in frames:
                    functional.reset_net(self.extractor.stem)
                    x=self.extractor.padder.pad_tensor_ev_repr(frame[None].float())
                    with torch.autocast('cuda',dtype=torch.float16):self.extractor.stem(x)
                    for bank,layer in zip(maps,self.extractor.layers):bank.append(layer.v.detach().float().clone())
                maps=[torch.stack(bank) for bank in maps]
            if self.acc is None:
                self.acc=[torch.zeros((self.lanes,max(4,round(m.shape[-2]*240/256))-2,
                                       max(4,round(m.shape[-1]*304/320))-2),device=m.device) for m in maps]
            n=self.counter if hasattr(self,'counter') else self.n
            def one(v,acc):
                self.monitor._v={i:[value.unsqueeze(1)] for i,value in enumerate(v)}
                self.monitor._pers_acc={i:value for i,value in enumerate(acc)}
                self.monitor._pers_n=n
                p,s=self.monitor.collect_phi_and_spatial()
                return p[0],s[0]
            with batch_quantiles():p,s=torch.vmap(one)(maps,self.acc)
        self.n+=1
        return p,s

    def frame(self,frames):
        p,s=self.gpu_frame(frames)
        return p.cpu().numpy().copy(),s.cpu().numpy().copy()

    @torch.inference_mode()
    def capture(self,frames):
        """Capture identical GPU operations; only persistence count becomes a tensor."""
        import types
        import inspect
        import textwrap
        from vmem_benchmark import monitor as source
        # Reuse the exact method body, replacing only Python max on the frame
        # counter with its equivalent device clamp so replay needs no host sync.
        original=inspect.getsource(source.VmemMonitor._compact_spatial_stats)
        assert 'max(1, self._pers_n + 1)' in original
        code=textwrap.dedent(original).replace('max(1, self._pers_n + 1)','(self._pers_n + 1).clamp(min=1)')
        code=code.replace('torch.tensor(COH_QUANTS, device=dev)','self._capture_coh_quantiles')
        code=code.replace('torch.tensor(PERS_QUANTS, device=dev)','self._capture_pers_quantiles')
        self.monitor._capture_coh_quantiles=torch.tensor(source.COH_QUANTS,device=frames.device)
        self.monitor._capture_pers_quantiles=torch.tensor(source.PERS_QUANTS,device=frames.device)
        namespace={}
        exec(code,vars(source),namespace)
        self.monitor._compact_spatial_stats=types.MethodType(namespace['_compact_spatial_stats'],self.monitor)
        self.counter=torch.zeros((),device=frames.device)
        self.static_input=frames.clone()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.gpu_frame(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        for a in self.acc:a.zero_()
        self.counter.zero_();self.n=0
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.static_output=self.gpu_frame(self.static_input)
        for a in self.acc:a.zero_()
        self.counter.zero_();self.n=0

    @torch.inference_mode()
    def replay(self,frames):
        self.static_input.copy_(frames)
        self.graph.replay()
        self.n+=1
        # Python-scalar division uses different boundary rounding from division
        # by a device scalar. Restore the original operation before applying
        # strict persistence thresholds (notably when n is a multiple of10).
        spatial=self.static_output[1]
        from vmem_benchmark.monitor import PERS_QUANTS,PERS_THRESH
        for layer,acc in enumerate(self.acc):
            r=(acc/max(1,self.n)).flatten(1)
            quantiles=torch.quantile(r,self.monitor._capture_pers_quantiles,dim=1).T
            fractions=torch.stack([(r>threshold).float().mean(1) for threshold in PERS_THRESH],dim=1)
            spatial[:,1408+layer*20+16:1408+layer*20+20]=torch.cat((quantiles,fractions),dim=1)
        return tuple(x.cpu().numpy().copy() for x in self.static_output)
