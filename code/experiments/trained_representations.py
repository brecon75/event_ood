"""One trained backbone/FPN pass, original descriptors on membranes/spikes/ANN."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = PROJECT_ROOT
sys.path.insert(0,str(ROOT/'HybridDetection'))
sys.path.insert(0,str(ROOT))
from models.detection.spiking_backbone.spike_model_no_lstm import Backbone
from models.detection.yolox_extension.models.yolo_pafpn import YOLOPAFPN
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
from utils.padding import InputPadderFromShape
from experiments.input_histograms import descriptor_backend

SPECS={
    'membrane':dict(moment=2112,spatial=1488,dispersion=1408,deep_start=1344,channels=[64,128,256,256],steps=10),
    'spike':dict(moment=2112,spatial=1488,dispersion=1408,deep_start=1344,channels=[64,128,256,256],steps=10),
    'ann':dict(moment=2304,spatial=1596,dispersion=1536,deep_start=1536,channels=[256,256,256],steps=1),
}


class TrainedHost(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=Backbone()
        # Checkpoint has one CSP bottleneck per block: round(3*.33)==1.
        self.fpn=YOLOPAFPN(depth=.33,in_stages=(2,3,4),in_channels=(256,256,256),depthwise=False,act='silu')
        saved=torch.load(ROOT/'HybridDetection/gen1_mAP36.ckpt',map_location='cpu',weights_only=False)
        state=saved['state_dict']
        for name,module in [('backbone',self.backbone),('fpn',self.fpn)]:
            prefix=f'mdl.{name}.'
            module.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)


class TrainedExtractor:
    def __init__(self):
        self.host=TrainedHost().eval().cuda()
        self.layers=[m for m in self.host.backbone.modules() if isinstance(m,MultiStepParametricLIFNode)]
        assert len(self.layers)==4
        self.spikes={}
        self.hooks=[layer.register_forward_hook(self._spike_hook(i)) for i,layer in enumerate(self.layers)]
        self.monitors={name:descriptor_backend() for name in SPECS}
        for monitor in self.monitors.values():
            monitor.set_valid_frac((240/256,304/320))
        self.padder=InputPadderFromShape((256,320))
        self.last_maps={}
        self.new_sequence()

    def _spike_hook(self,index):
        def hook(module,inputs,output):
            self.spikes[index]=output.detach()
        return hook

    def new_sequence(self):
        functional.reset_net(self.host.backbone)
        self.h_c=[None,None]
        self.spikes.clear()
        self.last_maps={}
        for monitor in self.monitors.values():
            monitor.new_sequence()

    def frame(self,frame):
        # Checkpoint is the no-LSTM host. Reset PLIF; descriptor history persists.
        functional.reset_net(self.host.backbone)
        self.spikes.clear()
        x=self.padder.pad_tensor_ev_repr(frame[None].float())
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            backbone_features,self.h_c=self.host.backbone(x,self.h_c)
            ann=self.host.fpn(backbone_features)
        assert len(ann)==3 and len(self.spikes)==4
        maps={
            'membrane':{i:[layer.v.detach().float().unsqueeze(1)] for i,layer in enumerate(self.layers)},
            # Original output is (B=1,10,C,H,W); canonical (10,1,C,H,W).
            'spike':{i:[self.spikes[i][0].float().unsqueeze(1)] for i in range(4)},
            'ann':{i:[value.detach().float().unsqueeze(0)] for i,value in enumerate(ann)},
        }
        result={}
        with torch.inference_mode():
            for name,monitor in self.monitors.items():
                monitor._v=maps[name]
                p,s=monitor.collect_phi_and_spatial()
                result[name]=(p[0].cpu().numpy().copy(),s[0].cpu().numpy().copy())
                assert p.shape==(1,SPECS[name]['moment']) and s.shape==(1,SPECS[name]['spatial'])
        self.last_maps=maps
        return result
