"""Exact submitted histogram operators on CUDA, with original CPU random draws."""
import numpy as np
import torch


class CudaCorruptionPlan:
    def __init__(self,name,params,shape,device='cuda'):
        self.name,self.params=name,params
        self.device=device
        if name=='hot_pixel':
            ys,xs,add=params
            weights=np.zeros(shape[-2:],np.int16)
            np.add.at(weights,(ys,xs),add)
            self.weights=torch.from_numpy(weights).to(device)
        elif name=='polarity_flip':
            self.mask=torch.as_tensor(params,device=device,dtype=torch.bool)

    def apply(self,clean,start):
        name,params=self.name,self.params
        if name=='hot_pixel':
            return (clean.to(torch.int16)+self.weights[None,None]).clamp(0,255).to(torch.uint8)
        if name=='event_flood':
            bursts,ph,pw,add=params
            out=clean.to(torch.int16)
            end=start+len(clean)
            for center,y,x in bursts:
                lo,hi=max(start,int(center)-2),min(end,int(center)+3)
                if hi>lo:
                    out[lo-start:hi-start,:,int(y):int(y)+ph,int(x):int(x)+pw]+=add
            return out.clamp(0,255).to(torch.uint8)
        if name=='temporal_jitter':
            out=torch.zeros_like(clean)
            for offset,shift in [(0,params[0]),(10,params[1])]:
                if shift==0:
                    out[:,offset:offset+10]=clean[:,offset:offset+10]
                elif shift>0:
                    out[:,offset+shift:offset+10]=clean[:,offset:offset+10-shift]
                else:
                    out[:,offset:offset+10+shift]=clean[:,offset-shift:offset+10]
            return out
        if name=='polarity_flip':
            out=clean.clone()
            mask=self.mask[start:start+len(clean)]
            # torch.where avoids a host sync to inspect the CUDA mask.
            out[:,:10]=torch.where(mask[:,None,None,None],clean[:,10:],clean[:,:10])
            out[:,10:]=torch.where(mask[:,None,None,None],clean[:,:10],clean[:,10:])
            return out
        if name=='event_rate_shift':
            return (clean.float()*params[0]).round().clamp(0,255).to(torch.uint8)
        if name=='spatial_dropout':
            rects,rh,rw=params
            out=clean.clone()
            for y,x in rects:
                out[:,:,y:y+rh,x:x+rw]=0
            return out
        raise ValueError(name)
