"""Prospectively specified histogram approximations; not v2e sensor simulation."""
import torch

SCHEDULES={
    'threshold_mismatch':[.05,.10,.20,.30,.50],
    'background_counts':[.001,.002,.005,.010,.020],
    'throughput_thinning':[16000,8000,4000,2000,1000],
    'refractory_cap':[8,6,4,2,1],
}
DESCRIPTIONS={
    'threshold_mismatch':'Fixed per-pixel lognormal inverse-sensitivity gains (shared across polarity and bins); mean gain1; unbiased stochastic integer rounding; output capped10. Sigma is log-gain SD, not physical contrast-threshold SD.',
    'background_counts':'Independent Poisson additions, lambda counts per polarity/pixel/bin; output capped10. For ten bins/polarity in50ms, expected additions are .4,.8,2,4,8 counts per pixel-second before clipping.',
    'throughput_thinning':'Each5ms temporal bin shares the listed expected count budget across polarities; independent binomial thinning with p=min(1,budget/current total). Budget holds in expectation, not an exact hardware queue or hard cap.',
    'refractory_cap':'Cap total ON+OFF counts per pixel within each5ms bin at the listed integer; allocate retained counts proportionally, rounding ON to nearest integer and assigning remainder OFF. No cross-bin event-time model.',
}


class HistogramStress:
    def __init__(self,family,severity,recording,device='cuda'):
        self.family=family;self.severity=severity;self.value=SCHEDULES[family][severity-1]
        self.seed=42+1000003*int(recording)+1009*list(SCHEDULES).index(family)+37*severity
        self.device=device
        generator=torch.Generator(device=device).manual_seed(self.seed)
        self.gain=None
        if family=='threshold_mismatch':
            sigma=self.value
            self.gain=torch.exp(torch.randn((240,304),generator=generator,device=device)*sigma-.5*sigma*sigma)

    def apply(self,clean,frame):
        if clean.shape!=(20,240,304):raise ValueError('Expected one original20-channel Gen1 histogram')
        x=clean.float()
        generator=torch.Generator(device=self.device).manual_seed(self.seed+15485863*(int(frame)+1))
        if self.family=='threshold_mismatch':
            value=x*self.gain
            whole=value.floor()
            out=whole+(torch.rand(value.shape,device=self.device,generator=generator)<value-whole)
        elif self.family=='background_counts':
            out=x+torch.poisson(torch.full_like(x,self.value),generator=generator)
        elif self.family=='throughput_thinning':
            maps=x.reshape(2,10,240,304)
            total=maps.sum((0,2,3))
            probability=(self.value/total.clamp(min=1)).clamp(max=1)
            out=torch.binomial(maps,probability[None,:,None,None].expand_as(maps),generator=generator).reshape_as(x)
        elif self.family=='refractory_cap':
            maps=x.reshape(2,10,240,304)
            total=maps.sum(0)
            keep=total.clamp(max=self.value)
            on=(maps[0]*keep/total.clamp(min=1)).round()
            out=torch.stack((on,keep-on)).reshape_as(x)
        else:raise ValueError(self.family)
        return out.clamp(0,10).to(torch.uint8)
