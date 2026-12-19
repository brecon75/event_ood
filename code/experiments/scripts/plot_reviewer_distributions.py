"""Plot saved, matched descriptors/scores without fitting or neural inference."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import SymmetricalLogLocator

ROOT = PROJECT_ROOT
TRAINED = ROOT/'artifacts/runs/revision/trained_representations_full_sequences'
INPUT = ROOT/'artifacts/runs/revision/input_full_sequences'
OUT = ROOT/'artifacts/runs/revision/reviewer_distributions'
FAMILIES = ['hot_pixel','event_flood','temporal_jitter','polarity_flip','event_rate_shift','spatial_dropout']
METRICS = ['Bin mean','Bin variance','Excess kurtosis','Spatial variance','Local texture floor','Persistence q99.9']
PANELS = ['Input','Membrane L1','Spikes L1','Membrane L4','Spikes L4']
COLORS = ['#202020','#c7dcef','#94bddd','#609ac5','#3276ac','#084b83']


def summarize(phi, spatial, channels):
    """Semantic summaries fixed before examining corrupted values; no selection."""
    result=[]
    for layer in (range(1) if len(channels)==1 else (0,3)):
        c=channels[layer]; p=3*sum(channels[:layer]); s=2*sum(channels[:layer])
        compact=2*sum(channels)+20*layer
        result.append(np.stack([phi[:,p+i*c:p+(i+1)*c].mean(1) for i in range(3)]+
                               [spatial[:,s:s+c].mean(1), spatial[:,compact], spatial[:,compact+17]],axis=1))
    return result


def ecdf(ax, values, label, color):
    """Equal recording weight, using all frames/windows, without density smoothing."""
    x=np.concatenate(values)
    weights=np.concatenate([np.full(len(v),1/(len(values)*len(v))) for v in values])
    assert np.isfinite(x).all() and len(x)>0
    order=np.argsort(x,kind='stable'); x=x[order]; y=np.cumsum(weights[order])
    # Retain every sample in numeric artifacts, thin rendering only.
    take=np.unique(np.r_[0,np.linspace(0,len(x)-1,min(len(x),1500)).astype(int),len(x)-1])
    ax.plot(x[take],y[take],color=color,lw=1.25,label=label)


def scale(ax, threshold):
    lo,hi=ax.dataLim.intervalx
    if lo==hi:
        lo-=max(abs(lo)*.05,1e-6);hi+=max(abs(hi)*.05,1e-6)
    ax.set_xscale('symlog',linthresh=threshold)
    ax.set_xlim(lo,hi)
    locator=SymmetricalLogLocator(linthresh=threshold,base=10)
    locator.set_params(numticks=5)
    ax.xaxis.set_major_locator(locator)
    ax.tick_params(axis='x',labelsize=8)


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=160)
    fig.savefig(OUT/(name+'.pdf'))
    plt.close(fig)


def window(x,width):
    return np.array([x[i:i+width].mean(dtype=np.float64) for i in range(0,len(x),width)
                     if len(x[i:i+width])>=max(1,width//2)])


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--reuse-summaries',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((TRAINED/'protocol.json').read_text())
    ids=protocol['pools']['final']; conditions=protocol['conditions']
    cache=OUT/'descriptor_summaries.npz'
    inputs=[]
    def record(path):
        inputs.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,
                           mtime_ns=path.stat().st_mtime_ns))
    if args.reuse_summaries:
        previous=json.loads((OUT/'provenance.json').read_text())
        for item in previous['inputs']:
            path=ROOT/item['path']
            assert path.stat().st_size==item['bytes'] and path.stat().st_mtime_ns==item['mtime_ns'], str(path)
        assert hashlib.sha256(cache.read_bytes()).hexdigest()==previous['summary_sha256']
        inputs=[item for item in previous['inputs'] if '/features/' in item['path']]
        with np.load(cache,allow_pickle=False) as z:arrays={key:z[key] for key in z.files}
    else:
        arrays={}
        for sid in ids:
            print(f'Summarizing recording {sid}',flush=True)
            path=INPUT/'features'/f'{sid}_all31.npz'; record(path)
            with np.load(path,allow_pickle=False) as z:
                p,s=z['phi'],z['spatial']
                assert p.shape[1]==len(conditions)
                inp=[summarize(p[:,lane],s[:,lane],[2])[0] for lane in range(len(conditions))]
            for lane,(family,severity) in enumerate(conditions):
                path=TRAINED/'features'/f'{sid}_{family}_L{severity}.npz'; record(path)
                with np.load(path,allow_pickle=False) as z:
                    mem=summarize(z['membrane_phi'],z['membrane_spatial'],[64,128,256,256])
                    spike=summarize(z['spike_phi'],z['spike_spatial'],[64,128,256,256])
                result=np.stack([inp[lane],mem[0],spike[0],mem[1],spike[1]],axis=1)
                assert np.isfinite(result).all()
                arrays[f'{sid}_{lane}']=result
        np.savez_compressed(cache,**arrays)
    legend=[Line2D([0],[0],color=c,label=l) for c,l in zip(COLORS,['Clean','S1','S2','S3','S4','S5'])]
    for metric,name in enumerate(METRICS):
        fig,axes=plt.subplots(6,5,figsize=(18,17),layout='constrained')
        for row,family in enumerate(FAMILIES):
            lanes=[0]+[conditions.index([family,s]) for s in range(1,6)]
            for col,panel in enumerate(PANELS):
                ax=axes[row,col]
                for lane,color in zip(lanes,COLORS):
                    ecdf(ax,[arrays[f'{sid}_{lane}'][:,col,metric] for sid in ids],str(lane),color)
                ax.set_ylim(0,1);ax.grid(alpha=.2)
                scale(ax,.01)
                if row==0:ax.set_title(panel)
                if col==0:ax.set_ylabel(family.replace('_',' ')+'\nCumulative probability')
                if row==5:ax.set_xlabel(name+' (symlog scale)')
        fig.suptitle(name+': clean and S1-S5; equal recording weight',fontsize=15)
        fig.legend(handles=legend,loc='outside lower center',ncol=6)
        save(fig,'descriptor_'+str(metric+1))
    scores={}
    for mode in ('input','membrane','spike'):
        base=INPUT if mode=='input' else TRAINED/mode
        for sid in ids:
            path=base/'scores'/f'{sid}.npz';record(path)
            with np.load(path,allow_pickle=False) as z:
                for branch in ('B1','B2','B3','fused'):
                    scores[f'{mode}_{sid}_{branch}']=z[branch]
    for width in (1,64):
        for branches,name in ((['fused'],'fused'),(['B1','B2','B3'],'branches')):
            rows=[(mode,branch) for mode in ('input','membrane','spike') for branch in branches]
            fig,axes=plt.subplots(len(rows),6,figsize=(20,3*len(rows)),layout='constrained',squeeze=False)
            for row,(mode,branch) in enumerate(rows):
                for col,family in enumerate(FAMILIES):
                    ax=axes[row,col]
                    lanes=[0]+[conditions.index([family,s]) for s in range(1,6)]
                    for lane,color in zip(lanes,COLORS):
                        ecdf(ax,[window(scores[f'{mode}_{sid}_{branch}'][lane],width) for sid in ids],str(lane),color)
                    scale(ax,1);ax.set_ylim(0,1);ax.grid(alpha=.2)
                    if row==0:ax.set_title(family.replace('_',' '))
                    if col==0:ax.set_ylabel(mode+' '+branch+'\nCumulative probability')
                    if row==len(rows)-1:ax.set_xlabel('Score (symlog scale)')
                # A shared x range within each representation/branch avoids severity/family zoom artifacts.
                lo=min(ax.get_xlim()[0] for ax in axes[row]);hi=max(ax.get_xlim()[1] for ax in axes[row])
                for ax in axes[row]:ax.set_xlim(lo,hi)
            fig.suptitle(f'{name.title()} score distributions, W={width}; equal recording weight',fontsize=15)
            fig.legend(handles=legend,loc='outside lower center',ncol=6)
            save(fig,f'scores_{name}_W{width}')
    provenance=dict(status='complete',recordings=ids,conditions=conditions,panels=PANELS,metrics=METRICS,
        extraction='Saved descriptors only; no fitting, feature selection or neural inference.',
        weighting='Each recording has weight 1/12 in every ECDF; all frames retained.',
        coordinates='Channel means of bin mean/variance/kurtosis and spatial variance; compact offset 0 (mean-map local texture floor, scale .25) and 17 (persistence .999 quantile). L1 and L4 fixed in advance.',
        score_windows='Chronological nonoverlapping means; retain tails with at least W/2 frames; reset at each recording/condition.',
        axes='Symlog preserves zeros and negative values. All severities share axes. Score x limits shared across families within mode/branch; descriptor panels show the same fixed metric without per-condition rescaling.',
        limitations=['Input and membrane/spike dimensions differ.','L1/L4 are representative fixed layers, not best-performing layers.','Persistence uses recording history even for W=1.','Binwise moments do not demonstrate recurrent temporal dynamics.','Plots do not validate physical realism.','Score branches are separately fitted per representation, not a common diagnostic scorer.'],
        inputs=inputs,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print('Saved 10 figures in PNG/PDF and descriptor summaries:',OUT,flush=True)


if __name__=='__main__':main()
