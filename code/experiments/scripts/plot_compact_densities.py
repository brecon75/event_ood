"""Two compact density-histogram figures from saved matched experiment data."""
import importlib.util
import json
from pathlib import Path
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('distribution_helpers',BASE/'plot_reviewer_distributions.py')
helpers=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
OUT=helpers.OUT
FAMILIES=['temporal_jitter','spatial_dropout','polarity_flip']
COLORS=['#171717','#aecde8','#7cadd5','#4d8ec2','#246aa5','#084573']


def weighted(values):
    return np.concatenate(values),np.concatenate([np.full(len(v),1/(len(values)*len(v))) for v in values])


def draw(ax,groups):
    # The same edges/range serve clean and all severities. Tails are neither
    # reassigned to edge bins nor renormalized away; their mass is documented.
    lo,hi=np.quantile(np.concatenate([x for x,w in groups]),[.001,.999])
    if hi<=lo:hi=lo+max(abs(lo)*.01,1e-6)
    edges=np.linspace(lo,hi,61)
    hidden=[]
    # Draw clean last to keep its reference outline visible.
    for index in [1,2,3,4,5,0]:
        x,w=groups[index]
        counts=np.histogram(x,bins=edges,weights=w)[0]
        density=counts/np.diff(edges)
        assert np.isfinite(density).all()
        mass=float(w[(x<lo)|(x>hi)].sum());hidden.append(mass)
        ax.stairs(density,edges,color=COLORS[index],lw=1.9 if index==0 else 1.2,
                  fill=False,zorder=10 if index==0 else index)
    ax.set_xlim(lo,hi);ax.set_ylim(bottom=0);ax.grid(alpha=.15)
    ax.tick_params(labelsize=9)
    return dict(display_range=[float(lo),float(hi)],bins=60,
                maximum_hidden_condition_probability=max(hidden))


def main():
    protocol=json.loads((helpers.TRAINED/'protocol.json').read_text())
    ids=protocol['pools']['final'];conditions=protocol['conditions']
    legend=[Line2D([0],[0],color=c,lw=2,label=l) for c,l in zip(COLORS,['Clean','S1','S2','S3','S4','S5'])]
    panels={}
    with np.load(OUT/'descriptor_summaries.npz',allow_pickle=False) as z:
        descriptors={key:z[key] for key in z.files}
    for kind in ('descriptors','scores'):
        configurations = ([('input',0,'Input statistics'),('membrane',1,'Membranes L1'),
                           ('spike',2,'Spikes L1'),('membrane',3,'Membranes L4'),('spike',4,'Spikes L4')]
                          if kind=='descriptors' else
                          [('input',0,'Input monitor'),('membrane',3,'Membrane monitor'),('spike',4,'Spike monitor')])
        fig,axes=plt.subplots(len(configurations),3,figsize=(11,11 if kind=='descriptors' else 8),layout='constrained')
        for row,(mode,col,label) in enumerate(configurations):
            banks={}
            if kind=='scores':
                base=helpers.INPUT if mode=='input' else helpers.TRAINED/mode
                for sid in ids:
                    with np.load(base/'scores'/f'{sid}.npz',allow_pickle=False) as z:banks[sid]=z['fused']
            for j,family in enumerate(FAMILIES):
                groups=[]
                for lane in [0]+[conditions.index([family,s]) for s in range(1,6)]:
                    values=[descriptors[f'{sid}_{lane}'][:,col,3] if kind=='descriptors'
                            else helpers.window(banks[sid][lane],64) for sid in ids]
                    groups.append(weighted(values))
                ax=axes[row,j];panels[f'{kind}_{mode}_{col}_{family}']=draw(ax,groups)
                if row==0:ax.set_title(family.replace('_',' ').title(),fontsize=12)
                if j==0:ax.set_ylabel(label+'\nDensity',fontsize=11)
                if row==len(configurations)-1:ax.set_xlabel('Spatial variance' if kind=='descriptors' else 'Final anomaly score (W=64)')
        fig.suptitle('Descriptor distributions' if kind=='descriptors' else 'Final score distributions',fontsize=15)
        fig.legend(handles=legend,loc='outside lower center',ncol=6)
        helpers.save(fig,'distribution_'+kind)
    report=dict(recordings=ids,families=FAMILIES,descriptor='Channel-mean spatial variance; input and representative PLIF layers L1 and L4, with matched spike counterparts',
                scores='Independently clean-fitted MDD fused scores across all monitored layers, W=64; recording-wide persistence retained',
                method='Density histograms, 60 common bins per panel across clean/S1-S5; equal recording weight; no KDE or smoothing',
                tails='Display pooled .1th to 99.9th percentiles; tails excluded from view without renormalizing densities; per-panel maximum hidden probability below',
                panels=panels)
    (OUT/'density_provenance.json').write_text(json.dumps(report,indent=2))
    (OUT/'DENSITY_FIGURES.md').write_text('''# Two distribution figures

Use `distribution_descriptors.pdf` and `distribution_scores.pdf` (PNG previews
also supplied). Descriptor rows compare input, membranes L1/L4 and spikes L1/L4;
score rows compare the input, membrane and spike monitors across all monitored layers;
columns show temporal jitter, spatial dropout and polarity flip. Black is clean,
and blue shades progress from S1 to S5. Horizontal position is the descriptor
value or final anomaly score. Height is probability density: peaks show common
values, not a detection percentage. Overlap indicates similar distributions;
a rightward corrupted-score shift indicates larger anomaly scores.

These are ordinary density histograms with identical bin edges for all six
conditions in each panel, using all 12 test recordings with equal recording
weight. No smoothing is used. To show the central distributions clearly, each
panel displays the pooled 0.1st-99.9th percentile range. Hidden tail mass is
recorded in density_provenance.json; densities retain their original total-mass
normalization. Axes can differ between panels and score scales differ between
independently fitted monitors. Descriptor plots use a fixed channel-mean spatial
variance summary at L1 and L4 (input uses its histogram counterpart), rather than a
coordinate selected for separation. W=64 averages scores; descriptor persistence
still uses recording history. The full multivariate detector may separate samples
even when a single descriptor summary overlaps.

This pair shows one spatial descriptor component, not the full descriptor vector.
The saved layerwise plots descriptor_1 through descriptor_6 additionally show bin
mean, bin variance, kurtosis, spatial variance, texture floor and persistence at
L1 and L4. Final fused scores combine the monitored layers and are not L4-only.

These three corruption examples illustrate strengths and a failure case; they
are not an exhaustive performance evaluation. See the complete tables for all
corruptions and severities. Reproduce with
`HybridDetection/.venv/Scripts/python.exe experiments/scripts/plot_compact_densities.py`.
''')
    with zipfile.ZipFile(OUT/'two_distribution_figures.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['distribution_descriptors.png','distribution_descriptors.pdf','distribution_scores.png','distribution_scores.pdf','DENSITY_FIGURES.md','density_provenance.json']:
            z.write(OUT/name,name)
    print('Created two density figures and two_distribution_figures.zip')


if __name__=='__main__':main()
