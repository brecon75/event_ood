"""Rebuild reviewer density figures from verified saved data, without inference."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import hashlib, json, shutil, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = PROJECT_ROOT
OUT = ROOT/'artifacts/runs/revision/reviewer_distributions'
DEST = ROOT/'paper/figures'
TRAINED = ROOT/'artifacts/runs/revision/trained_representations_full_sequences'
INPUT = ROOT/'artifacts/runs/revision/input_full_sequences'
LABELS = ['Clean', 'S1', 'S2', 'S3', 'S4', 'S5']
COLORS = ['#202020','#0072B2','#56B4E9','#009E73','#E69F00','#D55E00']
FAMILIES = ['temporal_jitter','spatial_dropout','polarity_flip']


def main():
    OUT.mkdir(exist_ok=True,parents=True); DEST.mkdir(exist_ok=True,parents=True)
    protocol = json.loads((TRAINED/'protocol.json').read_text())
    old = json.loads((OUT/'provenance.json').read_text())
    cache = OUT/'descriptor_summaries.npz'
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==old['summary_sha256']
    ids, conditions = protocol['pools']['final'], protocol['conditions']
    assert len(ids)==12 and len(set(ids))==12
    with np.load(cache,allow_pickle=False) as z:
        data={key:z[key] for key in z.files}
    assert len(data)==len(ids)*len(conditions)
    for sid in ids:
        for lane in range(len(conditions)):
            assert data[f'{sid}_{lane}'].shape[1:]==(5,6)
            assert np.isfinite(data[f'{sid}_{lane}']).all()
    # Check the cache against the actual saved membrane/spike features.
    for sid,family,severity in [(ids[0],'clean',0),(ids[0],'spatial_dropout',5),(ids[-1],'temporal_jitter',3)]:
        lane=conditions.index([family,severity])
        with np.load(TRAINED/'features'/f'{sid}_{family}_L{severity}.npz') as z:
            for mode,columns in [('membrane',[1,3]),('spike',[2,4])]:
                phi, spatial=z[mode+'_phi'],z[mode+'_spatial']
                for layer,column in zip((0,3),columns):
                    channels=[64,128,256,256]; c=channels[layer]
                    start=2*sum(channels[:layer]); pstart=3*sum(channels[:layer])+c
                    assert np.array_equal(spatial[:,start:start+c].mean(1),data[f'{sid}_{lane}'][:,column,3])
                    assert np.array_equal(phi[:,pstart:pstart+c].mean(1),data[f'{sid}_{lane}'][:,column,1])
    score_banks={}; score_sources=[]
    for mode in ('input','membrane','spike'):
        base=INPUT if mode=='input' else TRAINED/mode
        for sid in ids:
            path=base/'scores'/f'{sid}.npz'
            with np.load(path) as z: score_banks[mode,sid]=z['fused'].copy()
            assert score_banks[mode,sid].shape[0]==len(conditions)
            assert np.isfinite(score_banks[mode,sid]).all()
            score_sources.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    legend=[Line2D([0],[0],color=c,lw=2,label=l) for c,l in zip(COLORS,LABELS)]
    panels={}; numeric={}; outputs=[]

    def groups(family,column=None,metric=None,mode=None):
        result=[]
        for lane in [0]+[conditions.index([family,s]) for s in range(1,6)]:
            arrays=[]
            for sid in ids:
                if mode is None:
                    values=data[f'{sid}_{lane}'][:,column,metric]
                else:
                    values=score_banks[mode,sid][lane]
                    values=np.array([values[i:i+64].mean(dtype=np.float64) for i in range(0,len(values),64)
                        if len(values[i:i+64])>=32])
                assert len(values)>0 and np.isfinite(values).all()
                arrays.append(values)
            result.append((np.concatenate(arrays),np.concatenate([
                np.full(len(v),1/(len(ids)*len(v))) for v in arrays]),[len(v) for v in arrays]))
        return result

    def draw(ax,values,key,extent=None):
        low=min(float(v.min()) for v,w,n in values) if extent is None else extent[0]
        high=max(float(v.max()) for v,w,n in values) if extent is None else extent[1]
        if low==high: high=low+max(abs(low)*.01,1e-8)
        edges=np.linspace(low,high,46)
        masses=[]
        for index in [1,2,3,4,5,0]:
            v,w,n=values[index]
            density=np.histogram(v,bins=edges,weights=w)[0]/np.diff(edges)
            mass=float(np.sum(density*np.diff(edges)))
            assert abs(mass-1)<1e-10
            masses.append(mass)
            numeric[key+'_'+LABELS[index]+'_density']=density
            ax.stairs(density,edges,color=COLORS[index],lw=1.7 if index==0 else 1.25,
                zorder=10 if index==0 else index,alpha=1 if index in (0,5) else .85)
        numeric[key+'_edges']=edges
        panels[key]=dict(range=[low,high],bins=45,retained_mass=masses,
            observations_per_condition=[sum(n) for v,w,n in values],
            observations_per_recording=[n for v,w,n in values])
        ax.set_xlim(low,high);ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.ticklabel_format(axis='both',style='sci',scilimits=(-3,4),useMathText=True)
        ax.grid(axis='y',alpha=.18);ax.tick_params(labelsize=9)

    def save(fig,name,title):
        fig.suptitle(title,fontsize=14)
        fig.legend(handles=legend,loc='outside lower center',ncol=6,frameon=False)
        for ext in ('png','pdf'):
            path=OUT/(name+'.'+ext);fig.savefig(path,dpi=200);outputs.append(path.name)
        plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for row,(layer,columns) in enumerate([('L1',[1,2]),('L4',[3,4])]):
        for col,(rep,column) in enumerate(zip(('Membranes','Spikes'),columns)):
            draw(axes[row,col],groups('spatial_dropout',column=column,metric=3),f'dropout_{rep}_{layer}')
            axes[row,col].set_title(rep+' — '+layer)
            axes[row,col].set_xlabel('Spatial variance (channel mean)')
            axes[row,col].set_ylabel('Probability density')
    save(fig,'distribution_descriptors','Spatial-dropout descriptor distributions')

    fig,axes=plt.subplots(3,3,figsize=(12,8),layout='constrained')
    for row,mode in enumerate(('input','membrane','spike')):
        banks=[groups(family,mode=mode) for family in FAMILIES]
        extent=(min(float(v.min()) for g in banks for v,w,n in g),
                max(float(v.max()) for g in banks for v,w,n in g))
        for col,(family,values) in enumerate(zip(FAMILIES,banks)):
            draw(axes[row,col],values,f'score_{mode}_{family}',extent)
            if row==0:axes[row,col].set_title(family.replace('_',' ').title())
            if col==0:axes[row,col].set_ylabel(mode.title()+' monitor\nProbability density')
            if row==2:axes[row,col].set_xlabel('Final anomaly score (W=64)')
        ymax=max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:ax.set_ylim(0,ymax)
    save(fig,'distribution_scores','Final score distributions')

    fig,axes=plt.subplots(2,4,figsize=(14,6),layout='constrained')
    for row,(layer,columns) in enumerate([('L1',[1,2]),('L4',[3,4])]):
        for block,(family,metric,label) in enumerate([
                ('temporal_jitter',3,'Jitter: spatial variance'),('spatial_dropout',1,'Dropout: across-bin variance')]):
            for j,(rep,column) in enumerate(zip(('Membranes','Spikes'),columns)):
                ax=axes[row,2*block+j]
                draw(ax,groups(family,column=column,metric=metric),f'appendix_{family}_{metric}_{rep}_{layer}')
                ax.set_title(label+'\n'+rep+' — '+layer,fontsize=10)
                ax.set_xlabel('Channel-mean descriptor value')
                if block==0 and j==0:ax.set_ylabel('Probability density')
    save(fig,'appendix_descriptor_distributions','Additional descriptor distributions')
    np.savez_compressed(OUT/'distribution_histograms.npz',**numeric)
    provenance=dict(status='complete',recordings=ids,condition_order=LABELS,
        descriptor_main='Spatial dropout; channel-mean spatial variance of the bin-mean map; membranes/spikes at L1/L4.',
        descriptor_appendix='Temporal jitter spatial variance; spatial dropout across-bin variance, channel-mean; membranes/spikes L1/L4.',
        scores='Final fused MDD, all monitored layers, separately clean-fitted input/membrane/spike monitors; W64.',
        sampling='All saved test frames for descriptors; nonoverlapping W64 means, tails retained with at least 32 frames.',
        weighting='Equal recording weight (1/12), separately normalized per condition.',
        density='45 uniform bins; same edges for all severities per panel; no smoothing, clipping or omitted tails.',
        axes='Descriptor raw axes vary by layer/representation. Scores share x/y limits within each representation row; independently fitted monitors have different score scales.',
        panels=panels,cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),score_sources=score_sources,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        verification=dict(descriptor_cache_hash_matches=True,source_descriptor_spot_checks=12,
            panels=len(panels),each_histogram_mass_one=True,neural_inference=False,refitting=False))
    (OUT/'density_provenance.json').write_text(json.dumps(provenance,indent=2))
    text='''# Distribution figures rebuilt from saved data

Main paper, Section 4.5:
- distribution_descriptors.pdf: spatial dropout, membranes/spikes at L1/L4; channel-mean spatial variance of the across-bin mean map.
- distribution_scores.pdf: final W=64 input, membrane and spike scores; jitter, dropout and polarity flip.

Appendix C:
- appendix_descriptor_distributions.pdf: jitter spatial variance and dropout across-bin variance, membranes/spikes at L1/L4.

All panels show clean and S1-S5. Curves are probability densities, not detection accuracy. A peak indicates common values; overlap means those scalar values are similar. Higher final scores indicate greater anomaly. Single descriptor summaries need not reproduce separation in the complete multivariate detector.

All 12 test recordings contribute equally. Each condition has unit probability mass. Every sample is included: no tail clipping, smoothing or per-severity rescaling. Bins are shared across severities in each panel. Final-score axes are shared within each monitor row; descriptor scales differ by representation and layer. W=64 averages final scores, while descriptor persistence retains recording history. These are the original reset-per-frame matched results, not the later PLIF carry pilot.

PNG previews, numerical histogram bins/densities, and provenance accompany the PDFs. No neural inference or refitting was performed. Reproduce with:
`HybridDetection/.venv/Scripts/python.exe -B run.py module experiments.scripts.make_reviewer_distribution_figures`
'''
    (OUT/'DENSITY_FIGURES.md').write_text(text,encoding='utf-8')
    outputs+=['distribution_histograms.npz','density_provenance.json','DENSITY_FIGURES.md']
    for name in outputs:shutil.copy2(OUT/name,DEST/name)
    with zipfile.ZipFile(DEST/'reviewer_distribution_figures.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in outputs:z.write(DEST/name,name)
    print(json.dumps(dict(status='complete',main_figures=2,appendix_figures=1,panels=len(panels),
        files=outputs,destination=str(DEST)),indent=2))


if __name__=='__main__':main()
