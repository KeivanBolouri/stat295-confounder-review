from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study import ROOT,METHODS

LABEL={'uniform':'Uniform','if_neyman':'IF–Neyman','ods':'Balanced ODS',
       'wang_oe':'Wang OE','wang_cb':'Wang CB','gap_neyman':'Gap–Neyman'}
COLOR=dict(zip(METHODS,['#264b75','#22836e','#7d8791','#d98324','#8c61a6','#bd4b56']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight'})

def save(fig,name):
    fig.savefig(ROOT/'figures'/f'{name}.pdf')
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=180)
    plt.close(fig)

def main():
    d=pd.read_csv(ROOT/'results/synthetic/replicates.csv.gz')
    d=d[(d['lambda']==2)&d.reuse]
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.25),sharey=True)
    for a,native in zip(ax,[True,False]):
        for m in METHODS:
            g=d[(d.native==native)&(d.method==m)].groupby(['n','rep']).regret.mean().groupby('n')
            means=g.mean()*100;se=g.std()/np.sqrt(400)*100
            a.errorbar(means.index,means,yerr=1.96*se,marker='o',ms=3,lw=1.3,c=COLOR[m],label=LABEL[m])
        a.set_xscale('log');a.set_xticks([1500,6000,24000],['1,500','6,000','24,000'])
        a.set_xlabel('Cohort size');a.set_title('One missing confounder' if native else 'Two ordered confounders')
        a.grid(axis='y',alpha=.15);a.set_ylim(0,.75)
    ax[0].set_ylabel('Mean policy regret (percentage points)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.06))
    fig.subplots_adjust(top=.76,bottom=.18,wspace=.12)
    save(fig,'synthetic_size')

    s=json.loads((ROOT/'results/summary.json').read_text())
    fig,a=plt.subplots(figsize=(6.7,2.75))
    for j,(sc,lab,c) in enumerate([('original','Original','#264b75'),('clip10','Weight cap 10','#22836e'),('regression_only','Regression only','#7d8791')]):
        xs=np.array([0,1])+(j-1)*.13
        v=[s['legacy']['method_contrasts'][f'{n}_{sc}_gap_full'] for n in (1500,6000)]
        a.errorbar(xs,[x['mean'] for x in v],yerr=[1.96*x['mcse'] for x in v],fmt='o',c=c,capsize=3,label=lab)
    a.axhline(0,c='black',lw=.8);a.set_xticks([0,1],['N = 1,500','N = 6,000'])
    a.set_ylabel('Uniform regret − gap-full regret\n(continuous-outcome units)')
    a.grid(axis='y',alpha=.15);a.legend(frameon=False,loc='lower right')
    a.text(.02,.96,'Positive values favor targeting',transform=a.transAxes,va='top',fontsize=8)
    fig.tight_layout();save(fig,'legacy_bridge')

    meta=json.loads((ROOT/'data/nhanes_metadata.json').read_text())
    bs=json.loads((ROOT/'results/reference_bootstrap.json').read_text())
    ci=np.array(bs['age_effect_percentile_intervals'])*100
    y=np.array(meta['full_reference_effect_by_age'])*100
    fig,a=plt.subplots(figsize=(6.7,2.8));x=np.arange(5)
    a.errorbar(x,y,yerr=[y-ci[:,0],ci[:,2]-y],fmt='o',c='#264b75',capsize=4)
    a.axhline(0,lw=.8,c='black');a.set_xticks(x,['40–49','50–54','55–59','60–64','65–79'])
    a.set_xlabel('Age group');a.set_ylabel('Adjusted survival contrast\n(percentage points)')
    a.grid(axis='y',alpha=.15)
    a.set_title('Observed-data reference; causal interpretation unverified',fontsize=8,pad=8)
    fig.tight_layout();save(fig,'reference_uncertainty')

    fig,ax=plt.subplots(1,2,figsize=(7.2,3.1))
    for a,kind,title in zip(ax,['plasmode','observed'],['Known-truth calibrated plasmode','Observed-data reference loss']):
        t=pd.read_csv(ROOT/f'results/{kind}/smoothing_sensitivity.csv')
        for m in METHODS:
            q=t[t.method==m]
            a.plot(range(3),q.regret*100,'o-',c=COLOR[m],lw=1.2,ms=3,label=LABEL[m])
        a.set_xticks(range(3),['0.5','2','8']);a.set_xlabel('Pseudo-count strength')
        a.set_title(title,fontsize=9);a.grid(axis='y',alpha=.15);a.set_ylim(bottom=0)
    ax[0].set_ylabel('Regret / reference loss (percentage points)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.09))
    fig.subplots_adjust(top=.73,bottom=.19,wspace=.28)
    save(fig,'smoothing_sensitivity')

if __name__=='__main__':main()
