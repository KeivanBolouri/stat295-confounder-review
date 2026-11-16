"""Paired Monte Carlo summaries; positive reduction favors the comparator."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from study import ROOT,METHODS,NAMES,reconstruct,Data,load_real

def mc(x):
    x=np.asarray(x,float);se=x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=float(x.mean()),mcse=float(se),lo=float(x.mean()-1.96*se),hi=float(x.mean()+1.96*se),n=len(x))

def contrast(df,method,metric='regret',group=None):
    cols=['sid','rep']+(group or [])
    piv=df.pivot(index=cols,columns='method',values=metric)
    diff=piv['uniform']-piv[method]
    if not group: return mc(diff.groupby(level='rep').mean())
    out=[]
    for key,x in diff.groupby(level=group):
        vals=key if isinstance(key,tuple) else (key,)
        out.append(dict(zip(group,vals),**mc(x.groupby(level='rep').mean())))
    return out

def main():
    summary={}
    for kind in ['synthetic','plasmode','observed']:
        path=ROOT/'results'/kind
        df=pd.read_csv(path/'replicates.csv.gz')
        assert len(df)>0 and np.isfinite(df.select_dtypes('number')).all().all()
        assert (df.cost<=df.budget).all() and (df.max_abs_tau<=1+1e-12).all()
        assert df.groupby(['sid','rep','reuse'])['n_complete'].nunique().max()==1
        assert df.groupby(['sid','rep'])['cost'].nunique().max()==1
        cell=df.groupby(['sid','n','budget','native','reuse','lambda','method']).agg(
            regret=('regret','mean'),wrong=('wrong','mean'),tau_mse=('tau_mse','mean'),
            ate_bias=('tau_bias','mean'),n_complete=('n_complete','mean'),
            l2_empty=('empty_l2_cells','mean'),prop_tail=('prop_tail_fraction','mean'),
            pilot_correct=('pilot_correct','mean'),cost=('cost','mean')).reset_index()
        cell.to_csv(path/'cell_summary.csv',index=False)
        primary=df[(df['lambda']==2)&df.reuse]
        pooled=primary.groupby('method')[['regret','wrong','tau_mse','tau_bias','empty_l2_cells','prop_tail_fraction','n_complete']].mean()
        pooled['regret_mcse']=[mc(primary[primary.method==m].groupby('rep').regret.mean())['mcse'] for m in pooled.index]
        pooled.to_csv(path/'pooled_summary.csv')
        contrasts={m:contrast(primary,m) for m in METHODS if m!='uniform'}
        # Prespecified Holm family of 3 pooled contrasts; normal Monte Carlo tests.
        family=['wang_oe','wang_cb','if_neyman']
        ps={m:float(2*norm.sf(abs(contrasts[m]['mean']/contrasts[m]['mcse']))) if contrasts[m]['mcse'] else 1. for m in family}
        ordered=sorted(ps,key=ps.get);prev=0.
        for j,m in enumerate(ordered):
            adj=min(1.,max(prev,ps[m]*(3-j)));prev=adj
            contrasts[m]['p_mc']=ps[m];contrasts[m]['p_mc_holm']=adj
        bridge={m:contrast(primary,m,group=['n','budget','native']) for m in METHODS if m!='uniform'}
        # Pilot reuse contrast, same data and review allocations.
        p=df[df['lambda']==2].pivot(index=['sid','rep','method'],columns='reuse',values='regret')
        reuse={m:mc((p[False]-p[True]).xs(m,level='method').groupby('rep').mean()) for m in METHODS}
        robustness=df[df.reuse].groupby(['lambda','method'])[['regret','tau_mse','tau_bias']].mean().reset_index()
        robustness.to_csv(path/'smoothing_sensitivity.csv',index=False)
        # Descriptive number of cells whose paired mean favors targeting.
        wins={}
        for m in METHODS:
            if m=='uniform':continue
            q=primary.pivot(index=['sid','rep'],columns='method',values='regret')
            c=(q['uniform']-q[m]).groupby('sid').mean()
            wins[m]={'positive_cells':int((c>1e-12).sum()),'zero_cells':int((abs(c)<=1e-12).sum()),'total_cells':len(c)}
        summary[kind]={'rows':len(df),'settings':int(df.sid.nunique()),'reps':int(df.rep.nunique()),
                       'pooled':pooled.reset_index().to_dict('records'),'contrasts':contrasts,
                       'bridge':bridge,'reuse_reductions':reuse,'wins':wins,
                       'pilot_accuracy':primary[primary.method=='uniform'].groupby(['n','budget','native']).pilot_correct.mean().reset_index().to_dict('records'),
                       'cost_range':[int(df.cost.min()),int(df.cost.max())],
                       'max_abs_tau':float(df.max_abs_tau.max())}
    lp=ROOT/'results/legacy_stability/replicates.csv.gz'
    if lp.exists():
        d=pd.read_csv(lp)
        tab=d.groupby(['n','method','scoring'])[['regret','wrong','tau_mse','tau_bias','max_abs_tau']].mean().reset_index()
        tab.to_csv(lp.parent/'summary.csv',index=False)
        summary['legacy']={'rows':len(d),'table':tab.to_dict('records'),
            'max_abs_tau':d.groupby(['n','scoring']).max_abs_tau.max().reset_index().to_dict('records'),
            'weight_clip_effect':{},'method_contrasts':{}}
        for n in d.n.unique():
            dn=d[d.n==n]
            for m in dn.method.unique():
                dm=dn[dn.method==m]
                p=dm.pivot(index=['sid','rep','budget'],columns='scoring',values='regret')
                summary['legacy']['weight_clip_effect'][f'{n}_{m}']=mc((p.original-p.clip10).groupby(level='rep').mean())
            for sc in dn.scoring.unique():
                p=dn[dn.scoring==sc].pivot(index=['sid','rep','budget'],columns='method',values='regret')
                for m in ['ate_full','disagreement','gap_full']:
                    summary['legacy']['method_contrasts'][f'{n}_{sc}_{m}']=mc((p.uniform-p[m]).groupby(level='rep').mean())
    encode=lambda o:o.item() if isinstance(o,np.generic) else o.tolist()
    (ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2,default=encode))
    print(json.dumps({k:{j:v for j,v in x.items() if j in ['rows','settings','reps','pooled','contrasts','max_abs_tau']} for k,x in summary.items()},indent=2,default=encode))

if __name__=='__main__':main()
