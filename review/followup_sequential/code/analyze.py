"""Reporting-only analysis of the frozen, paired numerical experiment."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import norm
from experiment import METHODS

ROOT=Path(__file__).resolve().parents[1]
CANDIDATE='sequential_contrast'
COMPETITORS=[m for m in METHODS if m not in [CANDIDATE,'oracle_gap_diagnostic']]

def contrast(x):
    x=np.asarray(x,float);mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x)))
    p=float(2*norm.sf(abs(mean/se))) if se else (1. if mean==0 else 0.)
    simultaneous=float(norm.ppf(1-.05/(2*len(COMPETITORS))))
    return dict(gain_pp=100*mean,mcse_pp=100*se,lo_pp=100*(mean-1.96*se),
                hi_pp=100*(mean+1.96*se),sim_lo_pp=100*(mean-simultaneous*se),
                sim_hi_pp=100*(mean+simultaneous*se),p_mc=p,replicates=len(x))

def main():
    frozen=json.loads((ROOT/'provenance/freeze.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
               for p,h in frozen['files'].items())
    result={'frozen_sources_unchanged':True,'kinds':{},'primary_family_size':len(COMPETITORS)}
    all_cells=[]
    for kind in ['primary','stress','plasmode','observed']:
        path=ROOT/'results'/kind
        d=pd.read_csv(path/'replicates.csv.gz')
        manifest=json.loads((path/'manifest.json').read_text())
        assert len(d)==manifest['datasets']*len(METHODS)*3
        assert d.groupby(['sid','rep']).cost.nunique().max()==1
        assert d.groupby(['sid','rep']).n_complete.nunique().max()==1
        assert (d.cost<=d.budget).all()
        assert np.isfinite(d.select_dtypes('number')).all().all() and (d.regret>=-1e-12).all()
        p=d[d.strength==2]
        pooled=p.groupby('method').agg(regret=('regret','mean'),wrong=('wrong','mean'),
            tau_mse=('tau_mse','mean'),seconds=('acquisition_seconds','mean'),
            waves=('waves','mean')).reset_index()
        pooled['regret_pp']=100*pooled.regret
        pooled.to_csv(path/'pooled.csv',index=False)
        pivot=p.pivot(index=['sid','rep'],columns='method',values='regret')
        contrasts={}
        for method in COMPETITORS+['oracle_gap_diagnostic']:
            diff=pivot[method]-pivot[CANDIDATE]
            stats=contrast(diff.groupby(level='rep').mean())
            bycell=diff.groupby(level='sid').mean()
            stats.update(positive_cells=int((bycell>1e-12).sum()),
                         tied_cells=int((abs(bycell)<=1e-12).sum()),cells=len(bycell))
            contrasts[method]=stats
        if kind=='primary':
            ordered=sorted(COMPETITORS,key=lambda m:contrasts[m]['p_mc']);previous=0.
            for i,m in enumerate(ordered):
                adjusted=min(1.,max(previous,contrasts[m]['p_mc']*(len(COMPETITORS)-i)))
                contrasts[m]['p_mc_holm']=adjusted;previous=adjusted
            result['candidate_beats_all_primary_competitors']=all(
                contrasts[m]['gain_pp']>0 and contrasts[m]['p_mc_holm']<.05 for m in COMPETITORS)
            result['primary_significant_favorable_comparators']=[
                m for m in COMPETITORS if contrasts[m]['gain_pp']>0 and contrasts[m]['p_mc_holm']<.05]
            result['primary_significant_unfavorable_comparators']=[
                m for m in COMPETITORS if contrasts[m]['gain_pp']<0 and contrasts[m]['p_mc_holm']<.05]
        tab=pd.DataFrame([dict(comparator=m,**v) for m,v in contrasts.items()])
        tab.to_csv(path/'contrasts.csv',index=False)
        cells=d.groupby(['kind','sid','n','budget','native','conf','winner','strength','method']).agg(
            regret=('regret','mean'),wrong=('wrong','mean'),tau_mse=('tau_mse','mean')).reset_index()
        cells.to_csv(path/'cell_summary.csv',index=False);all_cells.append(cells)
        sensitivity=d.groupby(['strength','method']).regret.mean().reset_index()
        sensitivity.to_csv(path/'smoothing_sensitivity.csv',index=False)
        trace=pd.read_csv(path/'trace.csv.gz')
        candidate_trace=trace[trace.method==CANDIDATE]
        result['kinds'][kind]=dict(manifest=manifest,pooled=pooled.to_dict('records'),
            contrasts=contrasts,budget_checks_passed=True,completion_checks_passed=True,
            fallback_fraction=float(candidate_trace.fallback.fillna(False).astype(bool).mean()),
            mean_plausible_rules=float(candidate_trace.plausible_rules.mean()),
            sensitivity=sensitivity.to_dict('records'))
    pd.concat(all_cells,ignore_index=True).to_csv(ROOT/'results/all_cells.csv',index=False)
    (ROOT/'results/summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='kinds'},indent=2))
    for kind,v in result['kinds'].items():
        print(kind,[(r['method'],round(r['regret_pp'],5)) for r in v['pooled']])

if __name__=='__main__':
    main()
