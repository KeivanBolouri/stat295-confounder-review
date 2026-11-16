"""Check frozen sources and independently summarize the archived validation data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    frozen=json.loads((ROOT/'provenance/protocol_freeze.json').read_text())['files']
    source_checks={name:sha(ROOT/name)==expected for name,expected in frozen.items()}
    assert all(source_checks.values()), 'A frozen numerical source has changed'
    summary=json.loads((ROOT/'results/summary.json').read_text())
    original=json.loads((ROOT/'provenance/validation_audit.json').read_text())
    expectations={'synthetic':(691200,48,400),'plasmode':(64800,6,300),
                  'observed':(18000,2,250)}
    output={'frozen_source_checks':source_checks,'experiments':{}}
    for kind,(rows,settings,reps) in expectations.items():
        path=ROOT/f'results/{kind}/replicates.csv.gz'
        assert sha(path)==original['experiments'][kind]['data_sha256']
        d=pd.read_csv(path)
        assert len(d)==rows and d.sid.nunique()==settings and d.rep.nunique()==reps
        assert np.isfinite(d.select_dtypes('number')).all().all()
        assert (d.cost<=d.budget).all() and (d.max_abs_tau<=1+1e-12).all()
        assert d.groupby(['sid','rep','reuse']).n_complete.nunique().max()==1
        assert d.groupby(['sid','rep']).cost.nunique().max()==1
        primary=d[(d['lambda']==2)&d.reuse]
        pooled=primary.groupby('method').regret.mean()
        for row in summary[kind]['pooled']:
            assert abs(pooled[row['method']]-row['regret'])<1e-12
        pivot=primary.pivot(index=['sid','rep'],columns='method',values='regret')
        contrasts={}
        for method,v in summary[kind]['contrasts'].items():
            paired=(pivot.uniform-pivot[method]).groupby(level='rep').mean()
            mean=float(paired.mean());se=float(paired.std(ddof=1)/np.sqrt(len(paired)))
            assert abs(mean-v['mean'])<1e-12 and abs(se-v['mcse'])<1e-12
            assert abs(mean-1.96*se-v['lo'])<1e-12
            assert abs(mean+1.96*se-v['hi'])<1e-12
            contrasts[method]={'gain_pp':100*mean,'mcse_pp':100*se}
        output['experiments'][kind]={'rows':rows,'settings':settings,'reps':reps,
            'replicate_hash_matches_original':True,
            'pooled_regret_pp':(100*pooled).to_dict(),'paired_contrasts':contrasts}
        if kind=='synthetic':
            z=(pivot.if_neyman-pivot.gap_neyman).groupby(level='rep').mean()
            se=float(z.std(ddof=1)/np.sqrt(len(z)))
            lo=float(z.mean()-1.96*se);hi=float(z.mean()+1.96*se)
            assert lo<0<hi
            output['gap_versus_if_exploratory']={
                'gain_pp':100*float(z.mean()),'mc_interval_pp':[100*lo,100*hi]}
    legacy=pd.read_csv(ROOT/'results/legacy_stability/replicates.csv.gz')
    assert len(legacy)==76800
    output['legacy_rows']=len(legacy)
    smooth=pd.read_csv(ROOT/'results/plasmode/smoothing_sensitivity.csv')
    p=smooth.pivot(index='lambda',columns='method',values='regret')
    gains=p.uniform-p.if_neyman
    assert gains.loc[.5]>0 and gains.loc[2]>0 and gains.loc[8]<0
    output['plasmode_if_gain_pp_by_smoothing']=(100*gains).to_dict()
    bs=json.loads((ROOT/'results/reference_bootstrap.json').read_text())
    assert bs['replicates']==300 and abs(sum(bs['rule_frequencies'].values())-1)<1e-12
    output['reference_bootstrap_draws']=bs['replicates']
    output['status']='passed; checks validate this archived experiment, not general performance'
    print(json.dumps(output,indent=2))

if __name__=='__main__':
    main()
