"""Synthetic and NHANES-covariate benchmarks with an independent selector."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import KFold
from .estimators import Config,cross_fitted_scores,SmoothModel,causal_features,full_data_scores,effective_sample_size
from .policies import candidate_policies,learn_policy,paired_selection,policy_scores
from .synthetic import SCENARIOS,make_synthetic,recording_probabilities


ROOT=Path(__file__).resolve().parents[1]


def make_semisynthetic(pool,n,scenario,seed):
    rng=np.random.default_rng(seed)
    w=pool.weight.to_numpy(float);w=w/w.sum()
    rows=rng.choice(len(pool),n,replace=True,p=w)
    sampled=pool.iloc[rows]
    x=sampled[['X1','X2']].to_numpy(float)
    l1=np.clip(sampled.L1.to_numpy(float),-3,3)
    l2=np.clip(sampled.L2.to_numpy(float),-3,3)
    e=expit((-.2+.3*x[:,0]+.2*x[:,1]+.5*l1+.5*l2)*(3.5 if scenario.weak_overlap else 1.))
    a=rng.binomial(1,e)
    m0=.4+.3*x[:,0]+.15*x[:,1]+scenario.information*l1+.5*l2
    m1=m0+.5*x[:,0]-.05
    y=np.where(a,m1,m0)+rng.normal(0,.7,n)
    p1,p2=recording_probabilities(x,a,y,l1,scenario)
    r1=rng.binomial(1,p1);r2=r1*rng.binomial(1,p2)
    observed=pd.DataFrame({'X1':x[:,0],'X2':x[:,1],'A':a,'Y':y,
        'L1':np.where(r1,l1,np.nan),'L2':np.where(r2,l2,np.nan),'R1':r1,'R2':r2})
    truth={'X':x,'L1':l1,'L2':l2,'mu0':m0,'mu1':m1,'e':e,'p1':p1,'p2':p2}
    return observed,truth


def population_values(policies,scenario,pool=None):
    if pool is None:
        # Integrate the smooth baseline by quadrature; integrate each cutoff's
        # linear treatment gain analytically (no noisy test-simulation ranking).
        grid,ww=np.polynomial.legendre.leggauss(100)
        baseline=0.
        for x2 in [0,1]:
            pl1=expit(-.2+.5*grid+.25*x2)
            el2=(1-pl1)*expit(-.4+.3*grid)+pl1*expit(-.4+.3*grid+.7)
            m0=.4+.3*grid+.15*x2+scenario.information*pl1+.6*el2
            baseline+=float(np.sum(ww*m0)/4)
        out=[]
        for policy in policies:
            c=np.clip(policy.cutoff,-1,1)
            gain=.1625*(1-c*c)-.025*(1-c)
            out.append(baseline+gain)
        return np.asarray(out)
    x=pool[['X1','X2']].to_numpy(float)
    l1=np.clip(pool.L1.to_numpy(float),-3,3);l2=np.clip(pool.L2.to_numpy(float),-3,3)
    m0=.4+.3*x[:,0]+.15*x[:,1]+scenario.information*l1+.5*l2
    tau=.5*x[:,0]-.05
    w=pool.weight.to_numpy(float)
    return np.array([np.average(m0+p.actions(x[:,0])*tau,weights=w) for p in policies])


def full_data_reference(data,truth,positions,config):
    """Unavailable-in-practice reference, isolated from incomplete learners."""
    d=data.iloc[positions].copy().reset_index(drop=True)
    d['L1']=np.asarray(truth['L1'])[positions]
    d['L2']=np.asarray(truth['L2'])[positions]
    scores=np.empty((len(d),2))
    for tr,va in KFold(config.folds,shuffle=True,random_state=config.seed).split(d):
        train=d.iloc[tr];valid=d.iloc[va]
        e=SmoothModel(True).fit(causal_features(train,['X1','X2']),train.A)
        mu=SmoothModel(False).fit(causal_features(train,['X1','X2'],train.A),train.Y)
        scores[va],_,_=full_data_scores(valid,['X1','X2'],e,mu,config.treatment_clip)
    return scores


def one_replicate(scenario,rep,n=2000,pool=None,seed=20261114,iterations=65):
    start=time.perf_counter()
    sid=SCENARIOS.index(scenario)
    runseed=seed+sid*100000+rep*17+(0 if pool is None else 7000000)
    generator=make_synthetic if pool is None else lambda n,s,se:make_semisynthetic(pool,n,s,se)
    observed,truth=generator(n,scenario,runseed)
    rng=np.random.default_rng(runseed+1)
    order=rng.permutation(n);tr=order[:n//2];sel=order[n//2:]
    train=observed.iloc[tr].reset_index(drop=True)
    selection=observed.iloc[sel].reset_index(drop=True)
    config=Config(seed=runseed+2,projection_iterations=iterations)
    train_seq,train_cc,diag=cross_fitted_scores(train,['X1','X2'],config)
    policies=candidate_policies(train.X1.to_numpy())
    partial,_=learn_policy(train_seq,policies,train.X1)
    complete,_=learn_policy(train_cc,policies,train.X1)
    reference_scores=full_data_reference(observed,truth,tr,config)
    reference,_=learn_policy(reference_scores,policies,train.X1)
    eval_seq,_,evaldiag=cross_fitted_scores(selection,['X1','X2'],config)
    decision=paired_selection(eval_seq,partial,complete,selection.X1)
    true_values=population_values(policies,scenario,pool)
    index={p.name:j for j,p in enumerate(policies)}
    true_partial=true_values[index[partial.name]];true_cc=true_values[index[complete.name]]
    true_reference=true_values[index[reference.name]]
    true_selected=true_values[index[decision['selected_policy'].name]]
    true_best=float(true_values.max());delta=float(true_partial-true_cc)
    ccw=diag.complete_weight.to_numpy()
    probdiag=evaldiag.loc[evaldiag.R2==1]
    row={'source':'synthetic' if pool is None else 'nhanes_semisynthetic',
        'scenario':scenario.name,'replicate':rep,'seed':runseed,'n_total':n,
        'n_training':len(train),'n_selection':len(selection),'n_policies':len(policies),
        'information':scenario.information,'recording':scenario.recording,
        'weak_overlap':scenario.weak_overlap,
        'policy_partial':partial.name,'cutoff_partial':partial.cutoff,
        'policy_complete':complete.name,'cutoff_complete':complete.cutoff,
        'policy_selected':decision['selected_policy'].name,'cutoff_selected':decision['selected_policy'].cutoff,
        'partial_true_value':true_partial,'complete_true_value':true_cc,
        'selected_true_value':true_selected,'full_reference_true_value':true_reference,
        'best_in_class_value':true_best,'partial_regret':true_best-true_partial,
        'complete_regret':true_best-true_cc,'selected_regret':true_best-true_selected,
        'full_reference_regret':true_best-true_reference,
        'true_difference':delta,'estimated_difference':decision['difference'],
        'difference_se':decision['se'],'lower95':decision['lower95'],
        'lower_bound_covers':bool(decision['lower95']<=delta+1e-12),
        'two_sided90_covers':bool(decision['lower95']<=delta+1e-12 and delta<=decision['upper95']+1e-12),
        'tie':decision['tie'],'select_partial':decision['select_partial'],
        'selected_worse':bool(true_selected<max(true_partial,true_cc)-1e-10),
        'false_partial_selection':bool(decision['select_partial'] and delta< -1e-10),
        'partial_is_better':bool(delta>1e-10),
        'partial_beats_complete':bool(true_partial>true_cc+1e-10),
        'pattern00':float((observed.R1==0).mean()),
        'pattern10':float(((observed.R1==1)&(observed.R2==0)).mean()),
        'pattern11':float(observed.R2.mean()),
        'complete_weight_ess':effective_sample_size(ccw),
        'max_complete_weight':float(ccw.max()),
        'treatment_clipped_fraction':float((probdiag.e_raw.ne(probdiag.e)).mean()),
        'recording_clipped_fraction':float(((evaldiag.p1_raw!=evaldiag.p1)|(evaldiag.p2_raw!=evaldiag.p2)).mean()),
        'seconds':time.perf_counter()-start}
    return row


def summarize(results):
    rows=[]
    for (source,scenario),g in results.groupby(['source','scenario'],sort=False):
        r={'source':source,'scenario':scenario,'replicates':len(g),'n_total':int(g.n_total.iloc[0])}
        for col in ['partial_regret','complete_regret','selected_regret','full_reference_regret',
                    'partial_true_value','complete_true_value','selected_true_value','true_difference',
                    'pattern00','pattern10','pattern11','complete_weight_ess','max_complete_weight',
                    'treatment_clipped_fraction','recording_clipped_fraction']:
            r[f'mean_{col}']=float(g[col].mean())
            r[f'mcse_{col}']=float(g[col].std(ddof=1)/np.sqrt(len(g))) if len(g)>1 else np.nan
        for col in ['lower_bound_covers','two_sided90_covers','select_partial','tie','selected_worse',
                    'partial_beats_complete','false_partial_selection','partial_is_better']:
            p=float(g[col].mean());r[f'rate_{col}']=p;r[f'mcse_{col}']=float(np.sqrt(p*(1-p)/len(g)))
        err=g.estimated_difference-g.true_difference
        r['difference_bias']=float(err.mean());r['difference_rmse']=float(np.sqrt(np.mean(err**2)))
        r['difference_bias_mcse']=float(err.std(ddof=1)/np.sqrt(len(g))) if len(g)>1 else np.nan
        r['mean_difference_se']=float(g.difference_se.mean())
        informative=g.loc[~g.tie]
        r['non_tie_replicates']=len(informative)
        r['coverage_non_ties']=float(informative.lower_bound_covers.mean()) if len(informative) else np.nan
        p=r['coverage_non_ties']
        r['coverage_non_ties_mcse']=float(np.sqrt(p*(1-p)/len(informative))) if len(informative) else np.nan
        r['selected_worse_non_ties']=float(informative.selected_worse.mean()) if len(informative) else np.nan
        worse=g.loc[g.true_difference< -1e-10]
        r['partial_worse_replicates']=len(worse)
        r['false_adoption_given_partial_worse']=float(worse.select_partial.mean()) if len(worse) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def run_suite(reps=100,n=2000,pool=None,workers=2,seed=20261114,iterations=65):
    from joblib import Parallel,delayed,parallel_config
    source='synthetic' if pool is None else 'nhanes_semisynthetic'
    path=ROOT/f'results/{source}_replicates.csv'
    records=[];failures=[]
    # Checkpoint each scenario. Failed replicates are recorded, never silently replaced.
    for scenario in SCENARIOS:
        print(f'{source}: {scenario.name}, {reps} replicates',flush=True)
        def safe(rep):
            try:
                return {'ok':True,'row':one_replicate(scenario,rep,n,pool,seed,iterations)}
            except Exception as e:
                return {'ok':False,'source':source,'scenario':scenario.name,'replicate':rep,'error':f'{type(e).__name__}: {e}'}
        with parallel_config(backend='loky',inner_max_num_threads=1):
            output=Parallel(n_jobs=workers)(delayed(safe)(r) for r in range(reps))
        for item in output:
            if item['ok']:records.append(item['row'])
            else:failures.append(item)
        frame=pd.DataFrame(records);frame.to_csv(path,index=False)
        summarize(frame).to_csv(ROOT/f'results/{source}_summary.csv',index=False)
        (ROOT/f'results/{source}_failures.json').write_text(json.dumps(failures,indent=2))
        print(f'  completed {len(records)}, failures {len(failures)}',flush=True)
    return pd.DataFrame(records)
