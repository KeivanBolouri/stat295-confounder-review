"""Exploratory NHANES application with genuinely observed A and Y.

This is NOT a validated causal effect of starting statins. See the feasibility
audit for prevalent-use bias, unknown pretreatment timing, MAR, and overlap.
True policy values and regret are deliberately NOT fabricated for real data.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.model_selection import GroupShuffleSplit
from .estimators import Config,cross_fitted_scores,effective_sample_size
from .policies import Policy,candidate_policies,learn_policy,policy_scores,paired_selection


ROOT=Path(__file__).resolve().parents[1]


def cluster_mean_se(score,w,groups):
    score=np.asarray(score,float);w=np.asarray(w,float)
    val=float(np.average(score,weights=w))
    contributions=pd.Series(w*(score-val)/w.sum()).groupby(np.asarray(groups)).sum().to_numpy()
    g=len(contributions)
    if g<10:raise ValueError('Too few held-out PSUs for the exploratory cluster approximation.')
    se=float(np.sqrt(g/(g-1)*np.sum(contributions**2)))
    return val,se


def run_observed():
    data=pd.read_csv(ROOT/'data/processed/nhanes_observed_cohort.csv')
    meta=json.loads((ROOT/'results/nhanes_metadata.json').read_text())
    xcols=meta['xcols']
    # Pass only canonical observed fields and design metadata to the learner;
    # original raw BMI/PIR columns remain in the separate source-audit table.
    data=data[xcols+['A','Y','L1','L2','R1','R2','weight','SEQN','psu','stratum']].copy()
    train_idx,selection_idx=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=295).split(data,groups=data.psu))
    train=data.iloc[train_idx].reset_index(drop=True)
    selection=data.iloc[selection_idx].reset_index(drop=True)
    if set(train.psu)&set(selection.psu):raise AssertionError('A PSU crossed the training/selection boundary.')
    pd.DataFrame({'SEQN':data.SEQN,'sample':np.where(np.isin(np.arange(len(data)),train_idx),'training','selection'),
                  'psu':data.psu}).to_csv(ROOT/'results/nhanes_split_audit.csv',index=False)
    config=Config(binary_outcome=True,seed=295,projection_iterations=85)
    tr_seq,tr_cc,tr_diag=cross_fitted_scores(train,xcols,config,groups=train.psu)
    policies=candidate_policies(train.X1.to_numpy())
    partial,tr_partial_values=learn_policy(tr_seq,policies,train.X1,train.weight)
    complete,tr_cc_values=learn_policy(tr_cc,policies,train.X1,train.weight)
    ev_seq,_,ev_diag=cross_fitted_scores(selection,xcols,config,groups=selection.psu)
    groups=selection.psu.to_numpy();w=selection.weight.to_numpy()
    ncluster=selection.psu.nunique();critical=t.ppf(.95,ncluster-1)
    sefun=lambda s:cluster_mean_se(s,w,groups)
    decision=paired_selection(ev_seq,partial,complete,selection.X1,w,critical=critical,se_function=sefun)
    labels={'partial_record':partial,'weighted_complete_case':complete,'selected':decision['selected_policy'],
            'treat_none':Policy('treat_none',np.inf),'treat_all':Policy('treat_all',-np.inf)}
    rows=[]
    for name,p in labels.items():
        value,se=sefun(policy_scores(ev_seq,p,selection.X1))
        crit=t.ppf(.975,ncluster-1)
        rows.append({'method':name,'policy_name':p.name,'cutoff_age':60+15*p.cutoff,
            'estimated_value':value,'approx_cluster_se':se,'approx_lower95':value-crit*se,'approx_upper95':value+crit*se,
            'holdout_treatment_fraction':np.average(p.actions(selection.X1),weights=w),
            'true_value':np.nan,'true_regret':np.nan,
            'interpretation':'Exploratory score under unverified causal/MAR assumptions; not a clinical recommendation'})
    pd.DataFrame(rows).to_csv(ROOT/'results/nhanes_observed_policy_values.csv',index=False)
    curves=[]
    for p,v1,v2 in zip(policies,tr_partial_values,tr_cc_values):
        ev,se=sefun(policy_scores(ev_seq,p,selection.X1))
        curves.append({'policy_name':p.name,'cutoff_age':60+15*p.cutoff,
            'training_partial_value':v1,'training_complete_value':v2,
            'holdout_value':ev,'holdout_approx_se':se})
    pd.DataFrame(curves).to_csv(ROOT/'results/nhanes_policy_curve.csv',index=False)
    saved=decision.copy();saved.pop('difference_scores');saved['selected_policy']=decision['selected_policy'].name
    saved.update({'training_n':len(train),'selection_n':len(selection),'training_psus':train.psu.nunique(),
        'selection_psus':int(ncluster),'psu_overlap':0,'xcols':xcols,
        'conditional_uncertainty':'Approximate PSU-clustered, weights treated fixed; omits full stratified survey-design variance and uncertainty from learned policies.',
        'policy_curve':'Descriptive holdout curve is not used to optimize the 22 policies.'})
    (ROOT/'results/nhanes_observed_selection.json').write_text(json.dumps(saved,indent=2))
    diagnostics=[]
    for phase,d,di in [('training',train,tr_diag),('selection',selection,ev_diag)]:
        cc=di.R2.eq(1)
        e=di.loc[cc,'e_raw'].to_numpy()
        cw=di.complete_weight.to_numpy()*d.weight.to_numpy()
        diagnostics.append({'phase':phase,'n':len(d),'complete_n':int(cc.sum()),
            'weighted_complete_ess':effective_sample_size(cw),'e_min':float(e.min()),
            'e_p01':float(np.quantile(e,.01)),'e_p50':float(np.median(e)),'e_p99':float(np.quantile(e,.99)),
            'e_max':float(e.max()),'e_clipped_fraction':float((di.loc[cc,'e_raw']!=di.loc[cc,'e']).mean()),
            'response_clipped_fraction':float(((di.p1_raw!=di.p1)|(di.p2_raw!=di.p2)).mean())})
        di.to_csv(ROOT/f'results/nhanes_{phase}_nuisance_diagnostics.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(ROOT/'results/nhanes_overlap_summary.csv',index=False)
    # Keep the learned policies fixed; vary evaluator truncation only. This
    # distinguishes evaluator sensitivity from re-learning a different policy.
    sensitivity=[]
    for clip in [.01,.05]:
        sc=Config(binary_outcome=True,seed=295,projection_iterations=85,treatment_clip=clip)
        hs,_,_=cross_fitted_scores(selection,xcols,sc,groups=selection.psu)
        dc=paired_selection(hs,partial,complete,selection.X1,w,critical=critical,se_function=sefun)
        pv,pse=sefun(policy_scores(hs,partial,selection.X1))
        cv,cse=sefun(policy_scores(hs,complete,selection.X1))
        sensitivity.append({'treatment_clip':clip,'difference':dc['difference'],
            'se':dc['se'],'lower95':dc['lower95'],'select_partial':dc['select_partial'],
            'partial_value':pv,'partial_value_se':pse,'complete_value':cv,'complete_value_se':cse,
            'policies':'fixed at primary training choices'})
    pv,pse=sefun(policy_scores(ev_seq,partial,selection.X1))
    cv,cse=sefun(policy_scores(ev_seq,complete,selection.X1))
    sensitivity.append({'treatment_clip':.025,'difference':decision['difference'],
        'se':decision['se'],'lower95':decision['lower95'],'select_partial':decision['select_partial'],
        'partial_value':pv,'partial_value_se':pse,'complete_value':cv,'complete_value_se':cse,
        'policies':'fixed at primary training choices'})
    pd.DataFrame(sensitivity).sort_values('treatment_clip').to_csv(ROOT/'results/nhanes_truncation_sensitivity.csv',index=False)
    print(pd.DataFrame(rows)[['method','cutoff_age','estimated_value','approx_cluster_se']].to_string(index=False),flush=True)
    print('OBSERVED-DATA APPLICATION COMPLETE: interpretation remains exploratory.',flush=True)
    return rows
