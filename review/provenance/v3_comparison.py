"""Honest two-wave comparison of ordered confounder-review allocations.

The design pilot is independent of the analysis folds. Review counts in the
analysis sample are fixed conditional on the pilot; selection within each
stratum/fold is independent of its values. Two-fold cross-fitting prevents an
analysis record from fitting its own nuisance functions. Estimated nuisances
are not claimed to give exact finite-sample unbiasedness.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

ROOT = Path(__file__).resolve().parents[1]
H = 5
AGE = ['40-49', '50-54', '55-59', '60-64', '65-79']
LATENT = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
ZL = np.column_stack([np.ones(4), LATENT])
RULES = np.array([[0,0,0,0,0], [0,0,0,0,1], [0,0,0,1,1],
                  [0,0,1,1,1], [0,1,1,1,1], [1,1,1,1,1]], float)
RULE_NAMES = ['none', '65+', '60+', '55+', '50+', 'all']
METHODS = ['uniform', 'ate', 'ate_full', 'disagreement',
           'gap_minimax', 'gap_full', 'oracle_gap']
FULL_METHODS = {'uniform', 'ate_full', 'disagreement', 'gap_full'}
BASE = np.array([.35, .10])
COST = np.array([1, 2])
PILOT_N = 100                 # per stratum, independent of analysis folds
FOLD_N = 100                  # each of two analysis folds, per stratum
SEED = 271828183
BUDGETS = (200, 400)
PRIMARY_PAIRS = [('gap_full', 'ate_full'), ('disagreement', 'uniform'),
                 ('gap_full', 'disagreement')]


@dataclass(frozen=True)
class Setting:
    sid: int
    role: str
    source: str
    winner: int
    confounding: str
    outcome: str
    margin: float = .12
    tie: int = 0

    def effects(self):
        cut = H - self.winner
        tau = np.array([(-min(.60, self.margin + .18*(cut-1-h)) if h < cut
                         else min(.60, self.margin + .18*(h-cut))) for h in range(H)])
        if self.tie == 2:
            tau[2] = 0.
        elif self.tie == 3:
            tau[1:3] = 0.
        return tau


def settings():
    out=[]
    for winner in range(6):
        for conf in ['uniform', 'boundary']:
            for outcome in ['normal', 'interaction_t5']:
                out.append(Setting(len(out),'primary','nhanes',winner,conf,outcome))
    for winner in range(6):
        for margin in [.03,.30]:
            out.append(Setting(len(out),'sensitivity','synthetic',winner,'boundary','normal',margin))
    for tie in [2,3]:
        out.append(Setting(len(out),'tie_stress','nhanes',3,'boundary','normal',.12,tie))
    return out


@dataclass
class Data:
    h: np.ndarray
    a: np.ndarray
    y: np.ndarray
    l1: np.ndarray
    l2: np.ndarray
    r1: np.ndarray | None = None
    r2: np.ndarray | None = None


@dataclass
class Model:
    joint: np.ndarray
    prop: np.ndarray
    out: np.ndarray
    sd: float = 1.
    inter: float = 0.
    family: str = 'normal'

    def arrays(self, data):
        h, a, y = data.h, data.a[:,None], data.y[:,None]
        e = np.clip(expit(self.prop[h] @ ZL.T), .03, .97)
        mu0 = self.out[h,0,None] + self.out[h,1,None]*LATENT[:,0] + self.out[h,2,None]*LATENT[:,1]
        mu0 = mu0 + self.inter*LATENT[:,0]*LATENT[:,1]
        mu = mu0 + self.out[h,3,None]*a
        resid = (y-mu) / self.sd
        if self.family == 't5':
            # Var(epsilon)=sd^2; t_5 scale is sd*sqrt(3/5).
            loglike = -3.*np.log1p(resid**2/3.)
        elif self.family == 'normal':
            loglike = -.5*resid**2
        else:
            raise ValueError('Unknown likelihood family')
        lw = np.log(self.joint[h]) + np.log(np.where(a==1,e,1-e)) + loglike
        post = np.exp(lw-logsumexp(lw,axis=1)[:,None])
        g = self.out[h,3,None] + (a/e-(1-a)/(1-e))*(y-mu)
        return post,g


@lru_cache(maxsize=4)
def joint_probabilities(source):
    if source=='nhanes':
        return np.array(json.loads((ROOT/'data/nhanes_joint_5strata.json').read_text())['joint_probabilities'])
    p2=expit(.7*LATENT[:,0])
    return np.tile(.5*np.where(LATENT[:,1]==1,p2,1-p2),(H,1))


def true_model(setting):
    cut=H-setting.winner
    boundary={min(H-1,max(0,cut-1)),min(H-1,max(0,cut))} if setting.confounding=='boundary' else set()
    prop=np.array([[0.,.30,.90] if h in boundary else [0.,.70,.15] for h in range(H)])
    out=np.array([[0.,.20,1.80,setting.effects()[h]] if h in boundary else
                  [0.,2.,.20,setting.effects()[h]] for h in range(H)])
    miss=setting.outcome=='interaction_t5'
    return Model(joint_probabilities(setting.source),prop,out,1.,1. if miss else 0.,'t5' if miss else 'normal')


def generate(setting, n_per, rng):
    m=true_model(setting)
    h=np.repeat(np.arange(H),n_per)
    k=np.concatenate([rng.choice(4,n_per,p=m.joint[j]) for j in range(H)])
    l1,l2=LATENT[k].T
    e=np.clip(expit(m.prop[h,0]+m.prop[h,1]*l1+m.prop[h,2]*l2),.03,.97)
    a=rng.binomial(1,e)
    eps=rng.standard_t(5,len(h))/np.sqrt(5/3) if m.family=='t5' else rng.normal(size=len(h))
    y=m.out[h,0]+m.out[h,1]*l1+m.out[h,2]*l2+m.inter*l1*l2+m.out[h,3]*a+eps
    return Data(h,a,y,l1,l2)


def initial_state(data, ranks):
    masks=np.zeros((2,len(data.h)),bool)
    for h in range(H):
        rows=np.flatnonzero(data.h==h)
        n1,n2=np.rint(len(rows)*BASE).astype(int)
        first=rows[np.argsort(ranks[0,rows])[:n1]]
        masks[0,first]=True
        masks[1,first[np.argsort(ranks[1,first])[:n2]]]=True
    return masks


def counts_of(data,state):
    return np.array([[state[j,data.h==h].sum() for j in range(2)] for h in range(H)],int)


def review(data, state, target, ranks, full_bundles=False):
    """Counts are chosen from pilot data, before inspecting analysis values."""
    target=np.asarray(target,int)
    old=counts_of(data,state)
    if np.any(target<old) or np.any(target[:,1]>target[:,0]):
        raise ValueError('Invalid nested target')
    if full_bundles and not np.all(target[:,0]-old[:,0]==target[:,1]-old[:,1]):
        raise ValueError('A full-bundle increment must recover both variables')
    out=state.copy()
    for h in range(H):
        rows=np.flatnonzero(data.h==h)
        if np.any(target[h]>len(rows)):
            raise ValueError('Target exceeds stratum size')
        need1=target[h,0]-old[h,0]
        available=rows[~out[0,rows]]
        new=available[np.argsort(ranks[0,available])[:need1]]
        out[0,new]=True
        if full_bundles:
            out[1,new]=True
        else:
            need2=target[h,1]-old[h,1]
            eligible=rows[out[0,rows]&~out[1,rows]]
            out[1,eligible[np.argsort(ranks[1,eligible])[:need2]]]=True
    assert not np.any(out[1]&~out[0]) and np.all(out>=state)
    assert np.array_equal(counts_of(data,out),target)
    return out,int(np.sum((target-old)*COST))


def observe(data,state):
    return Data(data.h,data.a,data.y,np.where(state[0],data.l1,np.nan),
                np.where(state[1],data.l2,np.nan),state[0],state[1])


def concatenate(*data):
    fields=['h','a','y','l1','l2','r1','r2']
    return Data(**{key:np.concatenate([getattr(d,key) for d in data]) for key in fields})


def fit_model(obs):
    """Stratum-specific regularized logistic/additive linear working models.

    Only recorded values are used. Cross-fitting is implemented by the caller.
    The fitted likelihood remains Gaussian in misspecification scenarios.
    """
    keep=obs.r2
    h,a,y,l1,l2=obs.h[keep],obs.a[keep],obs.y[keep],obs.l1[keep],obs.l2[keep]
    if np.isnan(l1).any() or np.isnan(l2).any():
        raise ValueError('Complete rows contain missing data')
    k=((l1==1)*2+(l2==1)).astype(int)
    n=np.bincount(4*h+k,minlength=H*4).reshape(H,4)
    ya=np.bincount(4*h+k,weights=a,minlength=H*4).reshape(H,4)
    beta=np.zeros((H,3))
    penalty=np.array([.05,.25,.25])
    for _ in range(30):
        p=expit(beta@ZL.T)
        grad=(ya-n*p)@ZL-beta*penalty
        hes=np.einsum('hk,ki,kj->hij',n*p*(1-p),ZL,ZL)+np.diag(penalty)[None,:,:]
        step=np.linalg.solve(hes,grad[:,:,None])[:,:,0]
        step=np.clip(step,-2.,2.)
        beta+=step
        if np.max(np.abs(step))<1e-7:
            break
    x=np.column_stack([np.ones(len(h)),l1,l2,a])
    xx=np.empty((H,4,4)); xy=np.empty((H,4))
    for i in range(4):
        xy[:,i]=np.bincount(h,weights=x[:,i]*y,minlength=H)
        for j in range(4):
            xx[:,i,j]=np.bincount(h,weights=x[:,i]*x[:,j],minlength=H)
    out=np.linalg.solve(xx+np.eye(4)[None,:,:]*.05,xy[:,:,None])[:,:,0]
    residual=y-np.sum(x*out[h],axis=1)
    sd=float(np.sqrt(max(float(residual@residual)/max(1,len(h)-4*H),.10)))
    n1=np.bincount(obs.h[obs.r1],minlength=H)
    n1plus=np.bincount(obs.h[obs.r1],weights=(obs.l1[obs.r1]==1),minlength=H)
    p1=(n1plus+.5)/(n1+1.)
    joint=np.zeros((H,4))
    for j,(u,v) in enumerate(LATENT):
        den=n[:,2:4].sum(axis=1) if u==1 else n[:,:2].sum(axis=1)
        joint[:,j]=(p1 if u==1 else 1-p1)*(n[:,j]+.5)/(den+1.)
    return Model(joint,beta,out,sd)


def components(obs,model):
    if obs.r1 is None or obs.r2 is None:
        raise ValueError('An observed record must specify recording indicators')
    if (not np.isnan(obs.l1[~obs.r1]).all()) or (not np.isnan(obs.l2[~obs.r2]).all()):
        raise ValueError('Unrecovered confounders must be hidden')
    post,gall=model.arrays(obs)
    q0=np.sum(post*gall,axis=1)
    q1=np.full(len(obs.h),np.nan)
    mask=LATENT[None,:,0]==obs.l1[obs.r1,None]
    restricted=np.maximum(post[obs.r1],1e-280)*mask
    q1[obs.r1]=np.sum(restricted*gall[obs.r1],axis=1)/restricted.sum(axis=1)
    g=np.full(len(obs.h),np.nan)
    k=((obs.l1[obs.r2]==1)*2+(obs.l2[obs.r2]==1)).astype(int)
    g[obs.r2]=gall[obs.r2,k]
    return q0,q1,g


def h_scores(obs,model,rho):
    rho=np.asarray(rho,float)
    if np.any(rho<=0) or np.any(rho>1) or np.any(rho[:,1]>rho[:,0]):
        raise ValueError('Invalid design probabilities')
    q0,q1,g=components(obs,model)
    score=q0.copy()
    score[obs.r1]+=(q1-q0)[obs.r1]/rho[obs.h[obs.r1],0]
    score[obs.r2]+=(g-q1)[obs.r2]/rho[obs.h[obs.r2],1]
    return score,(q0,q1,g)


def design_from(tau,var,moments,oracle=False):
    values=RULES@tau/H
    inc=int(np.argmax(values))
    others=np.flatnonzero(np.arange(len(RULES))!=inc)
    disagreement=(RULES[inc]-RULES[others])**2
    gaps=values[inc]-values[others]
    se=np.sqrt(disagreement@var/H**2)
    scales=np.maximum(gaps,.01) if oracle else np.maximum.reduce([gaps,1.64*se,np.full(len(gaps),.01)])
    return dict(tau=tau,incumbent=inc,disagreement=disagreement,gaps=gaps,se=se,
                scales=scales,moments=moments)


def pilot_design(obs,model,rho):
    hs,(q0,q1,g)=h_scores(obs,model,rho)
    m=np.zeros((H,3)); tau=np.zeros(H); var=np.zeros(H)
    for h in range(H):
        ix=obs.h==h
        m[h]=[q0[ix].var(ddof=1),np.mean((q1-q0)[ix&obs.r1]**2),
              np.mean((g-q1)[ix&obs.r2]**2)]
        tau[h]=hs[ix].mean()
        var[h]=hs[ix].var(ddof=1)/ix.sum()
    return design_from(tau,var,m)


def true_moments(setting,n_per=20000):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,919,setting.sid]))
    d=generate(setting,n_per,rng)
    obs=observe(d,np.ones((2,len(d.h)),bool))
    q0,q1,g=components(obs,true_model(setting))
    m=np.array([[q0[d.h==h].var(),np.mean((q1-q0)[d.h==h]**2),
                 np.mean((g-q1)[d.h==h]**2)] for h in range(H)])
    return design_from(setting.effects(),np.zeros(H),m,oracle=True)


def disagreement_strata(design):
    selected=design['gaps']<=1.64*design['se']
    if not selected.any():
        selected=design['gaps']==design['gaps'].min()
    return np.flatnonzero(design['disagreement'][selected].sum(axis=0)>0)


def target_objective(counts,lower,design,method,size):
    p=np.asarray(counts)/size
    m=design['moments']
    per=m[:,0]+m[:,1]/p[:,0]+m[:,2]/p[:,1]
    if method in {'ate','ate_full'}:
        return float(per.sum()/H)
    return float(np.max(design['disagreement']@per/H/design['scales']**2))


def allocate(lower,budget,design,method,size=2*FOLD_N):
    """Convex allocation, followed by hard-budget integer rounding.

    Full methods add paired L1/L2 increments and leave at most 2 cost units
    unspent. The reviewer actually recovers both values on the same new row.
    """
    lower=np.asarray(lower,int)
    budget=int(budget)
    if budget<0:
        raise ValueError('Negative budget')
    is_full=method in FULL_METHODS
    if method in {'uniform','disagreement'}:
        active=np.arange(H) if method=='uniform' else disagreement_strata(design)
        counts=lower.copy()
        for i in range(budget//int(COST.sum())):
            eligible=[h for h in active if counts[h,0]<size]
            if not eligible: break
            h=min(eligible,key=lambda h:(counts[h,0]-lower[h,0],h))
            counts[h]+=1
        return counts,True
    lo=lower/size
    m=np.maximum(design['moments'],1e-10)
    ate=method in {'ate','ate_full'}
    coeff=np.ones((1,H))/H if ate else design['disagreement']/H/design['scales'][:,None]**2
    coeff=coeff/max(float(np.max(coeff)),1.)
    full=is_full
    if full:
        # z is the per-stratum increase, common to both recording probabilities.
        x0=np.minimum(np.full(H,budget/(H*size*3)),1-lo[:,0])
        bounds=[(0.,float(1-v)) for v in lo[:,0]]
        weights=np.full(H,size*3.)
        allowed=float(budget)
        def probabilities(x): return lo+x[:H,None]
        nd=H
    else:
        x0=np.minimum(lo+budget/(H*size*3),1.).ravel()
        bounds=[(float(v),1.) for v in lo.ravel()]
        weights=(np.ones((H,2))*size*COST).ravel()
        allowed=float(np.sum(lower*COST)+budget)
        def probabilities(x): return x[:2*H].reshape(H,2)
        nd=2*H
    def vals(x):
        p=probabilities(x)
        return coeff@(m[:,0]+m[:,1]/p[:,0]+m[:,2]/p[:,1])
    def deriv(x):
        p=probabilities(x)
        dp=-m[:,1:]/p**2
        return (coeff*(dp.sum(axis=1))[None,:] if full else
                (coeff[:,:,None]*dp[None,:,:]).reshape(len(coeff),2*H))
    scale=max(float(np.max(vals(x0))),1e-12)
    constraints=[dict(type='ineq',fun=lambda x:(allowed-weights@x[:nd])/max(allowed,1.),
                     jac=lambda x:np.r_[-weights/max(allowed,1.),np.zeros(len(x)-nd)])]
    if not full:
        nest=np.zeros((H,nd))
        for h in range(H): nest[h,2*h]=1.;nest[h,2*h+1]=-1.
        constraints.append(dict(type='ineq',fun=lambda x:nest@x[:nd],
                                jac=lambda x:np.column_stack([nest,np.zeros((H,len(x)-nd))])))
    if ate:
        fun=lambda x:float(vals(x)[0]/scale)
        jac=lambda x:deriv(x)[0]/scale
    else:
        x0=np.r_[x0,1.]
        bounds=bounds+[(0.,None)]
        constraints.append(dict(type='ineq',fun=lambda x:x[-1]-vals(x)/scale,
                                jac=lambda x:np.column_stack([-deriv(x)/scale,np.ones(len(coeff))])))
        fun=lambda x:float(x[-1])
        jac=lambda x:np.r_[np.zeros(nd),1.]
    result=minimize(fun,x0,jac=jac,bounds=bounds,constraints=constraints,method='SLSQP',
                    options=dict(ftol=1e-9,maxiter=200))
    p=probabilities(result.x)
    feasible=(np.all(p>=lo-1e-7) and np.all(p<=1+1e-7) and np.all(p[:,1]<=p[:,0]+1e-7)
              and np.sum((p*size-lower)*COST)<=budget+1e-3)
    ok=bool(result.success and feasible)
    if not ok:
        p=probabilities(x0)
    if full:
        adds=np.floor(np.maximum(p[:,0]-lo[:,0],0)*size+1e-6).astype(int)
        counts=lower+adds[:,None]
    else:
        counts=np.maximum(np.floor(p*size+1e-6).astype(int),lower)
        counts[:,1]=np.minimum(counts[:,1],counts[:,0])
    remaining=budget-int(np.sum((counts-lower)*COST))
    while remaining>=(3 if full else 1):
        old=target_objective(counts,lower,design,method,size)
        candidates=[]
        for h in range(H):
            for stage in ([2] if full else [0,1]):
                cost=3 if stage==2 else int(COST[stage])
                if cost>remaining: continue
                new=counts.copy()
                if stage==2:new[h]+=1
                else:new[h,stage]+=1
                if np.any(new[h]>size) or new[h,1]>new[h,0]: continue
                gain=(old-target_objective(new,lower,design,method,size))/cost
                candidates.append((gain,-h,-stage,new,cost))
        if not candidates:break
        best=max(candidates,key=lambda v:v[:3])
        counts,remaining=best[3],remaining-best[4]
    assert np.all(counts>=lower) and np.all(counts[:,1]<=counts[:,0])
    assert np.sum((counts-lower)*COST)<=budget
    if full:assert np.all(counts[:,0]-lower[:,0]==counts[:,1]-lower[:,1])
    return counts,ok


@lru_cache(maxsize=64)
def load_oracle(sid):
    with np.load(ROOT/'results/true_moments.npz') as z:
        m=z[f'm{sid}']
    s=settings()[sid]
    return design_from(s.effects(),np.zeros(H),m,oracle=True)


def run_rep(task):
    sid,rep,seed=task
    s=settings()[sid]
    rng=np.random.default_rng(np.random.SeedSequence([seed,sid,rep]))
    pilot=generate(s,PILOT_N,rng)
    folds=[generate(s,FOLD_N,rng) for _ in range(2)]
    pranks=rng.uniform(size=(2,len(pilot.h)))
    ranks=[rng.uniform(size=(2,len(d.h))) for d in folds]
    pst0=initial_state(pilot,pranks)
    fst0=[initial_state(d,r) for d,r in zip(folds,ranks)]
    pbase=counts_of(pilot,pst0)
    fbase=[counts_of(d,st) for d,st in zip(folds,fst0)]
    values=RULES@s.effects()/H
    rows=[]
    for budget in BUDGETS:
        pcounts,_=allocate(pbase,int(round(budget/3)),None,'uniform',PILOT_N)
        pst,pcost=review(pilot,pst0,pcounts,pranks,full_bundles=True)
        po=observe(pilot,pst)
        design=pilot_design(po,fit_model(po),pcounts/PILOT_N)
        lower=fbase[0]+fbase[1]
        for method in METHODS:
            planned=load_oracle(sid) if method=='oracle_gap' else design
            target,ok=allocate(lower,budget-pcost,planned,method)
            split=[target//2,target-target//2]
            states_cost=[review(d,st,t,r,method in FULL_METHODS)
                         for d,st,t,r in zip(folds,fst0,split,ranks)]
            observed=[observe(d,sc[0]) for d,sc in zip(folds,states_cost)]
            cost=pcost+sum(sc[1] for sc in states_cost)
            assert cost<=budget
            for scoring in ['learned','true_nuisance']:
                tau=np.zeros(H)
                for f in range(2):
                    model=fit_model(nuisance_training(po,observed,f)) if scoring=='learned' else true_model(s)
                    hs,_=h_scores(observed[f],model,split[f]/FOLD_N)
                    tau+=np.array([hs[observed[f].h==h].mean() for h in range(H)])/2
                chosen=int(np.argmax(RULES@tau/H))
                regret=float(values.max()-values[chosen])
                rows.append(dict(sid=sid,rep=rep,budget=budget,method=method,scoring=scoring,
                    selected=chosen,wrong=int(regret>1e-10),regret=max(regret,0.),
                    cost=cost,pilot_cost=pcost,solver_ok=ok,
                    tau_mse=float(np.mean((tau-s.effects())**2)),
                    n_complete=int(target[:,1].sum()+pcounts[:,1].sum()),
                    analysis_complete=int(target[:,1].sum()),
                    **{f'tau_hat_{h}':float(tau[h]) for h in range(H)},
                    **{f'n1_{h}':int(target[h,0]) for h in range(H)},
                    **{f'n2_{h}':int(target[h,1]) for h in range(H)}))
    return rows


def nuisance_training(pilot,analysis_folds,evaluation_fold):
    """The held-out fold contributes no observations to its fitted models."""
    return concatenate(pilot,analysis_folds[1-evaluation_fold])


def freeze_protocol(reps,seed):
    p=ROOT/'results/protocol.json'
    protocol=dict(title='Honest methodological comparison of ordered confounder review',
        version='3.0',seed=seed,repetitions_per_setting=reps,budgets=list(BUDGETS),
        pilot_n_per_stratum=PILOT_N,analysis_n_per_fold_stratum=FOLD_N,
        pilot_budget_fraction=1/3,existing_probabilities=BASE.tolist(),costs=COST.tolist(),
        methods=METHODS,primary_pairs=PRIMARY_PAIRS,primary_metric='policy regret',
        primary_pool='equal weights over 24 NHANES settings and both budgets',
        uncertainty='paired Monte Carlo; budget correlation retained within replicate',
        primary_holm_family='3 pooled regret comparisons',
        cell_wrong_holm_family='144 primary-cell McNemar comparisons',
        nuisance_models='stratum logistic ridge + additive linear ridge; Gaussian working likelihood',
        scoring_modes=['learned two-fold cross-fit','known true nuisances on identical allocations'],
        oracle_moment_mc_per_stratum=20000,settings=[asdict(s)|dict(effects=s.effects().tolist()) for s in settings()],
        scope='Locally frozen before validation; not external preregistration. Technical smoke tests use another seed.')
    if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(protocol)):
        raise RuntimeError('Protocol already frozen with different settings')
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(protocol,indent=2))
    return protocol


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reps',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--only',type=int,nargs='*')
    args=parser.parse_args()
    out=ROOT/'results'
    out.mkdir(exist_ok=True,parents=True)
    if not args.smoke:freeze_protocol(args.reps,args.seed)
    if not (out/'true_moments.npz').exists():
        arrays={}
        for s in settings():
            arrays[f'm{s.sid}']=true_moments(s)['moments']
        np.savez(out/'true_moments.npz',**arrays)
    use=list(range(len(settings()))) if args.only is None else args.only
    tasks=[(sid,r,args.seed) for sid in use for r in range(args.reps)]
    start=time.time()
    destination=out/('smoke.csv' if args.smoke else 'replicates.csv')
    records=0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k,rows in enumerate(pool.map(run_rep,tasks,chunksize=5),1):
            df=pd.DataFrame(rows)
            df.to_csv(destination,mode='w' if k==1 else 'a',header=k==1,index=False)
            records+=len(rows)
            if k%100==0 or k==len(tasks):
                print(f'{k}/{len(tasks)} replicate-settings; {time.time()-start:.1f}s; {records} rows',flush=True)
    if not args.smoke:
        manifest=dict(reps=args.reps,seed=args.seed,settings=use,records=records,
            elapsed_seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            protocol_sha256=hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest())
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
