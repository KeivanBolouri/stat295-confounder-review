"""Two-wave confounder acquisition: published scores and bounded joint reconstruction.

This is a methods comparison, not a new identification or optimality result.
The Wang OE and RBF-MMD CB scores follow the published formulas. The common
learner, costs, two-wave schedule, and ordered extension are declared adaptations.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
LAT=np.array([[0,0],[0,1],[1,0],[1,1]],int)
RULES=np.array([[0,0,0,0,0],[0,0,0,0,1],[0,0,0,1,1],
                [0,0,1,1,1],[0,1,1,1,1],[1,1,1,1,1]],float)
NAMES=['none','65+','60+','55+','50+','all']
METHODS=['uniform','if_neyman','ods','wang_oe','wang_cb','gap_neyman']
LAMBDAS=(.5,2.,8.)
SEED=20261114

@dataclass
class Data:
    h: np.ndarray
    a: np.ndarray
    y: np.ndarray
    l: np.ndarray
    age: np.ndarray

def count(data, mask, size, code):
    return np.bincount(code[mask],minlength=size).astype(float)

def reconstruct(data, state, H, use=None, strength=2.):
    """Sequential conditional multinomial reconstruction, with pooled smoothing.

    Recover P(L1|H,A,Y) and P(L2|H,A,Y,L1), then the full joint law.
    MAR here conditions on the observed outcome. Acquisition may depend on Y.
    No inverse inclusion probabilities are estimated or used in this scorer.
    """
    if use is None: use=np.ones(len(data.h),bool)
    h,a,y=data.h,data.a,data.y
    c=(h*2+a)*2+y
    c1=c*2+LAT[data.l,0]
    phay=count(data,use,H*4,c).reshape(H,2,2)
    # Only smoothing of conditional expensive-covariate distributions.
    obs1=use & state[0]; obs2=use & state[1]
    n1=count(data,obs1,H*4,c).reshape(H,2,2)
    s1=count(data,obs1 & (LAT[data.l,0]==1),H*4,c).reshape(H,2,2)
    prior1=(s1.sum(axis=0)+.5)/(n1.sum(axis=0)+1.)
    p1=(s1+strength*prior1)/(n1+strength)
    n2=count(data,obs2,H*8,c1).reshape(H,2,2,2)
    s2=count(data,obs2 & (LAT[data.l,1]==1),H*8,c1).reshape(H,2,2,2)
    prior2=(s2.sum(axis=0)+.5)/(n2.sum(axis=0)+1.)
    p2=(s2+strength*prior2)/(n2+strength)
    pl1=np.stack([1-p1,p1],axis=-1)
    pl2=np.stack([1-p2,p2],axis=-1)
    joint=(phay[:,:,:,None,None]*pl1[:,:,:,:,None]*pl2).reshape(H,2,2,4)
    # Entirely empty H,A,Y cells receive no mass; full-support conditional tables
    # remain available. Mu in an empty treatment/covariate cell defaults to 1/2.
    mass=joint.sum(axis=2)                         # H,A,L
    mu=np.divide(joint[:,:,1,:],mass,out=np.full_like(mass,.5),where=mass>0)
    hl=mass.sum(axis=1)
    pL=np.divide(hl,hl.sum(axis=1,keepdims=True),out=np.full_like(hl,.25),where=hl.sum(axis=1,keepdims=True)>0)
    tau=(pL*(mu[:,1]-mu[:,0])).sum(axis=1)
    prop=np.divide(mass[:,1],hl,out=np.full_like(hl,.5),where=hl>0)
    q=joint/np.maximum(joint.sum(axis=-1,keepdims=True),1e-30)
    diagnostics={'empty_l1_cells':float((n1==0).mean()),
                 'empty_l2_cells':float((n2==0).mean()),
                 'prop_tail_fraction':float(((prop<.05)|(prop>.95)).mean()),
                 'min_propensity':float(prop.min()),
                 'n_complete':int(obs2.sum()),'n_analysis':int(use.sum())}
    return {'joint':joint,'mu':mu,'prop':prop,'pL':pL,'tau':tau,'q':q,
            'diagnostics':diagnostics}

def initialize(data, native, rng):
    n=len(data.h)
    u=rng.random(n)
    if native: return np.vstack([np.ones(n,bool),u<.10])
    return np.vstack([u<.35,u<.10])

def quotas(state, eligible, budget):
    """Common cost-pattern quotas. No method gets more completed charts.

    Pattern 0 costs 3 (both variables); pattern 1 costs 2 (L2 upgrade).
    Allocate approximately equal review probability across eligible people,
    then spend the remainder while respecting costs/capacities.
    """
    pools=[np.flatnonzero(eligible & ~state[0]),
           np.flatnonzero(eligible & state[0] & ~state[1])]
    N=np.array([len(p) for p in pools]); costs=np.array([3,2])
    denom=int(N@costs)
    q=np.minimum(N,np.floor(N*min(budget/max(denom,1),1)).astype(int))
    rem=int(budget-q@costs)
    while True:
        avail=np.flatnonzero((q<N)&(costs<=rem))
        if not len(avail): break
        # Increase the least-sampled pattern, with a fixed deterministic tie rule.
        k=avail[np.argmin((q[avail]+1)/np.maximum(N[avail],1))]
        q[k]+=1; rem-=int(costs[k])
    return pools,q,int(q@costs)

def complete(state, indexes):
    out=state.copy(); out[:,indexes]=True
    return out

def select_uniform(pools, q, rng):
    return np.concatenate([rng.choice(p,int(k),replace=False) for p,k in zip(pools,q)])

def categorical_prob(model,data,state,include_y):
    h,a,y=data.h,data.a,data.y
    if include_y: p=model['q'][h,a,y].copy()
    else:
        m=model['joint'].sum(axis=2)
        p=m[h,a].copy()
        p/=np.maximum(p.sum(axis=1,keepdims=True),1e-30)
        p[p.sum(axis=1)==0]=.25
    r=state[0]
    p[r]*=(LAT[:,0][None,:]==LAT[data.l[r],0,None])
    p/=np.maximum(p.sum(axis=1,keepdims=True),1e-30)
    return p

def outcome_error(mu,p,y):
    return np.abs(y-(mu*p).sum(axis=1))

def rbf_kernel(features,sigma=1.):
    sq=(features*features).sum(axis=1)
    return np.exp(-np.maximum(sq[:,None]+sq[None,:]-2*features@features.T,0)/(2*sigma*sigma))

def cb_after_add(counts,kernel):
    """Exact biased RBF-MMD^2 after each candidate type is added to own arm.

    This matches mmd_rbf in the public Wang implementation (not sqrt MMD).
    Returns [treatment, candidate_type].
    """
    n=counts.sum(axis=1)
    if np.any(n==0): return np.zeros((2,len(kernel)))
    v=counts@kernel
    selfsum=np.einsum('ij,ij->i',v,counts)
    cross=float(v[0]@counts[1])
    out=np.empty((2,len(kernel)))
    for a in (0,1):
        b=1-a
        out[a]=(selfsum[a]+2*v[a]+np.diag(kernel))/(n[a]+1)**2
        out[a]+=selfsum[b]/n[b]**2
        out[a]-=2*(cross+v[b])/((n[a]+1)*n[b])
    return out

def scores(model,data,state,design,kernel,rule_matrix,pH):
    py=categorical_prob(model,data,state,True)
    pn=categorical_prob(model,data,state,False) # Wang's confounder model excludes Y.
    mu=model['mu'][data.h,data.a]
    oe=outcome_error(mu,pn,data.y)
    H=len(pH)
    cnt=np.zeros((2,H*4))
    known=design & state[1]
    np.add.at(cnt,(data.a[known],data.h[known]*4+data.l[known]),1)
    cbtypes=cb_after_add(cnt,kernel).reshape(2,H,4)
    cb=(pn*cbtypes[data.a,data.h]).sum(axis=1)
    # The ATE influence function is used only to choose reviews, not as scorer.
    e=np.clip(model['prop'][data.h],.05,.95)
    a=data.a[:,None]
    g=model['tau'][data.h,None]+(a/e-(1-a)/(1-e))*(data.y[:,None]-mu)
    vg=np.maximum((py*g*g).sum(axis=1)-(py*g).sum(axis=1)**2,0)
    inf=np.sqrt(vg)
    pv=rule_matrix@(pH*model['tau'])
    best=int(np.argmax(pv))
    gaps=np.maximum(pv[best]-pv,.005) # prespecified probability-scale floor.
    impact=np.max(np.abs(rule_matrix[best,None,:]-rule_matrix)/gaps[:,None],axis=0)
    return {'wang_oe':oe,'wang_cb':-cb,'if_neyman':inf,
            'gap_neyman':inf*impact[data.h]}

def neyman_counts(capacity,priority,total):
    """Integer Neyman allocation using N_s SD_s / sqrt(n_s(n_s+1)).

    One review in each nonempty cell when feasible, then allocate by the exact
    marginal reduction in sum N_s^2 SD_s^2/n_s, as in integer Neyman schemes.
    """
    cap=np.asarray(capacity,int); w=cap*np.asarray(priority,float)
    k=np.zeros(len(cap),int)
    non=np.flatnonzero(cap)
    if total>=len(non): k[non]=1
    else:
        k[non[np.argsort(-w[non],kind='stable')[:total]]]=1
        return k
    # All marginal gains can be ranked together because each cell's sequence
    # decreases. This is equivalent to repeated greedy allocation, much faster.
    need=int(total-k.sum())
    if need:
        cells=np.repeat(np.arange(len(cap)),np.maximum(cap-1,0))
        step=np.concatenate([np.arange(1,c) for c in cap if c>1])
        gain=w[cells]/np.sqrt(step*(step+1))
        top=np.argpartition(-gain,need-1)[:need]
        k+=np.bincount(cells[top],minlength=len(cap))
    return k

def select_method(method,data,state,pools,quotas_,score,rng,H):
    chosen=[]
    for pat,(pool,n) in enumerate(zip(pools,quotas_)):
        n=int(n)
        if not n: continue
        if method=='uniform': pick=rng.choice(pool,n,replace=False)
        elif method=='ods':
            # Classic balanced case/control phase-two sample, with capacity caps.
            groups=[pool[data.y[pool]==a] for a in (0,1)]
            k=np.minimum([len(g) for g in groups],[n//2,n-n//2])
            for a in (0,1):
                k[a]+=min(len(groups[a])-k[a],n-int(k.sum()))
            pick=np.concatenate([rng.choice(g,int(x),replace=False) for g,x in zip(groups,k)])
        elif method in ('wang_oe','wang_cb'):
            # Native score ranking. Uniform random tie-breaking, one wave-two batch.
            pick=pool[np.lexsort((rng.random(len(pool)),-score[method][pool]))[:n]]
        else:
            c=(data.h[pool]*2+data.a[pool])*2+data.y[pool]
            if pat==1: c=c*2+LAT[data.l[pool],0]
            size=H*4*(2 if pat==1 else 1)
            cap=np.bincount(c,minlength=size)
            sums=np.bincount(c,weights=score[method][pool],minlength=size)
            pri=np.divide(sums,cap,out=np.zeros_like(sums),where=cap>0)
            k=neyman_counts(cap,pri,n)
            # Random keys yield a simple random sample inside each phase-one cell.
            order=np.lexsort((rng.random(len(pool)),c))
            start=np.r_[0,np.cumsum(cap)[:-1]]
            pick=np.concatenate([pool[order[z:z+x]] for z,x in zip(start,k) if x])
        chosen.append(pick)
    return np.concatenate(chosen) if chosen else np.array([],int)

def synthetic_factory(conf,winner,margin=.04):
    H=5; pH=np.full(H,.2)
    p2=expit(.7*(2*LAT[:,0]-1))
    pL=np.tile(.5*np.where(LAT[:,1],p2,1-p2),(H,1))
    cut=5-winner
    tau=np.array([(-min(.14,margin+.025*(cut-1-h)) if h<cut else
                   min(.14,margin+.025*(h-cut))) for h in range(H)])
    bound={max(0,cut-1),min(4,cut)} if conf=='boundary' else set()
    prop=np.array([expit((.3 if h in bound else .7)*(2*LAT[:,0]-1)+
                         (.9 if h in bound else .15)*(2*LAT[:,1]-1)) for h in range(H)])
    mu0=np.array([expit(-.5+(.15 if h in bound else .9)*(2*LAT[:,0]-1)+
                         (1.1 if h in bound else .15)*(2*LAT[:,1]-1)) for h in range(H)])
    features=np.column_stack([np.repeat(np.arange(H)/4,4),np.tile(2*LAT-1,(H,1))])
    return {'pH':pH,'pL':pL,'prop':prop,'mu0':mu0,'tau':tau,'age':np.arange(H),
            'rules':RULES,'features':features,'source':'synthetic'}

def generate(factory,n,rng):
    H=len(factory['pH'])
    hl=rng.choice(H*4,n,p=(factory['pH'][:,None]*factory['pL']).ravel())
    h,l=hl//4,hl%4
    a=rng.binomial(1,factory['prop'][h,l])
    mu=factory['mu0'][h,l]+a*factory['tau'][h]
    assert np.all((mu>=0)&(mu<=1))
    y=rng.binomial(1,mu)
    return Data(h,a,y,l,factory['age'][h])

def one_experiment(factory,n,budget,native,rep,sid,observed=None,technical=False):
    seed=99173 if technical else SEED
    rng=np.random.default_rng(np.random.SeedSequence([seed,sid,rep]))
    d=observed if observed is not None else generate(factory,n,rng)
    H=len(factory['pH']); n=len(d.h)
    state=initialize(d,native,rng)
    design=np.zeros(n,bool); design[rng.choice(n,n//4,replace=False)]=True
    pp,pq,pcost=quotas(state,design,int(budget//3))
    pilot=select_uniform(pp,pq,rng)
    base=complete(state,pilot)
    pools,q,mcost=quotas(base,~design,int(budget-pcost))
    pm=reconstruct(d,base,H,design,2.)
    kernel=rbf_kernel(factory['features'])
    ss=scores(pm,d,base,design,kernel,factory['rules'],factory['pH'])
    tv=factory['rules']@(factory['pH']*factory['tau'])
    best=int(np.argmax(tv)); pilotbest=int(np.argmax(factory['rules']@(factory['pH']*pm['tau'])))
    rows=[]
    for mi,method in enumerate(METHODS):
        mrng=np.random.default_rng(np.random.SeedSequence([seed,sid,rep,mi+11]))
        picked=select_method(method,d,base,pools,q,ss,mrng,H)
        final=complete(base,picked)
        for reuse in (False,True):
            use=np.ones(n,bool) if reuse else ~design
            for lam in LAMBDAS:
                fit=reconstruct(d,final,H,use,lam)
                est=factory['rules']@(factory['pH']*fit['tau'])
                chosen=int(np.argmax(est))
                delta=fit['tau']-factory['tau']
                row={'sid':sid,'rep':rep,'n':n,'budget':budget,'native':native,
                     'method':method,'reuse':reuse,'lambda':lam,
                     'cost':pcost+mcost,'pilot_cost':pcost,'pilot_best':pilotbest,
                     'pilot_correct':pilotbest==best,'best':best,'chosen':chosen,
                     'wrong':chosen!=best,'regret':float(tv[best]-tv[chosen]),
                     'tau_mse':float(factory['pH']@(delta**2)),
                     'tau_bias':float(factory['pH']@delta),
                     'max_abs_tau':float(np.max(np.abs(fit['tau']))),
                     'policy_value_error':float(est[chosen]-tv[chosen]),
                     **fit['diagnostics']}
                rows.append(row)
    return rows

def make_settings(kind):
    if kind=='synthetic':
        return [dict(kind=kind,n=n,frac=f,native=nat,conf=c,winner=w)
                for n in (1500,6000,24000) for f in (.15,.60)
                for nat in (True,False) for c in ('uniform','boundary') for w in (1,3)]
    if kind=='plasmode':
        return [dict(kind=kind,n=n,frac=f,native=False,conf='calibrated',winner=3)
                for n in (6000,12281,24000) for f in (.15,.60)]
    return [dict(kind=kind,n=12281,budget=b,native=False,conf='observed',winner=-1)
            for b in (1500,4500)]

def load_real():
    dat=np.load(ROOT/'data/nhanes_analysis.npz')
    factory={k:dat[k] for k in ['pH','pL','prop','mu0','tau','age','rules','features']}
    d=Data(dat['h'],dat['a'],dat['y'],dat['l'],dat['age'][dat['h']])
    return factory,d

def task(job):
    s,rep,technical=job
    sid=s['sid']
    if s['kind']=='synthetic': fac=synthetic_factory(s['conf'],s['winner']); obs=None
    else:
        fac,obs=load_real()
        if s['kind']=='plasmode': obs=None
        else:
            full=reconstruct(obs,np.ones((2,len(obs.h)),bool),len(fac['pH']),strength=2.)
            fac['tau']=full['tau']
    b=s.get('budget',int(round(s['n']*s.get('frac',0))))
    return one_experiment(fac,s['n'],b,s['native'],rep,sid,obs,technical)

def run(kind,reps,jobs,technical):
    settings=make_settings(kind)
    for j,s in enumerate(settings): s['sid']=j+(100 if kind=='plasmode' else 200 if kind=='observed' else 0)
    if technical: settings=settings[:2]
    payload=[(s,r,technical) for s in settings for r in range(reps)]
    start=time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        out=[]
        for i,batch in enumerate(pool.map(task,payload,chunksize=5)):
            out.extend(batch)
            if (i+1)%max(1,len(payload)//10)==0:
                print(json.dumps({'completed':i+1,'total':len(payload),'seconds':round(time.time()-start,1)}),flush=True)
    df=pd.DataFrame(out)
    dest=ROOT/'results'/('technical' if technical else kind)
    dest.mkdir(parents=True,exist_ok=True)
    df.to_csv(dest/'replicates.csv.gz',index=False)
    (dest/'settings.json').write_text(json.dumps(settings,indent=2))
    manifest={'kind':kind,'reps':reps,'settings':len(settings),'rows':len(df),
              'runtime_seconds':time.time()-start,'technical':technical,
              'seed':99173 if technical else SEED,
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['synthetic','plasmode','observed'],default='synthetic')
    p.add_argument('--reps',type=int,default=400);p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--technical',action='store_true');a=p.parse_args()
    run(a.kind,a.reps,a.jobs,a.technical)
