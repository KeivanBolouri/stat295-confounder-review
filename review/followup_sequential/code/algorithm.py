"""Sequential contrast acquisition; a model-based research candidate.

Only visible sufficient statistics and observable review groups enter planning.
The ensemble is empirical-Bayes planning uncertainty, not a calibrated confidence
region. No regret guarantee or superiority claim is made.
"""
from dataclasses import dataclass
import heapq
import numpy as np
from scipy.special import ndtr
import baseline as b

@dataclass(frozen=True)
class Config:
    draws: int = 128
    batch: int = 64
    exploration: float = .10
    strength: float = 2.

def visible(full, state):
    """Remove hidden fields before handing a record table to any planner."""
    latent=np.zeros(len(full.h),int)
    latent[state[0]]=2*b.LAT[full.l[state[0]],0]
    latent[state[1]]=full.l[state[1]]
    return b.Data(full.h.copy(),full.a.copy(),full.y.copy(),latent,full.age.copy())

class Counts:
    def __init__(self, data, state, H, use=None):
        if use is None: use=np.ones(len(data.h),bool)
        self.H=H
        c=(data.h*2+data.a)*2+data.y
        self.phay=np.bincount(c[use],minlength=H*4).reshape(H,2,2).astype(float)
        m1=use&state[0];m2=use&state[1]
        self.n1=np.bincount(c[m1],minlength=H*4).reshape(H,2,2).astype(float)
        self.s1=np.bincount(c[m1],weights=b.LAT[data.l[m1],0],
                            minlength=H*4).reshape(H,2,2).astype(float)
        c2=c[m2]*2+b.LAT[data.l[m2],0]
        self.n2=np.bincount(c2,minlength=H*8).reshape(H,2,2,2).astype(float)
        self.s2=np.bincount(c2,weights=b.LAT[data.l[m2],1],
                            minlength=H*8).reshape(H,2,2,2).astype(float)

    def add_paid_reveals(self, revealed, previous_state, indexes):
        """Reviewer supplies the genuinely revealed values only after payment."""
        ix=np.asarray(indexes,int);c=(revealed.h[ix]*2+revealed.a[ix])*2+revealed.y[ix]
        l1=b.LAT[revealed.l[ix],0];l2=b.LAT[revealed.l[ix],1]
        new1=~previous_state[0,ix];new2=~previous_state[1,ix]
        np.add.at(self.n1.ravel(),c[new1],1)
        np.add.at(self.s1.ravel(),c[new1],l1[new1])
        code=c*2+l1
        np.add.at(self.n2.ravel(),code[new2],1)
        np.add.at(self.s2.ravel(),code[new2],l2[new2])

    def parameters(self,strength=2.):
        prior1=(self.s1.sum(axis=0)+.5)/(self.n1.sum(axis=0)+1.)
        prior2=(self.s2.sum(axis=0)+.5)/(self.n2.sum(axis=0)+1.)
        return (self.s1+strength*prior1,self.n1-self.s1+strength*(1-prior1),
                self.s2+strength*prior2,self.n2-self.s2+strength*(1-prior2))

    def fit(self,strength=2.):
        a1,b1,a2,b2=self.parameters(strength)
        return model_from_parameters(self.phay,a1/(a1+b1),a2/(a2+b2))

def model_from_parameters(phay,p1,p2):
    """Supports one fit or a leading ensemble-draw dimension."""
    pl1=np.stack([1-p1,p1],axis=-1)
    pl2=np.stack([1-p2,p2],axis=-1)
    joint=(phay[...,None,None]*pl1[...,None]*pl2)
    joint=joint.reshape(joint.shape[:-2]+(4,))
    mass=joint.sum(axis=-2)
    mu=np.divide(joint[...,1,:],mass,out=np.full_like(mass,.5),where=mass>0)
    hl=mass.sum(axis=-2)
    pL=np.divide(hl,hl.sum(axis=-1,keepdims=True),
                  out=np.full_like(hl,.25),where=hl.sum(axis=-1,keepdims=True)>0)
    tau=(pL*(mu[...,1,:]-mu[...,0,:])).sum(axis=-1)
    prop=np.divide(mass[...,1,:],hl,out=np.full_like(hl,.5),where=hl>0)
    q=np.divide(joint,joint.sum(axis=-1,keepdims=True),
                 out=np.full_like(joint,.25),where=joint.sum(axis=-1,keepdims=True)>0)
    return dict(joint=joint,mu=mu,pL=pL,tau=tau,prop=prop,q=q)

def conditional_probabilities(model):
    """Per observable review type: none known, or known L1 and missing L2."""
    q=model['q'];H=q.shape[-4]
    p0=q.reshape(q.shape[:-4]+(H*4,4))
    z=q.reshape(q.shape[:-1]+(2,2))
    z=np.divide(z,z.sum(axis=-1,keepdims=True),out=np.full_like(z,.5),
                  where=z.sum(axis=-1,keepdims=True)>0)
    p1=z.reshape(z.shape[:-5]+(H*8,2))
    padded=np.concatenate([p1,np.zeros_like(p1)],axis=-1)
    return np.concatenate([p0,padded],axis=-2)

def ensemble(counts,rules,pH,rng,config):
    a1,b1,a2,b2=counts.parameters(config.strength)
    p1=rng.beta(a1,b1,size=(config.draws,)+a1.shape)
    p2=rng.beta(a2,b2,size=(config.draws,)+a2.shape)
    model=model_from_parameters(counts.phay[None],p1,p2)
    values=model['tau']@(rules*pH).T
    # Full-bundle outcomes use both conditional probabilities. For an L2-only
    # query, L1 was already observed: its likelihood factor must NOT be reused.
    full=(np.stack([1-p1,p1],axis=-1)[...,None]*
          np.stack([1-p2,p2],axis=-1)).reshape(config.draws,counts.H*4,4)
    only2=np.stack([1-p2,p2],axis=-1).reshape(config.draws,counts.H*8,2)
    likelihood=np.concatenate([full,np.concatenate([only2,np.zeros_like(only2)],axis=-1)],axis=1)
    return values,likelihood

def explained_contrast_variance(values,likelihood):
    """Exact variance reduction in the empirical ensemble, by total variance."""
    j,k=np.triu_indices(values.shape[1],1)
    centered=values-values.mean(axis=0)
    cov=np.einsum('mj,mto->jto',centered,likelihood,optimize=True)/len(values)
    meanp=likelihood.mean(axis=0)
    difference=cov[j]-cov[k]
    reduction=np.divide(difference*difference,meanp[None],
                         out=np.zeros_like(difference),where=meanp[None]>1e-15).sum(axis=-1)
    return j,k,reduction

def contrast_priority(counts,rules,pH,rng,config):
    values,likelihood=ensemble(counts,rules,pH,rng,config)
    j,k,reduction=explained_contrast_variance(values,likelihood)
    delta=values[:,j]-values[:,k]
    mean=delta.mean(axis=0);sd=delta.std(axis=0)
    # Gaussian opportunity-loss curvature: phi(mean/sd)/(2*sd).
    curvature=np.zeros_like(sd);good=sd>1e-10
    curvature[good]=np.exp(-.5*(mean[good]/sd[good])**2)/(2*np.sqrt(2*np.pi)*sd[good])
    probability_best=np.bincount(values.argmax(axis=1),minlength=rules.shape[0])/len(values)
    weight=(probability_best[j]+probability_best[k])*curvature
    if weight.sum()>0: weight/=weight.sum()
    score=weight@reduction
    return score,dict(plausible_rules=int((probability_best>0).sum()),
                     maximum_winner_frequency=float(probability_best.max()))

def if_priority(model,full_score=False):
    H=len(model['tau']);A=np.arange(2)[None,:,None,None]
    Y=np.arange(2)[None,None,:,None]
    e=np.clip(model['prop'],.05,.95)[:,None,None,:]
    mu=model['mu'][:,:,None,:]
    treatment_contrast=(model['mu'][:,1]-model['mu'][:,0])[:,None,None,:] if full_score else model['tau'][:,None,None,None]
    g=treatment_contrast+(A/e-(1-A)/(1-e))*(Y-mu)
    p=conditional_probabilities(model)
    g0=g.reshape(H*4,4)
    g1=g.reshape(H,2,2,2,2).reshape(H*8,2)
    gp=np.concatenate([g0,np.concatenate([g1,np.zeros_like(g1)],axis=-1)],axis=0)
    variance=np.maximum((p*gp*gp).sum(axis=-1)-(p*gp).sum(axis=-1)**2,0)
    return np.sqrt(variance)

class Groups:
    """Random queues classified exclusively by information already observed."""
    def __init__(self,data,state,pools,rng,H):
        self.H=H;self.queues=[np.empty(0,int) for _ in range(H*12)]
        for pat,pool in enumerate(pools):
            code=(data.h[pool]*2+data.a[pool])*2+data.y[pool]
            if pat: code=H*4+code*2+b.LAT[data.l[pool],0]
            for key in np.unique(code):
                self.queues[int(key)]=rng.permutation(pool[code==key])
        self.capacity=np.array([len(x) for x in self.queues])
        self.used=np.zeros(H*12,int)
        self.pattern=np.r_[np.zeros(H*4,int),np.ones(H*8,int)]
        self.cost=np.where(self.pattern==0,3,2)

    def take(self,types):
        answer=[]
        for t in types:
            assert self.used[t]<self.capacity[t]
            answer.append(self.queues[t][self.used[t]])
            self.used[t]+=1
        return np.array(answer,int)

def choose_batch(groups,need,priority,method,rng,exploration):
    """Neyman marginal allocation or frozen-score greedy batch, with exploration."""
    remaining=groups.capacity-groups.used
    types=[]
    for pat,n in enumerate(need):
        if not n:continue
        eligible=(groups.pattern==pat)&(remaining>0)
        random_n=min(int(n),int(np.ceil(exploration*n)))
        for _ in range(random_n):
            weights=np.where(eligible,remaining,0).astype(float)
            t=int(rng.choice(len(weights),p=weights/weights.sum()))
            types.append(t);remaining[t]-=1;eligible[t]=remaining[t]>0
        n=int(n-random_n)
        if not n:continue
        if method=='sequential_contrast':
            # Greedy batch approximation: priorities stay fixed for at most
            # config.batch chart completions, then actual reveals trigger refit.
            keys=rng.random(len(remaining))
            order=np.lexsort((keys,-priority/groups.cost))
            for t in order:
                if groups.pattern[t]!=pat:continue
                k=min(n,int(remaining[t]))
                if k:
                    types.extend([int(t)]*k);remaining[t]-=k;n-=k
                if n==0:break
        else:
            # Cumulative design: do not restart one-per-cell at every wave.
            used=groups.capacity-remaining
            weight=(groups.capacity*priority)**2
            heap=[]
            for t in np.flatnonzero(eligible):
                marginal=weight[t]/((used[t]+1)*(used[t]+2))
                heapq.heappush(heap,(-marginal,int(t)))
            for _ in range(n):
                _,t=heapq.heappop(heap);types.append(t)
                used[t]+=1;remaining[t]-=1
                if remaining[t]>0:
                    marginal=weight[t]/((used[t]+1)*(used[t]+2))
                    heapq.heappush(heap,(-marginal,t))
    return np.array(types,int)

def sequential_review(full,base,pools,quota,rules,pH,rng,method,config=Config()):
    state=base.copy();observed=visible(full,state)
    counts=Counts(observed,state,len(pH))
    groups=Groups(observed,state,pools,rng,len(pH))
    remaining=np.array(quota,int).copy();trace=[];wave=0
    while remaining.sum():
        wave+=1
        # Quotas preserve the same total cost and completions as all baselines.
        total=min(config.batch,int(remaining.sum()))
        need=np.floor(total*remaining/remaining.sum()).astype(int)
        while need.sum()<total:
            available=np.flatnonzero(need<remaining)
            key=available[np.argmax(remaining[available]-need[available])]
            need[key]+=1
        model=counts.fit(config.strength)
        diagnostics={}
        if method=='sequential_contrast':
            priority,diagnostics=contrast_priority(counts,rules,pH,rng,config)
            if not np.isfinite(priority).all() or priority.max()<=1e-20:
                priority=if_priority(model,full_score=True);allocation_method='sequential_if'
                diagnostics['fallback']=True
            else:allocation_method=method;diagnostics['fallback']=False
        else:
            priority=if_priority(model,full_score=method!='sequential_if_original');allocation_method=method
            if method=='sequential_gap':
                value=rules@(pH*model['tau']);best=value.argmax()
                gap=np.maximum(value[best]-value,.005)
                impact=np.max(abs(rules[best,None]-rules)/gap[:,None],axis=0)
                h=np.r_[np.repeat(np.arange(len(pH)),4),np.repeat(np.arange(len(pH)),8)]
                priority*=impact[h]
        types=choose_batch(groups,need,priority,allocation_method,rng,config.exploration)
        picked=groups.take(types)
        assert len(picked)==total and not state[1,picked].any()
        previous=state.copy();state[:,picked]=True
        # This is the only place new hidden values are made available.
        newly_visible=visible(full,state)
        counts.add_paid_reveals(newly_visible,previous,picked)
        remaining-=need
        trace.append(dict(wave=wave,reviews=len(picked),cost=int(groups.cost[types].sum()),
                          remaining=int(remaining.sum()),**diagnostics))
    return state,trace
