"""Prospective synthetic DGP and oracle calculations, isolated from learning."""
from dataclasses import dataclass,replace
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp


@dataclass(frozen=True)
class Scenario:
    name: str
    information: float
    recording: str
    weak_overlap: bool=False
    stage2_l1: float=0.


SCENARIOS=[Scenario('high_recording_low_information',.15,'high'),
    Scenario('high_recording_high_information',1.2,'high'),
    Scenario('low_recording_low_information',.15,'low'),
    Scenario('low_recording_high_information',1.2,'low'),
    Scenario('weak_overlap_high_information',1.2,'low',True)]


def treatment_probability(x,l1,l2,scenario):
    linear=-.25+.35*x[:,0]+.25*x[:,1]+.65*l1+.65*l2
    return expit(linear*(3.5 if scenario.weak_overlap else 1.))


def potential_means(x,l1,l2,scenario):
    m0=.4+.3*x[:,0]+.15*x[:,1]+scenario.information*l1+.6*l2
    tau=.65*x[:,0]-.05
    return m0,m0+tau


def recording_probabilities(x,a,y,l1,scenario):
    # Outcome-dependent MAR, not independent random deletion.
    yscale=(y-1.)/1.5
    b1,b2=(1.5,1.2) if scenario.recording=='high' else (.8,-.5)
    p1=expit(b1+.15*x[:,0]+.15*a+.2*yscale)
    p2=expit(b2-.10*x[:,0]+.15*a+.2*yscale+scenario.stage2_l1*l1)
    return p1,p2


def make_synthetic(n,scenario,seed):
    rng=np.random.default_rng(seed)
    x=np.c_[rng.uniform(-1,1,n),rng.binomial(1,.5,n)]
    pl1=expit(-.2+.5*x[:,0]+.25*x[:,1])
    l1=rng.binomial(1,pl1)
    pl2=expit(-.4+.3*x[:,0]+.7*l1)
    l2=rng.binomial(1,pl2)
    e=treatment_probability(x,l1,l2,scenario)
    a=rng.binomial(1,e)
    m0,m1=potential_means(x,l1,l2,scenario)
    y=np.where(a==1,m1,m0)+rng.normal(0,.7,n)
    p1,p2=recording_probabilities(x,a,y,l1,scenario)
    r1=rng.binomial(1,p1);r2=r1*rng.binomial(1,p2)
    observed=pd.DataFrame({'X1':x[:,0],'X2':x[:,1],'A':a,'Y':y,
        'L1':np.where(r1,l1,np.nan),'L2':np.where(r2,l2,np.nan),'R1':r1,'R2':r2})
    truth={'X':x,'L1':l1,'L2':l2,'mu0':m0,'mu1':m1,'e':e,'p1':p1,'p2':p2}
    return observed,truth


def oracle_scores(observed,truth,scenario):
    x=truth['X'];a=observed.A.to_numpy();y=observed.Y.to_numpy();n=len(y)
    candidates=[(0,0),(0,1),(1,0),(1,1)]
    logw=[];gg=[]
    for l1,l2 in candidates:
        u=np.full(n,l1);v=np.full(n,l2)
        p1=expit(-.2+.5*x[:,0]+.25*x[:,1])
        p2=expit(-.4+.3*x[:,0]+.7*u)
        e=treatment_probability(x,u,v,scenario)
        m0,m1=potential_means(x,u,v,scenario)
        ma=np.where(a,m1,m0)
        logw.append(np.log(np.where(l1,p1,1-p1))+np.log(np.where(l2,p2,1-p2))+
            np.log(np.where(a,e,1-e))-.5*((y-ma)/.7)**2)
        gg.append(np.c_[m0+(1-a)/(1-e)*(y-m0),m1+a/e*(y-m1)])
    lw=np.column_stack(logw);post=np.exp(lw-logsumexp(lw,axis=1)[:,None])
    gs=np.stack(gg,axis=1)
    q0=np.sum(post[:,:,None]*gs,axis=1)
    q1=np.zeros((n,2))
    for l1 in [0,1]:
        ii=truth['L1']==l1; jj=np.array([c[0]==l1 for c in candidates])
        pp=post[ii][:,jj];pp=pp/pp.sum(axis=1)[:,None]
        q1[ii]=np.sum(pp[:,:,None]*gs[ii][:,jj],axis=1)
    e=truth['e'];m0=truth['mu0'];m1=truth['mu1']
    g=np.c_[m0+(1-a)/(1-e)*(y-m0),m1+a/e*(y-m1)]
    r1=observed.R1.to_numpy();r2=observed.R2.to_numpy()
    p1=truth['p1'];p2=truth['p2']
    seq=q0+r1[:,None]/p1[:,None]*(q1-q0)+r2[:,None]/(p1*p2)[:,None]*(g-q1)
    weighted_cc=r2[:,None]/(p1*p2)[:,None]*g
    augmented_cc=q0+r2[:,None]/(p1*p2)[:,None]*(g-q0)
    return seq,weighted_cc,augmented_cc,g,q0,q1


def truth_value(policy,truth):
    actions=policy.actions(truth['X'][:,0])
    return float(np.mean(np.where(actions,truth['mu1'],truth['mu0'])))
