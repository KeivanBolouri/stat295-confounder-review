"""Controlled sensitivity of V3, preserving its DGP and review allocations.

Only evaluation weights change for clip10; it is a sensitivity analysis and can
introduce bias. A regression-only plug-in is an additional diagnostic. The V3
source is archived unchanged, not presented as a published comparator.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import importlib.util,sys,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('legacy',ROOT/'provenance/v3_comparison.py')
old=importlib.util.module_from_spec(spec);sys.modules['legacy']=old;spec.loader.exec_module(old)
# The unmodified source locates its calibration file relative to ROOT.
old.ROOT=ROOT
METHODS=['uniform','ate_full','disagreement','gap_full']

def clipped_scores(obs,model,rho):
    post,_=model.arrays(obs)
    e=np.clip(expit(model.prop[obs.h]@old.ZL.T),.03,.97)
    a=obs.a[:,None]
    mu=model.out[obs.h,0,None]+model.out[obs.h,1,None]*old.LATENT[:,0]+model.out[obs.h,2,None]*old.LATENT[:,1]+model.out[obs.h,3,None]*a
    mu+=model.inter*old.LATENT[:,0]*old.LATENT[:,1]
    w=np.clip(a/e-(1-a)/(1-e),-10,10)
    g=model.out[obs.h,3,None]+w*(obs.y[:,None]-mu)
    q0=(post*g).sum(axis=1);q1=np.full(len(q0),np.nan);full=np.full(len(q0),np.nan)
    mask=old.LATENT[None,:,0]==obs.l1[obs.r1,None]
    p=np.maximum(post[obs.r1],1e-280)*mask
    q1[obs.r1]=(p*g[obs.r1]).sum(axis=1)/p.sum(axis=1)
    k=((obs.l1[obs.r2]==1)*2+(obs.l2[obs.r2]==1)).astype(int)
    full[obs.r2]=g[obs.r2,k]
    out=q0.copy()
    out[obs.r1]+=(q1-q0)[obs.r1]/rho[obs.h[obs.r1],0]
    out[obs.r2]+=(full-q1)[obs.r2]/rho[obs.h[obs.r2],1]
    return out

def task(job):
    sid,scale,rep=job
    old.PILOT_N=100*scale;old.FOLD_N=100*scale
    s=old.settings()[sid]
    rng=np.random.default_rng(np.random.SeedSequence([20261114,731,sid,scale,rep]))
    pilot=old.generate(s,old.PILOT_N,rng)
    folds=[old.generate(s,old.FOLD_N,rng) for _ in range(2)]
    pr=rng.random((2,len(pilot.h)));ranks=[rng.random((2,len(d.h))) for d in folds]
    pb=old.initial_state(pilot,pr);fb=[old.initial_state(d,r) for d,r in zip(folds,ranks)]
    pc0=old.counts_of(pilot,pb);fc=[old.counts_of(d,st) for d,st in zip(folds,fb)]
    vals=old.RULES@s.effects()/5;rows=[]
    for b0 in (200,400):
        budget=b0*scale
        target,_=old.allocate(pc0,int(round(budget/3)),None,'uniform',old.PILOT_N)
        ps,pc=old.review(pilot,pb,target,pr,True);po=old.observe(pilot,ps)
        des=old.pilot_design(po,old.fit_model(po),target/old.PILOT_N)
        for meth in METHODS:
            target,ok=old.allocate(fc[0]+fc[1],budget-pc,des,meth,2*old.FOLD_N)
            split=[target//2,target-target//2]
            obs=[old.observe(d,old.review(d,st,t,r,True)[0]) for d,st,t,r in zip(folds,fb,split,ranks)]
            models=[old.fit_model(old.nuisance_training(po,obs,f)) for f in (0,1)]
            for scoring in ['original','clip10','regression_only']:
                tau=np.zeros(5)
                for f in (0,1):
                    if scoring=='regression_only': tau+=models[f].out[:,3]/2;continue
                    hs=old.h_scores(obs[f],models[f],split[f]/old.FOLD_N)[0] if scoring=='original' else clipped_scores(obs[f],models[f],split[f]/old.FOLD_N)
                    tau+=np.array([hs[obs[f].h==h].mean() for h in range(5)])/2
                chosen=np.argmax(old.RULES@tau/5)
                rows.append(dict(sid=sid,rep=rep,n=1500*scale,budget=budget,method=meth,scoring=scoring,
                                 regret=vals.max()-vals[chosen],wrong=chosen!=np.argmax(vals),
                                 tau_mse=np.mean((tau-s.effects())**2),max_abs_tau=np.max(abs(tau)),
                                 tau_bias=np.mean(tau-s.effects()),solver_ok=ok))
    return rows

if __name__=='__main__':
    start=time.time();jobs=[(s,k,r) for s in (4,5,6,7,12,13,14,15) for k in (1,4) for r in range(200)]
    with ProcessPoolExecutor(max_workers=6) as p:
        out=[]
        for i,x in enumerate(p.map(task,jobs,chunksize=5)):
            out.extend(x)
            if (i+1)%320==0:print(f'{i+1}/{len(jobs)} {time.time()-start:.1f}s',flush=True)
    dest=ROOT/'results/legacy_stability';dest.mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(dest/'replicates.csv.gz',index=False)
    (dest/'manifest.json').write_text(json.dumps({'replicates_per_setting':200,'settings':16,'rows':len(out),
                'seed':20261114,'seconds':time.time()-start,'scenario_ids':[4,5,6,7,12,13,14,15]},indent=2))
