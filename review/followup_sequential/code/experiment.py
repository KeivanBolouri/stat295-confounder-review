"""Fresh paired benchmark of a frozen sequential-acquisition candidate."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json,time
import numpy as np
import pandas as pd
import baseline as b
from algorithm import Config,visible,sequential_review

ROOT=Path(__file__).resolve().parents[1]
METHODS=b.METHODS+['if_all_available','sequential_if','sequential_if_original','sequential_gap',
                   'sequential_contrast','oracle_gap_diagnostic']
SEED=2026111507
TECHNICAL_SEED=2026111506

def settings(kind):
    if kind=='primary':
        return [dict(x,kind=kind,sid=i) for i,x in enumerate(b.make_settings('synthetic'))]
    if kind=='stress':
        out=[]
        for n in [1500,6000]:
            for frac in [.15,.60]:
                for conf in ['uniform','boundary']:
                    for winner in [1,3]:
                        out.append(dict(kind=kind,n=n,frac=frac,native=False,conf=conf,
                                        winner=winner,margin=.01,heterogeneous=True))
        for n in [1500,6000]:
            for frac in [.15,.60]:
                out.append(dict(kind=kind,n=n,frac=frac,native=False,conf='uniform',
                                winner=1,margin=0.,null=True))
        return [dict(x,sid=1000+i) for i,x in enumerate(out)]
    if kind=='plasmode':
        return [dict(x,kind=kind,sid=2000+i) for i,x in enumerate(b.make_settings(kind))]
    return [dict(x,kind=kind,sid=3000+i) for i,x in enumerate(b.make_settings('observed'))]

def create_data(setting,rng):
    kind=setting['kind']
    if kind in ['primary','stress']:
        f=b.synthetic_factory(setting['conf'],setting['winner'],setting.get('margin',.04))
        if setting.get('null'): f['tau']=np.zeros_like(f['tau'])
        if not setting.get('heterogeneous'):
            return f,b.generate(f,setting['n'],rng)
        # Held-out stress: treatment effects also depend on the confounders,
        # centered to preserve the stated mean age effects and optimal rule.
        H=len(f['pH']);n=setting['n']
        hl=rng.choice(H*4,n,p=(f['pH'][:,None]*f['pL']).ravel())
        h,l=hl//4,hl%4;a=rng.binomial(1,f['prop'][h,l])
        shift=.025*(2*b.LAT[:,0]-1)+.015*(2*b.LAT[:,1]-1)
        shift=shift[None,:]-(f['pL']*shift).sum(axis=1)[:,None]
        mu=f['mu0'][h,l]+a*(f['tau'][h]+shift[h,l])
        assert np.all((mu>=0)&(mu<=1))
        return f,b.Data(h,a,rng.binomial(1,mu),l,f['age'][h])
    f,d=b.load_real()
    if kind=='plasmode':return f,b.generate(f,setting['n'],rng)
    fit=b.reconstruct(d,np.ones((2,len(d.h)),bool),len(f['pH']),strength=2.)
    f['tau']=fit['tau']
    return f,d

def one(setting,rep,seed,config):
    started=time.perf_counter()
    rng=np.random.default_rng(np.random.SeedSequence([seed,setting['sid'],rep]))
    f,d=create_data(setting,rng);H=len(f['pH']);n=len(d.h)
    state=b.initialize(d,setting['native'],rng)
    design=np.zeros(n,bool);design[rng.choice(n,n//4,replace=False)]=True
    budget=setting.get('budget',int(round(n*setting.get('frac',0))))
    pp,pq,pcost=b.quotas(state,design,budget//3)
    base=b.complete(state,b.select_uniform(pp,pq,rng))
    pools,quota,mcost=b.quotas(base,~design,budget-pcost)
    observed=visible(d,base);kernel=b.rbf_kernel(f['features'])
    pilot=b.reconstruct(observed,base,H,design,2.)
    priorities=b.scores(pilot,observed,base,design,kernel,f['rules'],f['pH'])
    available=b.reconstruct(observed,base,H,strength=2.)
    all_scores=b.scores(available,observed,base,np.ones(n,bool),kernel,f['rules'],f['pH'])
    # Diagnostic receives oracle policy gaps only; all other scoring and all
    # final estimators remain fitted. This is excluded from the competitor family.
    truevalue=f['rules']@(f['pH']*f['tau'])
    truebest=int(np.argmax(truevalue));truegap=np.maximum(truevalue[truebest]-truevalue,.005)
    impact=np.max(abs(f['rules'][truebest,None]-f['rules'])/truegap[:,None],axis=0)
    oracle=dict(priorities,gap_neyman=priorities['if_neyman']*impact[d.h])
    rows=[];traces=[]
    for mi,method in enumerate(METHODS):
        mrng=np.random.default_rng(np.random.SeedSequence([seed,setting['sid'],rep,mi+11]))
        clock=time.perf_counter()
        if method.startswith('sequential_'):
            final,trace=sequential_review(d,base,pools,quota,f['rules'],f['pH'],mrng,method,config)
            for v in trace:traces.append(dict(kind=setting['kind'],sid=setting['sid'],rep=rep,
                                              method=method,**v))
            n_waves=len(trace);review_cost=sum(v['cost'] for v in trace)
            assert review_cost==mcost
        else:
            name=method;score=priorities
            if method=='if_all_available':name='if_neyman';score=all_scores
            elif method=='oracle_gap_diagnostic':name='gap_neyman';score=oracle
            picked=b.select_method(name,observed,base,pools,quota,score,mrng,H)
            final=b.complete(base,picked);n_waves=1
        acquisition_seconds=time.perf_counter()-clock
        cost=int((final[0]&~state[0]).sum()+2*(final[1]&~state[1]).sum())
        assert cost==pcost+mcost<=budget and np.all(final[1]<=final[0])
        seen=visible(d,final)
        for strength in [.5,2.,8.]:
            fit=b.reconstruct(seen,final,H,strength=strength)
            values=f['rules']@(f['pH']*fit['tau']);chosen=int(values.argmax())
            regret=float(truevalue.max()-truevalue[chosen])
            assert np.isfinite(regret) and regret>=-1e-12
            rows.append(dict(kind=setting['kind'],sid=setting['sid'],rep=rep,n=n,
                budget=budget,native=setting['native'],conf=setting['conf'],
                winner=setting['winner'],method=method,strength=strength,
                regret=regret,wrong=bool(regret>1e-12),chosen=chosen,best=truebest,
                tau_mse=float(f['pH']@((fit['tau']-f['tau'])**2)),
                n_complete=int(final[1].sum()),cost=cost,pilot_cost=pcost,waves=n_waves,
                acquisition_seconds=acquisition_seconds,
                pilot_correct=bool(np.argmax(f['rules']@(f['pH']*pilot['tau']))==truebest)))
    assert len({v['cost'] for v in rows})==1
    assert len({v['n_complete'] for v in rows})==1
    return rows,traces,time.perf_counter()-started

def worker(args):
    return one(*args)

def run(args):
    config=Config();cfg=settings(args.kind)
    seed=TECHNICAL_SEED if args.technical else args.seed
    if args.technical:
        cfg=[cfg[0],cfg[-1]] if len(cfg)>1 else cfg
    destination=ROOT/'results'/('technical_'+args.kind if args.technical else args.kind)
    if destination.exists() and (destination/'replicates.csv.gz').exists():
        raise FileExistsError('Existing run is protected; use a separate output package or remove it explicitly.')
    destination.mkdir(parents=True,exist_ok=True)
    jobs=[(c,r,seed,config) for c in cfg for r in range(args.reps)]
    start=time.time();rows=[];traces=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,(r,t,elapsed) in enumerate(pool.map(worker,jobs,chunksize=1)):
            rows.extend(r);traces.extend(t)
            if (i+1)%max(1,len(jobs)//10)==0:
                print(json.dumps(dict(completed=i+1,total=len(jobs),seconds=round(time.time()-start,1))),flush=True)
    pd.DataFrame(rows).to_csv(destination/'replicates.csv.gz',index=False)
    pd.DataFrame(traces).to_csv(destination/'trace.csv.gz',index=False)
    manifest=dict(kind=args.kind,reps=args.reps,settings=len(cfg),datasets=len(jobs),
        method_rows=len(rows),methods=METHODS,seed=seed,technical=args.technical,
        config=config.__dict__,elapsed_seconds=time.time()-start,
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT/'code').glob('*.py')})
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (destination/'settings.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps(manifest),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['primary','stress','plasmode','observed'],default='primary')
    p.add_argument('--reps',type=int,default=100);p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--seed',type=int,default=SEED);p.add_argument('--technical',action='store_true')
    run(p.parse_args())
