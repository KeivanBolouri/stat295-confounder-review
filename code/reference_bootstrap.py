"""Unstratified PSU-cluster bootstrap of an empirical reference, not survey CIs."""
import json
import numpy as np
from study import ROOT,load_real,reconstruct,Data,NAMES

def main():
    f,d=load_real();z=np.load(ROOT/'data/nhanes_analysis.npz');g=z['psu'];G=np.unique(g)
    rng=np.random.default_rng(20261114+913);rows=[]
    groups=[np.flatnonzero(g==j) for j in G]
    for r in range(300):
        ix=np.concatenate([groups[j] for j in rng.choice(len(G),len(G),replace=True)])
        b=Data(d.h[ix],d.a[ix],d.y[ix],d.l[ix],d.age[ix])
        fit=reconstruct(b,np.ones((2,len(ix)),bool),len(f['pH']),strength=2.)
        ph=np.bincount(b.h,minlength=len(f['pH']))/len(ix)
        tau=np.array([np.average(fit['tau'][f['age']==j],weights=ph[f['age']==j]) for j in range(5)])
        val=f['rules']@(ph*fit['tau']);rows.append((tau,int(np.argmax(val))))
    arr=np.array([x[0] for x in rows]);win=np.bincount([x[1] for x in rows],minlength=6)
    result={'replicates':300,'psus':len(G),'method':'unstratified empirical PSU-cluster bootstrap; not complex-survey population inference',
            'age_effect_percentile_intervals':np.quantile(arr,[.025,.5,.975],axis=0).T.tolist(),
            'rule_frequencies':dict(zip(NAMES,(win/300).tolist()))}
    (ROOT/'results/reference_bootstrap.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
