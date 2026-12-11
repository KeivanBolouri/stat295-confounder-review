"""Audit and calibrate an empirical NHANES illustration; no clinical causal claim."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from study import ROOT,LAT,RULES,reconstruct,Data

def prepare(source):
    d=pd.read_csv(source)
    # Pandas' XPORT converter maps IBM all-zero bytes to 2**(-260).
    # Both are well below the prespecified PIR<1.3 indicator; normalize for audit.
    tiny=(d.INDFMPIR>0)&(d.INDFMPIR<1e-70)
    d.loc[tiny,'INDFMPIR']=0.
    age=np.select([d.RIDAGEYR<50,d.RIDAGEYR<55,d.RIDAGEYR<60,d.RIDAGEYR<65],[0,1,2,3],default=4)
    male=(d.RIAGENDR==1).astype(int).to_numpy()
    diab=d.diabetes.astype(int).to_numpy(); cvd=d.cvd.astype(int).to_numpy()
    h=(((age*2+male)*2+diab)*2+cvd).astype(int)
    l1=(d.BMXBMI>=30).astype(int).to_numpy()
    l2=(d.INDFMPIR<1.3).astype(int).to_numpy()
    l=2*l1+l2; a=d.A.astype(int).to_numpy(); y=d.Y.astype(int).to_numpy()
    H=40
    hc=np.arange(H)
    ag=hc//8; sex=(hc//4)%2; di=(hc//2)%2; cv=hc%2
    pH=np.bincount(h,minlength=H)/len(h)
    counts=np.bincount(h*4+l,minlength=H*4).reshape(H,4)
    pL=(counts+.5)/(counts.sum(axis=1,keepdims=True)+2)
    # Real treatment and real survival outcome calibrate finite-dimensional models.
    def design(h,l,a=None):
        hc=np.asarray(h); ag=hc//8
        mat=np.column_stack([np.eye(5)[ag,1:],(hc//4)%2,(hc//2)%2,hc%2,LAT[l]])
        if a is not None: mat=np.column_stack([mat,a,np.eye(5)[ag,1:]*a[:,None]])
        return mat
    ep=LogisticRegression(C=1.,max_iter=1000).fit(design(h,l),a)
    ym=LogisticRegression(C=1.,max_iter=1000).fit(design(h,l,a),y)
    hh=np.repeat(hc,4); ll=np.tile(np.arange(4),H)
    raw_e=ep.predict_proba(design(hh,ll))[:,1].reshape(H,4)
    raw_mu=ym.predict_proba(design(hh,ll,np.zeros(H*4,int)))[:,1].reshape(H,4)
    prop=np.clip(raw_e,.10,.90)
    mu0=np.clip(raw_mu,.10,.86)
    tau_age=np.array([-.10,-.05,.04,.07,.10])
    tau=tau_age[ag]
    features=np.column_stack([np.repeat(ag/4,4),np.repeat(sex,4),np.repeat(di,4),
                              np.repeat(cv,4),np.tile(2*LAT-1,(H,1))])
    rules=RULES[:,ag]
    np.savez_compressed(ROOT/'data/nhanes_analysis.npz',pH=pH,pL=pL,prop=prop,
                        mu0=mu0,tau=tau,age=ag,rules=rules,features=features,
                        h=h,l=l,a=a,y=y,psu=pd.factorize(d.psu)[0])
    # Minimal derived dataset, no subject identifier. A/Y are observed here.
    pd.DataFrame({'age_group':age,'male':male,'diabetes':diab,'cvd':cvd,
                  'obesity':l1,'low_pir':l2,'statin':a,'survival10':y,
                  'psu':pd.factorize(d.psu)[0]}).to_csv(ROOT/'data/nhanes_derived.csv.gz',index=False)
    full=reconstruct(Data(h,a,y,l,age),np.ones((2,len(h)),bool),H,strength=2.)
    meta={'n':len(d),'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
          'cycles':[1999,2001,2003,2005,2007],'ages':'40-79',
          'observed_treated':int(a.sum()),'observed_survivors10':int(y.sum()),
          'psus':int(pd.Series(d.psu).nunique()),'zero_xport_normalized':int(tiny.sum()),
          'obesity_prevalence':float(l1.mean()),'low_pir_prevalence':float(l2.mean()),
          'target':'unweighted empirical eligible complete-covariate cohort, not US population',
          'mu0_clip':[.10,.86],'propensity_clip':[.10,.90],
          'propensity_fraction_clipped':float(((raw_e<.1)|(raw_e>.9)).mean()),
          'mu0_fraction_clipped':float(((raw_mu<.1)|(raw_mu>.86)).mean()),
          'plasmode_effects':tau_age.tolist(),
          'full_reference_effect_by_age':[float(np.average(full['tau'][ag==j],weights=pH[ag==j])) for j in range(5)],
          'full_reference_values':(rules@(pH*full['tau'])).tolist(),
          'full_reference_best':int(np.argmax(rules@(pH*full['tau']))),
          'full_reference_diagnostics':full['diagnostics'],
          'calibration_treatment_coef':ep.coef_.tolist(),'calibration_treatment_intercept':ep.intercept_.tolist(),
          'calibration_outcome_coef':ym.coef_.tolist(),'calibration_outcome_intercept':ym.intercept_.tolist()}
    (ROOT/'data/nhanes_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))

if __name__=='__main__': prepare(sys.argv[1])
