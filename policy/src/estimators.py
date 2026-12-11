"""Observed-data policy scores for two monotonically missing confounders.

All functions in this module receive observed records only. Hidden full-data
variables and known potential-outcome means are kept outside the estimator.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Config:
    folds: int = 3
    treatment_clip: float = .025
    recording_clip: float = .05
    projection_iterations: int = 65
    seed: int = 295
    binary_outcome: bool = False


def check_observed(data, xcols):
    required = list(xcols) + ['A', 'Y', 'L1', 'L2', 'R1', 'R2']
    if not set(required).issubset(data.columns):
        raise ValueError('Missing required observed-data columns.')
    if not np.isfinite(data[list(xcols)+['A','Y']].to_numpy(float)).all():
        raise ValueError('X, treatment, and outcome must be fully observed.')
    r1, r2 = data.R1.to_numpy(float), data.R2.to_numpy(float)
    if np.any(r2 > r1):
        raise ValueError('L2-only records violate monotonicity.')
    if not np.isin(data.A, [0,1]).all() or not np.isin(r1,[0,1]).all() or not np.isin(r2,[0,1]).all():
        raise ValueError('Treatment and recording indicators must be binary.')
    if not np.isfinite(data.loc[r1==1,'L1']).all() or not np.isfinite(data.loc[r2==1,'L2']).all():
        raise ValueError('A recorded confounder cannot be missing.')
    if data.loc[r1==0,'L1'].notna().any() or data.loc[r2==0,'L2'].notna().any():
        raise ValueError('Hidden confounder values must actually be replaced by NaN.')


def weights(data):
    w = data['weight'].to_numpy(float) if 'weight' in data else np.ones(len(data))
    if np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError('Analysis weights must be positive and finite.')
    return w


class SmoothModel:
    """Scaled ridge regression or regularized logistic regression."""
    def __init__(self, classification=False):
        self.classification = classification

    def fit(self, x, y, w=None):
        x, y = np.asarray(x,float), np.asarray(y,float)
        if len(y) < 5:
            raise ValueError('Too few records to fit a nuisance regression.')
        self.scaler = StandardScaler().fit(x)
        xx = self.scaler.transform(x)
        ww = np.ones(len(y)) if w is None else np.asarray(w,float)
        ww = ww / ww.mean()
        self.constant = None
        if np.unique(y).size == 1:
            self.constant = float(y[0])
        elif self.classification:
            self.model = LogisticRegression(C=10., solver='lbfgs', max_iter=1200)
            self.model.fit(xx,y,sample_weight=ww)
        else:
            self.model = Ridge(alpha=1.)
            self.model.fit(xx,y,sample_weight=ww)
        return self

    def predict(self,x):
        x = np.asarray(x,float)
        if self.constant is not None:
            return np.full(len(x),self.constant)
        xx=self.scaler.transform(x)
        return self.model.predict_proba(xx)[:,1] if self.classification else self.model.predict(xx)


def causal_features(data,xcols,action=None):
    x=data[list(xcols)].to_numpy(float)
    l=data[['L1','L2']].to_numpy(float)
    v=np.c_[x,l]
    if action is None:
        return v
    a=np.asarray(action,float)
    if a.ndim == 0:
        a=np.full(len(data),a)
    # The common outcome model includes treatment interactions with all X's.
    return np.c_[v,a,a[:,None]*x]


def z0(data,xcols):
    return data[list(xcols)+['A','Y']].to_numpy(float)


def z1(data,xcols):
    return data[list(xcols)+['A','Y','L1']].to_numpy(float)


def full_data_scores(data,xcols,e_model,mu_model,clip):
    e_raw=e_model.predict(causal_features(data,xcols))
    e=np.clip(e_raw,clip,1-clip)
    m0=mu_model.predict(causal_features(data,xcols,0))
    m1=mu_model.predict(causal_features(data,xcols,1))
    a,y=data.A.to_numpy(float),data.Y.to_numpy(float)
    g0=m0+(1-a)/(1-e)*(y-m0)
    g1=m1+a/e*(y-m1)
    return np.c_[g0,g1],e_raw,e


def project(x,y,w,config):
    models=[]
    for a in range(2):
        model=HistGradientBoostingRegressor(max_iter=config.projection_iterations,
            max_leaf_nodes=7,min_samples_leaf=15,learning_rate=.07,
            l2_regularization=2.,early_stopping=False,random_state=config.seed+a)
        model.fit(x,y[:,a],sample_weight=w/w.mean())
        models.append(model)
    return models


def predict_pair(models,x):
    return np.column_stack([m.predict(x) for m in models])


class SequentialScoreModel:
    def __init__(self,xcols,config=Config()):
        self.xcols=list(xcols)
        self.config=config

    def fit(self,data):
        check_observed(data,self.xcols)
        c=self.config
        b=weights(data)
        r1=data.R1.to_numpy(bool)
        cc=data.R2.to_numpy(bool)
        if cc.sum()<25 or r1.sum()<40:
            raise ValueError('Fewer than 25 complete or 40 stage-one records.')
        self.pi1=SmoothModel(True).fit(z0(data,self.xcols),data.R1,b)
        self.pi2=SmoothModel(True).fit(z1(data.loc[r1],self.xcols),data.loc[r1,'R2'],b[r1])
        p1=np.clip(self.pi1.predict(z0(data,self.xcols)),c.recording_clip,1.)
        p2=np.ones(len(data))
        p2[r1]=np.clip(self.pi2.predict(z1(data.loc[r1],self.xcols)),c.recording_clip,1.)
        rw=b[cc]/(p1[cc]*p2[cc])
        dcc=data.loc[cc]
        self.e=SmoothModel(True).fit(causal_features(dcc,self.xcols),dcc.A,rw)
        self.mu=SmoothModel(c.binary_outcome).fit(causal_features(dcc,self.xcols,dcc.A),dcc.Y,rw)
        g,_,_=full_data_scores(dcc,self.xcols,self.e,self.mu,c.treatment_clip)
        self.q1=project(z1(dcc,self.xcols),g,b[cc],c)
        q1=predict_pair(self.q1,z1(data.loc[r1],self.xcols))
        u=q1.copy()
        # Complete records occupy a subset of the stage-one records.
        cc_in_r1=data.loc[r1,'R2'].to_numpy(bool)
        u[cc_in_r1] += (g-q1[cc_in_r1])/p2[cc,None]
        self.q0=project(z0(data.loc[r1],self.xcols),u,b[r1],c)
        return self

    def predict(self,data):
        check_observed(data,self.xcols)
        c=self.config
        r1=data.R1.to_numpy(bool)
        cc=data.R2.to_numpy(bool)
        p1_raw=self.pi1.predict(z0(data,self.xcols))
        p1=np.clip(p1_raw,c.recording_clip,1.)
        p2=np.ones(len(data)); p2_raw=np.ones(len(data))
        if r1.any():
            p2_raw[r1]=self.pi2.predict(z1(data.loc[r1],self.xcols))
            p2[r1]=np.clip(p2_raw[r1],c.recording_clip,1.)
        q0=predict_pair(self.q0,z0(data,self.xcols))
        seq=q0.copy()
        cc_scores=np.zeros_like(seq)
        q1=np.zeros_like(seq)
        if r1.any():
            q1[r1]=predict_pair(self.q1,z1(data.loc[r1],self.xcols))
            seq[r1]+=(q1[r1]-q0[r1])/p1[r1,None]
        e_raw=np.full(len(data),np.nan); e=np.full(len(data),np.nan)
        if cc.any():
            g,e_raw[cc],e[cc]=full_data_scores(data.loc[cc],self.xcols,self.e,self.mu,c.treatment_clip)
            joint=p1[cc]*p2[cc]
            seq[cc]+=(g-q1[cc])/joint[:,None]
            # This is response-weighted complete-case causal AIPW. It is NOT
            # the paper's CCMAR-coarsened augmented estimator: pi2 may use L1.
            cc_scores[cc]=g/joint[:,None]
        diag=pd.DataFrame({'p1_raw':p1_raw,'p1':p1,'p2_raw':p2_raw,'p2':p2,
            'e_raw':e_raw,'e':e,'joint_response':p1*p2,
            'complete_weight':np.where(cc,1/(p1*p2),0.),
            'R1':r1.astype(int),'R2':cc.astype(int)})
        if not np.isfinite(seq).all() or not np.isfinite(cc_scores).all():
            raise FloatingPointError('Non-finite policy score.')
        return seq,cc_scores,diag


def cross_fitted_scores(data,xcols,config=Config(),groups=None):
    check_observed(data,xcols)
    n=len(data)
    seq=np.empty((n,2)); cc=np.empty((n,2)); diagnostics=[]
    if groups is None:
        splits=KFold(config.folds,shuffle=True,random_state=config.seed).split(data)
    else:
        splits=GroupKFold(config.folds).split(data,groups=groups)
    for fold,(tr,va) in enumerate(splits):
        model=SequentialScoreModel(xcols,config).fit(data.iloc[tr])
        seq[va],cc[va],dd=model.predict(data.iloc[va])
        dd['row_position']=va;dd['fold']=fold
        diagnostics.append(dd)
    diag=pd.concat(diagnostics).sort_values('row_position').reset_index(drop=True)
    return seq,cc,diag


def effective_sample_size(w):
    w=np.asarray(w,float)
    return float(w.sum()**2/np.square(w).sum()) if np.square(w).sum()>0 else 0.
