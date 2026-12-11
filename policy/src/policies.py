"""A common, training-defined class of 22 candidate policies."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Policy:
    name: str
    cutoff: float

    def actions(self,x):
        return (np.asarray(x,float)>self.cutoff).astype(int)


def candidate_policies(training_x):
    cuts=np.unique(np.quantile(training_x,np.arange(1,21)/21.))
    return [Policy('treat_none',np.inf)]+[
        Policy(f'cutoff_{j+1:02d}',float(c)) for j,c in enumerate(cuts)
        ]+[Policy('treat_all',-np.inf)]


def policy_scores(scores,policy,x):
    a=policy.actions(x)
    return np.asarray(scores)[np.arange(len(a)),a]


def policy_value(scores,policy,x,w=None):
    ss=policy_scores(scores,policy,x)
    return float(np.average(ss,weights=w))


def learn_policy(scores,policies,x,w=None):
    values=np.array([policy_value(scores,p,x,w) for p in policies])
    # Stable deterministic tie-breaking, shared by both learning methods.
    j=int(np.argmax(values))
    return policies[j],values


def iid_mean_se(score,w=None):
    score=np.asarray(score,float);n=len(score)
    if w is None:
        return float(score.mean()),float(score.std(ddof=1)/np.sqrt(n))
    w=np.asarray(w,float)
    val=np.average(score,weights=w)
    return float(val),float(np.sqrt(np.sum(np.square(w*(score-val)))/w.sum()**2*n/(n-1)))


def paired_selection(scores,p_partial,p_cc,x,w=None,critical=norm.ppf(.95),se_function=None):
    difference=policy_scores(scores,p_partial,x)-policy_scores(scores,p_cc,x)
    estimate,se=(iid_mean_se(difference,w) if se_function is None else se_function(difference))
    lower=estimate-critical*se
    tie=bool(p_partial.cutoff==p_cc.cutoff)
    select_partial=bool((lower>0) and not tie)
    return {'difference':estimate,'se':se,'lower95':lower,'upper95':estimate+critical*se,
        'tie':tie,'select_partial':select_partial,
        'selected_policy':p_partial if select_partial else p_cc,
        'difference_scores':difference}
