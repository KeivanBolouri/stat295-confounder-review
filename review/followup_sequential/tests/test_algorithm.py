import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import baseline as b
from algorithm import *
from experiment import one,settings,TECHNICAL_SEED

class Checks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(18)
        f=b.synthetic_factory('boundary',3)
        d=b.generate(f,400,rng);state=b.initialize(d,False,rng)
        return f,d,state

    def test_hidden_values_are_removed(self):
        f,d,state=self.fixture();changed=b.Data(d.h,d.a,d.y,d.l.copy(),d.age)
        changed.l[~state[0]]=3-changed.l[~state[0]]
        changed.l[state[0]&~state[1]]^=1
        np.testing.assert_array_equal(visible(d,state).l,visible(changed,state).l)
        x=Counts(visible(d,state),state,5);y=Counts(visible(changed,state),state,5)
        for key in ['phay','n1','s1','n2','s2']:
            np.testing.assert_array_equal(getattr(x,key),getattr(y,key))
        c1,_=contrast_priority(x,f['rules'],f['pH'],np.random.default_rng(23),Config(draws=64))
        c2,_=contrast_priority(y,f['rules'],f['pH'],np.random.default_rng(23),Config(draws=64))
        np.testing.assert_array_equal(c1,c2)

    def test_count_fit_matches_original_estimator(self):
        f,d,state=self.fixture();v=visible(d,state)
        for strength in [.5,2.,8.]:
            a=Counts(v,state,5).fit(strength);expected=b.reconstruct(d,state,5,strength=strength)
            for key in ['joint','mu','pL','tau','prop']:
                np.testing.assert_allclose(a[key],expected[key],atol=1e-14)

    def test_incremental_reveals_equal_full_recount(self):
        f,d,state=self.fixture();old=state.copy()
        ix=np.flatnonzero(~state[1])[:37];state[:,ix]=True
        counts=Counts(visible(d,old),old,5)
        counts.add_paid_reveals(visible(d,state),old,ix)
        expected=Counts(visible(d,state),state,5)
        for key in ['phay','n1','s1','n2','s2']:
            np.testing.assert_array_equal(getattr(counts,key),getattr(expected,key))

    def test_total_variance_identity(self):
        rng=np.random.default_rng(8);values=rng.normal(size=(83,5))
        probability=rng.dirichlet(np.ones(4),size=(83,7))
        j,k,reduction=explained_contrast_variance(values,probability)
        for pair in range(len(j)):
            delta=values[:,j[pair]]-values[:,k[pair]]
            for action in range(7):
                p=probability[:,action];mass=p.mean(axis=0)
                means=(delta[:,None]*p).mean(axis=0)/mass
                second=(delta[:,None]**2*p).mean(axis=0)/mass
                want=delta.var()-np.sum(mass*(second-means**2))
                self.assertAlmostEqual(reduction[pair,action],want,places=12)
                self.assertGreaterEqual(reduction[pair,action],0)

    def test_reveal_likelihoods_and_partial_conditioning(self):
        f,d,state=self.fixture();counts=Counts(visible(d,state),state,5)
        values,likelihood=ensemble(counts,f['rules'],f['pH'],np.random.default_rng(9),Config(draws=64))
        self.assertEqual(values.shape,(64,6));self.assertEqual(likelihood.shape,(64,60,4))
        np.testing.assert_allclose(likelihood.sum(axis=-1),1,atol=1e-14)
        self.assertTrue(np.all(likelihood[:,20:,2:]==0))
        self.assertTrue(np.isfinite(values).all())

    def test_if_type_scores_match_original_record_scores(self):
        f,d,state=self.fixture();v=visible(d,state)
        model=b.reconstruct(v,state,5)
        old=b.scores(model,v,state,np.ones(len(d.h),bool),b.rbf_kernel(f['features']),f['rules'],f['pH'])
        score=if_priority(Counts(v,state,5).fit())
        c=(d.h*2+d.a)*2+d.y
        for i in np.flatnonzero(~state[1]):
            t=int(c[i]) if not state[0,i] else int(20+c[i]*2+b.LAT[v.l[i],0])
            self.assertAlmostEqual(old['if_neyman'][i],score[t],places=12)

    def test_budget_nesting_and_multiple_updates(self):
        cfg=dict(settings('primary')[0],n=500,frac=.6,native=False)
        rows,trace,_=one(cfg,0,TECHNICAL_SEED,Config(draws=64,batch=16))
        self.assertEqual(len({r['cost'] for r in rows}),1)
        self.assertEqual(len({r['n_complete'] for r in rows}),1)
        self.assertTrue(all(r['cost']<=r['budget'] for r in rows))
        self.assertTrue(all(np.isfinite(r['regret']) and r['regret']>=0 for r in rows))
        self.assertTrue(max(t['wave'] for t in trace if t['method']=='sequential_contrast')>1)
        self.assertEqual(len(rows),36)

    def test_replay_is_deterministic(self):
        cfg=dict(settings('primary')[0],n=200,frac=.15)
        a=one(cfg,1,TECHNICAL_SEED,Config(draws=32,batch=16))
        c=one(cfg,1,TECHNICAL_SEED,Config(draws=32,batch=16))
        for x,y in zip(a[0],c[0]):
            for key in ['method','regret','chosen','cost','n_complete','waves']:
                self.assertEqual(x[key],y[key])

if __name__=='__main__':
    unittest.main()
