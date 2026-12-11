import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from baseline import *

class Checks(unittest.TestCase):
    def test_oe_hand_calculation(self):
        self.assertAlmostEqual(outcome_error(np.array([[.2,.8]]),np.array([[.25,.75]]),np.array([1]))[0],.35)
    def test_cb_against_pairwise_kernel(self):
        f=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
        K=rbf_kernel(f); counts=np.array([[2,1,0,1],[0,2,1,1.]])
        got=cb_after_add(counts,K)
        for a in (0,1):
            for j in range(4):
                c=counts.copy();c[a,j]+=1
                idx=[np.repeat(np.arange(4),c[t].astype(int)) for t in (0,1)]
                want=K[np.ix_(idx[0],idx[0])].mean()+K[np.ix_(idx[1],idx[1])].mean()-2*K[np.ix_(idx[0],idx[1])].mean()
                self.assertAlmostEqual(got[a,j],want,places=12)
    def test_integer_neyman_marginal_greedy(self):
        cap=np.array([20,30,15]);sd=np.array([1.,2.,.5]);n=30
        k=np.ones(3,int)
        for _ in range(n-3):
            g=np.where(k<cap,cap*sd/np.sqrt(k*(k+1)),-np.inf)
            k[np.argmax(g)]+=1
        np.testing.assert_array_equal(neyman_counts(cap,sd,n),k)
    def test_neyman_caps_and_small_budget(self):
        for n in range(41):
            c=np.array([0,2,8,30]);k=neyman_counts(c,np.array([1,0,1,2]),n)
            self.assertEqual(k.sum(),n);self.assertTrue(np.all(k<=c));self.assertTrue(np.all(k>=0))
    def test_quotas_budget(self):
        s=np.array([[False]*50+[True]*50,[False]*100])
        for b in range(251):
            p,q,cost=quotas(s,np.ones(100,bool),b)
            self.assertLessEqual(cost,b)
            self.assertTrue(np.all(q<=[len(x) for x in p]))
            self.assertLess(b-cost,3)
    def test_ordered_completion(self):
        f=synthetic_factory('boundary',3);r=np.random.default_rng(2);d=generate(f,500,r)
        s=initialize(d,False,r);p,q,c=quotas(s,np.ones(500,bool),100)
        picks=select_uniform(p,q,r);t=complete(s,picks)
        self.assertTrue(np.all(t[1]<=t[0]));self.assertEqual(len(np.unique(picks)),q.sum())
        actual=int((t[0]&~s[0]).sum()+2*(t[1]&~s[1]).sum())
        self.assertEqual(actual,c)
    def test_reconstruction_large_complete(self):
        f=synthetic_factory('boundary',3);d=generate(f,500000,np.random.default_rng(3))
        m=reconstruct(d,np.ones((2,len(d.h)),bool),5)
        np.testing.assert_allclose(m['tau'],f['tau'],atol=.025)
    def test_bounds_sparse(self):
        f=synthetic_factory('uniform',1);d=generate(f,200,np.random.default_rng(4))
        for lam in LAMBDAS:
            m=reconstruct(d,np.zeros((2,200),bool),5,strength=lam)
            self.assertTrue(np.isfinite(m['tau']).all());self.assertTrue((abs(m['tau'])<=1).all())
            self.assertTrue(((m['mu']>=0)&(m['mu']<=1)).all())
    def test_scores_do_not_see_missing_truth(self):
        f=synthetic_factory('boundary',3);r=np.random.default_rng(5);d=generate(f,300,r)
        s=initialize(d,False,r);des=r.random(300)<.25
        m=reconstruct(d,s,5,des)
        a=scores(m,d,s,des,rbf_kernel(f['features']),f['rules'],f['pH'])
        d2=Data(d.h,d.a,d.y,d.l.copy(),d.age)
        d2.l[~s[0]]=3-d2.l[~s[0]]
        d2.l[s[0]&~s[1]]^=1
        m2=reconstruct(d2,s,5,des)
        b=scores(m2,d2,s,des,rbf_kernel(f['features']),f['rules'],f['pH'])
        for key in a: np.testing.assert_allclose(a[key],b[key])
    def test_all_methods_equal_count_cost(self):
        f=synthetic_factory('boundary',3)
        rows=one_experiment(f,1500,225,False,1,0,technical=True)
        costs={x['cost'] for x in rows};self.assertEqual(len(costs),1)
        for reuse in (False,True):
            self.assertEqual(len({x['n_complete'] for x in rows if x['reuse']==reuse}),1)
        self.assertTrue(all(0<=x['regret']<1 for x in rows))

if __name__=='__main__': unittest.main()
