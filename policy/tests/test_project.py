"""Scientific correctness checks, runnable with Python's standard unittest."""
import unittest
import numpy as np
import pandas as pd
from pathlib import Path
from src.synthetic import SCENARIOS,make_synthetic,oracle_scores
from src.estimators import Config,SequentialScoreModel,full_data_scores,check_observed
from src.policies import Policy,candidate_policies,paired_selection,policy_scores
from src.experiments import population_values
from src.nhanes import STATIN_RE,medications


class ProjectTests(unittest.TestCase):
    def test_recording_and_hidden_values(self):
        d,t=make_synthetic(1000,SCENARIOS[3],12)
        check_observed(d,['X1','X2'])
        self.assertFalse(((d.R1==0)&(d.R2==1)).any())
        leaked=d.copy();leaked['L1']=t['L1']
        with self.assertRaises(ValueError):check_observed(leaked,['X1','X2'])
        invalid=d.copy();invalid['R1']=invalid.R1.astype(float);invalid.loc[0,'R1']=.5
        with self.assertRaises(ValueError):check_observed(invalid,['X1','X2'])

    def test_oracle_value_and_augmentation_identity(self):
        d,t=make_synthetic(120000,SCENARIOS[3],413)
        seq,weighted,coarse,g,q0,q1=oracle_scores(d,t,SCENARIOS[3])
        diff=(d.R2.to_numpy()/t['p1']/t['p2']-d.R1.to_numpy()/t['p1'])[:,None]*(q1-q0)
        np.testing.assert_allclose(coarse-seq,diff,rtol=1e-10,atol=1e-10)
        policies=[Policy('none',np.inf),Policy('all',-np.inf),Policy('cut',.1)]
        target=population_values(policies,SCENARIOS[3])
        for scores in [seq,weighted]:
            for p,truth in zip(policies,target):
                ss=policy_scores(scores,p,d.X1)
                self.assertLess(abs(ss.mean()-truth),5*ss.std(ddof=1)/np.sqrt(len(ss)))

    def test_fully_observed_scores_reduce_to_causal_aipw(self):
        d,t=make_synthetic(600,SCENARIOS[0],233)
        d['L1']=t['L1'];d['L2']=t['L2'];d['R1']=1;d['R2']=1
        model=SequentialScoreModel(['X1','X2'],Config(projection_iterations=10)).fit(d)
        seq,cc,_=model.predict(d)
        g,_,_=full_data_scores(d,['X1','X2'],model.e,model.mu,.025)
        np.testing.assert_allclose(seq,g,rtol=1e-9,atol=1e-9)
        np.testing.assert_allclose(cc,g,rtol=1e-9,atol=1e-9)

    def test_exact_tie_and_common_candidates(self):
        x=np.linspace(-1,1,100)
        policies=candidate_policies(x)
        self.assertEqual(len(policies),22)
        scores=np.c_[x,x+1]
        decision=paired_selection(scores,policies[4],policies[4],x)
        self.assertEqual(decision['difference'],0.)
        self.assertEqual(decision['se'],0.)
        self.assertFalse(decision['select_partial'])

    def test_oracle_columns_are_not_features(self):
        d,t=make_synthetic(500,SCENARIOS[0],22)
        model=SequentialScoreModel(['X1','X2'],Config(projection_iterations=10)).fit(d)
        expected=model.predict(d)[0]
        d['truth_mu0']=np.arange(len(d))*1000
        d['hidden_L2']=t['L2']
        np.testing.assert_array_equal(expected,model.predict(d)[0])

    def test_statin_matching_does_not_match_nystatin(self):
        self.assertFalse(bool(STATIN_RE.search('NYSTATIN')))
        self.assertTrue(bool(STATIN_RE.search('EZETIMIBE; SIMVASTATIN')))
        self.assertTrue(bool(STATIN_RE.search('ATORVASTATIN CALCIUM')))

    def test_unknown_medications_and_early_variable_names(self):
        d=pd.DataFrame({'SEQN':[1,2,2,3,4],'RXD030':[2,1,1,1,1],
            'RXD240B':['','NYSTATIN','99999','SIMVASTATIN','AMOXICILLIN']})
        a=medications(d)
        self.assertEqual(a.loc[1],0.)
        self.assertTrue(pd.isna(a.loc[2]))
        self.assertEqual(a.loc[3],1.)
        self.assertEqual(a.loc[4],0.)

    def test_prepared_nhanes_ids_outcomes_and_weights(self):
        path=Path(__file__).resolve().parents[1]/'data/processed/nhanes_observed_cohort.csv'
        if not path.exists():self.skipTest('Public data have not been prepared yet.')
        d=pd.read_csv(path)
        self.assertTrue(d.SEQN.is_unique)
        self.assertTrue(d.weight.gt(0).all())
        self.assertTrue(d.A.isin([0,1]).all())
        self.assertTrue(d.Y.isin([0,1]).all())
        self.assertTrue(d.RIDAGEYR.between(40,79).all())
        check_observed(d,['X1','X2'])
        death=d.MORTSTAT.eq(1)&d.PERMTH_EXM.le(120)
        self.assertTrue(d.loc[death,'Y'].eq(0).all())
        self.assertTrue(d.loc[d.PERMTH_EXM.gt(120),'Y'].eq(1).all())


if __name__=='__main__':unittest.main(verbosity=2)
