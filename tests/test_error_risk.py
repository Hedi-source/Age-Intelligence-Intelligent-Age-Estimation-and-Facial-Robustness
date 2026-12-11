import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from error_risk_support import (folds, fit, predict, identity_weights, acceptance_weights,
    conformal_q, interval_summary, spearman, curve, tune)


class ErrorRiskTests(unittest.TestCase):
    def test_identity_partitions_reproducible_and_disjoint(self):
        ids = np.repeat([f'p{i}' for i in range(115)], 3)
        split = folds(ids, 5)
        self.assertEqual(split, folds(ids, 5))
        self.assertEqual(len(set(sum(split, []))), 115)
        self.assertEqual([len(x) for x in split], [23]*5)

    def test_identity_weighted_fit_does_not_reward_duplicate_person(self):
        ids = np.array(['a']*10+['b']); x = np.zeros((11,8)); y = np.array([1.]*10+[9.])
        model = fit(x,y,ids,'constant')
        np.testing.assert_allclose(predict(model,x), 5.)
        self.assertAlmostEqual(identity_weights(ids).sum(), 2.)

    def test_scaling_is_training_only_and_prediction_positive(self):
        x = np.arange(80.).reshape(10,8); y = np.arange(10.)
        model = fit(x,y,np.arange(10),'age',1.)
        frozen = dict(model)
        p = predict(model,np.full((2,8),-1e6))
        self.assertEqual(model,frozen);self.assertTrue((p>=.25).all())
        np.testing.assert_allclose(model['mean'], x[:,:2].mean(axis=0))

    def test_ties_are_random_acceptance_in_expectation(self):
        risk=np.ones(4); error=np.array([1.,2.,3.,10.])
        np.testing.assert_allclose(acceptance_weights(risk,.25), .25)
        np.testing.assert_allclose(curve(error,risk,np.zeros(4)), error.mean())

    def test_conformal_rank_support_and_small_sample(self):
        q,r=conformal_q(np.arange(1.,20.),.9)
        self.assertEqual((q,r),(18.,18))
        self.assertEqual(conformal_q(np.arange(1.,20.),.8),(16.,16))
        self.assertTrue(np.isinf(conformal_q(np.array([1.]),.9)[0]))
        m=interval_summary(np.array([0.,120.]),np.array([2.,118.]),np.array([5.,5.]))
        self.assertEqual(m['raw']['coverage'],m['bounded_0_120']['coverage'])
        self.assertLess(m['bounded_0_120']['mean_width'],m['raw']['mean_width'])

    def test_tuning_and_spearman(self):
        x=np.zeros((24,8)); x[:,0]=np.linspace(0,1,24); y=2+5*x[:,0]
        model, scores=tune(x,y,np.repeat(np.arange(8),3),['age'])
        self.assertEqual(len(scores),4)
        self.assertGreater(spearman(y,predict(model,x)),.9)
        self.assertIsNone(spearman(np.ones(3),np.arange(3)))

    def test_outer_calibration_and_inner_roles_are_disjoint(self):
        ids=np.repeat([f'p{i}' for i in range(115)],3)
        seen=[]
        for f,held in enumerate(folds(ids,5)):
            remaining=np.array(sorted(set(ids)-set(held)))
            np.random.default_rng(20261201+f).shuffle(remaining)
            cal=set(remaining[:19]);train=set(remaining[19:]);test=set(held)
            self.assertEqual((len(train),len(cal),len(test)),(73,19,23))
            self.assertFalse((train & cal) or (train & test) or (cal & test))
            inner=folds(ids[np.isin(ids,list(train))],4,20261301+f)
            self.assertEqual(set(sum(inner,[])),train)
            self.assertFalse(set(sum(inner,[])) & (cal|test))
            seen.extend(held)
        self.assertEqual(len(seen),len(set(seen)))

    def test_outer_targets_cannot_change_training_selection(self):
        rng=np.random.default_rng(3); x=rng.normal(size=(36,8)); y=abs(x[:,0])+1
        ids=np.repeat(np.arange(12),3);proper=ids<8
        model,scores=tune(x[proper],y[proper],ids[proper],['quality','age_quality'])
        y[~proper]=1e8
        second,other=tune(x[proper],y[proper],ids[proper],['quality','age_quality'])
        self.assertEqual(model,second);self.assertEqual(scores,other)


if __name__=='__main__':unittest.main()
