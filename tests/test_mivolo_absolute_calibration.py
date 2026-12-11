import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mivolo_absolute_calibration_support import (absolute_fit,intervals,interval_diagnostics,
                                               check_rows,audit_ids)


class AbsoluteCalibrationTests(unittest.TestCase):
    def test_exact_finite_sample_ranks_no_interpolation(self):
        age=np.zeros(90);point=np.arange(90.)
        a=absolute_fit(age,point,'0.8');b=absolute_fit(age,point,'0.9')
        self.assertEqual((a['order_statistic_rank_1_based'],a['radius_years']),(73,72.))
        self.assertEqual((b['order_statistic_rank_1_based'],b['radius_years']),(82,81.))

    def test_support_intersection_preserves_coverage_and_q(self):
        ages=np.array([0.,120.,30.]);point=np.array([2.,118.,31.]);q=5.
        raw=interval_diagnostics(ages,point,q,False);bounded=interval_diagnostics(ages,point,q,True)
        self.assertEqual(raw['covered_count'],bounded['covered_count'])
        self.assertLess(bounded['mean_width_years'],raw['mean_width_years'])
        self.assertEqual(q,5.)

    def test_empty_support_not_manufactured_singleton(self):
        lo,hi,empty=intervals(np.array([-10.,130.]),1.)
        self.assertTrue(empty.all());self.assertTrue((lo>hi).all())
        result=interval_diagnostics(np.array([0.,120.]),np.array([-10.,130.]),1.)
        self.assertEqual(result['coverage'],0.)
        self.assertEqual(result['mean_width_years'],0.)
        self.assertEqual(result['nonempty_only_width'],None)

    def test_tied_zero_radius_valid_and_nested(self):
        fit=absolute_fit(np.ones(90)*20,np.ones(90)*20,'0.9')
        self.assertEqual(fit['radius_years'],0.)
        result=interval_diagnostics(np.array([20.]),np.array([20.]),0.)
        self.assertEqual(result['coverage'],1.);self.assertEqual(result['empty_count'],0)
        for bounded in [True,False]:
            a=intervals(np.array([0.,20.,120.]),2.,bounded)
            b=intervals(np.array([0.,20.,120.]),4.,bounded)
            self.assertTrue((a[0]>=b[0]).all() and (a[1]<=b[1]).all())

    def test_invalid_finite_sample_inputs_stop(self):
        for ages,points,c in [([1.],[2.],'.9'),([1.],[float('nan')],'.8'),([1.],[2.],'1')]:
            with self.assertRaises(ValueError):absolute_fit(ages,points,c)
        with self.assertRaises(ValueError):intervals(np.array([1.]),-1.)

    def test_calibration_uniqueness_paths_and_support(self):
        rows=[dict(subject_id=f'p{i}',filename=f'{i}.jpg',sha256=f'{i:064x}',age='20') for i in range(90)]
        check_rows(rows)
        rows[0]['filename']='../bad.jpg'
        with self.assertRaises(ValueError):check_rows(rows)
        rows[0]['filename']='0.jpg';rows[1]['subject_id']='p0'
        with self.assertRaises(ValueError):check_rows(rows)
        rows[1]['subject_id']='p1';rows[0]['age']='nan'
        with self.assertRaises(ValueError):check_rows(rows)

    def test_identity_audit_detects_alias_case_and_overlap(self):
        self.assertEqual(audit_ids(['a'],['b'],['c'],(1,1,1))['parsed_identity_overlap'],0)
        with self.assertRaises(ValueError):audit_ids(['A'],['b'],[' a '],(1,1,1))
        with self.assertRaises(ValueError):audit_ids(['a','A'],['b'],['c'],(2,1,1))


if __name__=='__main__':unittest.main()
