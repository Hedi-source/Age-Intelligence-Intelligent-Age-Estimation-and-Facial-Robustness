import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from age_intelligence.evaluation.final_reporting_analysis import consistency_analysis,example_selection,keyed_rank


def row(name,person,age,point,status='prediction_ready'):
    return dict(filename=name,subject_id=person,age=age,point_age=point,status=status)


class FinalReportingTests(unittest.TestCase):
    def test_correct_ageing_not_penalized_and_bias_not_mistaken_for_accuracy(self):
        rows=[row('a','p',30,37),row('b','p',40,47)]
        result=consistency_analysis(rows,bootstrap=0)
        self.assertEqual(result['age_gap_groups']['all_pairs']['identity_macro']['mean'],0.)
        self.assertEqual(result['residual_std_identity_macro']['mean'],0.)
        constant=consistency_analysis([row('a','p',30,35),row('b','p',40,35)],bootstrap=0)
        self.assertEqual(constant['age_gap_groups']['all_pairs']['identity_macro']['mean'],10.)

    def test_equal_recorded_age_and_gap_boundaries(self):
        rows=[row('a','p',20,18),row('b','p',20,24),row('c','p',22,22),row('d','p',25,25),row('e','p',31,31)]
        result=consistency_analysis(rows,bootstrap=0)
        self.assertEqual(result['age_gap_groups']['same_recorded_age']['successful_pairs'],1)
        self.assertEqual(result['age_gap_groups']['same_recorded_age']['pair_weighted_mean'],6.)
        self.assertEqual(result['age_gap_groups']['over_0_to_2']['successful_pairs'],2)
        self.assertEqual(result['age_gap_groups']['over_2_to_5']['successful_pairs'],3)
        self.assertEqual(result['successful_pairs'],10)

    def test_identity_macro_not_pair_weighting_and_failures_visible(self):
        rows=[row('a','p1',20,20),row('b','p1',20,22),row('c','p1',20,24),
              row('d','p2',30,30),row('e','p2',30,40),row('f','p3',50,None,'no_face_detected')]
        result=consistency_analysis(rows,bootstrap=20)
        group=result['age_gap_groups']['all_pairs']
        self.assertAlmostEqual(group['identity_macro']['mean'],(8/3+10)/2)
        self.assertAlmostEqual(group['pair_weighted_mean'],18/4)
        self.assertEqual(result['identities_not_evaluable'],1)
        self.assertEqual(result['identities_with_at_least_two_predictions'],2)
        self.assertFalse(result['independent_pair_count_claim'])
        failed=consistency_analysis([row('a','p',20,20),row('b','p',21,None,'prediction_failed')],bootstrap=0)
        self.assertEqual(failed['possible_input_pairs'],1);self.assertEqual(failed['successful_pairs'],0)

    def test_synthetic_bootstrap_and_order_reproducibility(self):
        rows=[row(str(i*2+j),str(i),20+j,20+j+i*j) for i in range(5) for j in range(2)]
        self.assertEqual(consistency_analysis(rows,50),consistency_analysis(list(reversed(rows)),50))

    def test_examples_fixed_hash_not_best_worst_and_shortfalls(self):
        rows=[row(f'{i}.jpg',f'p{i}',20.,20.+i*.1) for i in range(10)]
        result=example_selection(rows);expected=sorted(rows,key=lambda r:keyed_rank('small_age_error',r))[:3]
        self.assertEqual([r['filename'] for r in result['categories']['small_age_error']['records']],[r['filename'] for r in expected])
        self.assertEqual(result['categories']['large_age_error']['selected_count'],0)
        self.assertEqual(result['categories']['large_age_error']['shortfall'],3)
        self.assertEqual(result,example_selection(list(reversed(rows))))

    def test_examples_categories_distinct_and_not_uncertainty_claims(self):
        rows=[row('a','p1',39.,41.),row('b','p2',20.,40.),row('c','p3',20.,None,'no_face_detected'),
              row('d','p4',30.,None,'prediction_failed')]
        cats=example_selection(rows)['categories']
        self.assertEqual(cats['age_group_mismatch']['eligible_count'],2)
        self.assertEqual(cats['small_age_error']['eligible_count'],1)
        self.assertEqual(cats['large_age_error']['eligible_count'],1)
        self.assertEqual(cats['interval_90_miss']['eligible_count'],1)
        self.assertEqual(cats['no_face_detected']['eligible_count'],1)
        self.assertEqual(cats['prediction_failed']['eligible_count'],1)
        self.assertEqual(cats['interval_90_miss']['records'][0]['interval_membership'],{'80':False,'90':False})
        self.assertEqual(cats['small_age_error']['records'][0]['interval_membership'],{'80':True,'90':True})
        with self.assertRaises(ValueError):example_selection([row('a','p',20,20),row('b','p',21,22)])
        with self.assertRaises(ValueError):consistency_analysis([row('a','p',20,float('nan'))])


if __name__=='__main__':unittest.main()
