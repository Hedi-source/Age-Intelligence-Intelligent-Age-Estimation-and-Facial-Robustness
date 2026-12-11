"""Synthetic robustness rules, pairing, transforms and missing-data safeguards."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
from mivolo_robustness_support import summarize
from evaluate_agedb_robustness import CONDITIONS,perturb_image
from age_intelligence.inference.face_detection import FaceDetection


def tables(delta=0.):
    reference={};candidate={}
    for condition in CONDITIONS:
        reference[condition]={};candidate[condition]={}
        for i in range(115):
            name=f'{i}.jpg';row={"filename":name,"subject_id":f's{i}',"age":40.,"status":"prediction_ready","expected_age":50.}
            reference[condition][name]=row
            candidate[condition][name]={**row,"point_age":50.+(delta if condition!='original' else 0.)}
    return reference,candidate


class RobustnessTests(unittest.TestCase):
    def test_identical_predictions_pass_and_no_promotion(self):
        a,b=tables();r=summarize(a,b)
        self.assertTrue(all(r['checks'].values()))
        self.assertFalse(r['model_replacement_authorized'])

    def test_mean_guard_and_single_condition_guard(self):
        a,b=tables(1.1);self.assertFalse(summarize(a,b)['checks']['mean_regression_at_most_one'])
        a,b=tables()
        for row in b[CONDITIONS[1]].values():row['point_age']=52.1
        r=summarize(a,b);self.assertTrue(r['checks']['mean_regression_at_most_one'])
        self.assertFalse(r['checks']['each_regression_at_most_two'])

    def test_selective_failure_and_all_failures_prevent_passing(self):
        a,b=tables();b[CONDITIONS[1]]['0.jpg'].update(status='prediction_failed',point_age=None)
        self.assertFalse(summarize(a,b)['checks']['all_statuses_identical'])
        for row in b[CONDITIONS[1]].values():row.update(status='prediction_failed',point_age=None)
        self.assertFalse(summarize(a,b)['checks']['nine_conditions_have_pairs'])

    def test_shift_is_relative_to_each_models_own_original(self):
        a,b=tables(1.);r=summarize(a,b)['conditions'][CONDITIONS[1]]
        self.assertEqual(r['candidate_original_to_condition_shift']['mean_absolute'],1.)
        self.assertEqual(r['reference_original_to_condition_shift']['mean_absolute'],0.)

    def test_missing_condition_identity_and_nan_rejected(self):
        a,b=tables();del b['original']
        with self.assertRaises(ValueError):summarize(a,b)
        a,b=tables();b['original']['0.jpg']['subject_id']='wrong'
        with self.assertRaises(ValueError):summarize(a,b)
        a,b=tables();b['original']['0.jpg']['point_age']=float('nan')
        with self.assertRaises(ValueError):summarize(a,b)

    def test_transforms_deterministic_and_do_not_mutate_source(self):
        import cv2
        image=np.arange(120*100*3,dtype=np.uint8).reshape(120,100,3);original=image.copy()
        box=FaceDetection(20.,20.,60.,80.,.9)
        for condition in CONDITIONS:
            a=perturb_image(image,condition,box,cv2);b=perturb_image(image,condition,box,cv2)
            self.assertTrue(np.array_equal(a,b));self.assertEqual(a.shape,image.shape)
            self.assertTrue(np.array_equal(image,original))


if __name__=='__main__':unittest.main()
