import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from age_intelligence.inference.mivolo_predictor import (MivoloPredictor,validate_calibrator,age_band,
    MODEL_SHA,DETECTOR_SHA,LOCK_SHA,RADII,PointPredictionFailure,load_binding)
from age_intelligence.inference.face_detection import FaceDetection
from age_intelligence.evaluation.final_mivolo_metrics import summarize
from mivolo_absolute_calibration_support import PIPELINE
import evaluate_final_mivolo as final


def calibration(level):
    return dict(target_coverage=int(level)/100,calibration_count=90,order_statistic_rank_1_based={'80':73,'90':82}[level],
        radius_years=RADII[level],support=[0.,120.],score='absolute_real_age_minus_native_point_age',pipeline=PIPELINE,
        model_sha256=MODEL_SHA,detector_sha256=DETECTOR_SHA,protocol_lock_sha256=LOCK_SHA,independent_coverage_evaluated=False)


class Detector:
    score_threshold=.6;nms_threshold=.3;top_k=5000;MAX_DETECTION_SIDE=1280
    def __init__(self,n=1):self.n=n
    def detect(self,rgb):return [FaceDetection(2.,2.,10.,10.,.9)]*self.n


class Adapter:
    def __init__(self,age=25.):self.age=age
    def predict(self,crop):self.crop=crop;return self.age


class MivoloIntegrationTests(unittest.TestCase):
    def predictor(self,n=1,age=25.):
        with patch('age_intelligence.inference.mivolo_predictor.load_binding',return_value=({'pipeline':PIPELINE},{k:calibration(k) for k in ['80','90']})):
            return MivoloPredictor(adapter=Adapter(age),detector=Detector(n))

    def test_no_face_has_no_age_or_interval_and_multiple_is_explicit(self):
        rgb=np.zeros((24,24,3),dtype=np.uint8)
        no=self.predictor(0).predict_rgb(rgb)
        self.assertIsNone(no['age_years']);self.assertIsNone(no['scientific_intervals']);self.assertFalse(no['calibration_applied'])
        p=self.predictor(2);result=p.predict_rgb(rgb)
        self.assertEqual(p.adapter.crop.shape,(10,10,3));self.assertEqual(result['age_group'],'20-39')
        self.assertIn('multiple_faces_detected',result['review_flags'])
        self.assertEqual(set(result['scientific_intervals']),{'80','90'})
        for key in ['confidence','risk_score','age_group_probabilities']:self.assertNotIn(key,result)

    def test_approved_intervals_use_exact_radii_and_domain(self):
        result=self.predictor(age=2.).predict_rgb(np.zeros((24,24,3),dtype=np.uint8))
        for level,q in RADII.items():
            self.assertEqual(result['scientific_intervals'][level]['bounds_years'],[0.,2.+q])
        extreme=self.predictor(age=-50.).predict_rgb(np.zeros((24,24,3),dtype=np.uint8))
        self.assertEqual(extreme['age_years'],-50.);self.assertIsNone(extreme['age_group'])
        self.assertIsNone(extreme['scientific_intervals']['90']['bounds_years'])

    def test_nonfinite_failure_keeps_detection_count(self):
        with self.assertRaises(PointPredictionFailure) as caught:
            self.predictor(2,float('nan')).predict_rgb(np.zeros((24,24,3),dtype=np.uint8))
        self.assertEqual(caught.exception.face_count,2)

    def test_calibrator_tampering_and_model_or_pipeline_mismatch_rejected(self):
        validate_calibrator(calibration('80'),'80',PIPELINE)
        for key,value in [('radius_years',2.),('order_statistic_rank_1_based',72),('model_sha256','bad'),
                          ('target_coverage',.9),('protocol_lock_sha256','bad'),('support',[0,122]),('independent_coverage_evaluated',True)]:
            c=calibration('80');c[key]=value
            with self.assertRaises(ValueError):validate_calibrator(c,'80',PIPELINE)
        with self.assertRaises(ValueError):validate_calibrator(calibration('80'),'80',{})

    def test_group_boundaries_use_native_unrounded_age(self):
        for age,label in [(12.999,'0-12'),(13.,'13-19'),(19.999,'13-19'),(20.,'20-39'),(39.999,'20-39'),(40.,'40-59'),(59.999,'40-59'),(60.,'60+'),(120.,'60+')]:
            self.assertEqual(age_band(age),label)
        self.assertIsNone(age_band(120.001));self.assertIsNone(age_band(-.01))

    def test_artifact_hash_and_runtime_version_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'preview.json'
            value=dict(preview_only=True,artifact_hashes={'src/age_intelligence/inference/mivolo_predictor.py':'0'*64},packages={})
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'hash mismatch'):load_binding(path)
            value.update(artifact_hashes={},packages={'numpy':'0.invalid'})
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'version differs'):load_binding(path)


def row(name,person,age,point,status='prediction_ready'):
    return dict(filename=name,subject_id=person,age=age,point_age=point,status=status,face_count=1 if status=='prediction_ready' else 0)


class FinalEvaluatorPreparationTests(unittest.TestCase):
    def test_run_guard_prevents_any_test_loader_or_model_call(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(final,'AUTH',Path(directory)/'absent.json'),patch.object(final,'load_cohort') as loader,patch.object(final,'MivoloPredictor') as model:
                for flag in [False,True]:
                    with self.assertRaises(PermissionError):final.run('primary',Path(directory),flag)
                loader.assert_not_called();model.assert_not_called()

    def test_prepare_contract_does_not_open_test_metadata(self):
        if not (ROOT / 'experiments/mivolo_pilot/final_evaluation_protocol.md').is_file():
            self.skipTest('Historical final evaluation protocol is excluded from the source distribution')
        touched=[];original=Path.open
        def guarded(path,*args,**kwargs):
            touched.append(str(path))
            self.assertNotIn('locked_test',str(path));self.assertNotIn('work\\agedb',str(path))
            return original(path,*args,**kwargs)
        with patch.object(final,'load_binding',return_value=({},{})),patch.object(Path,'open',guarded):
            value=final.preparation_contract()
        self.assertFalse(value['execution_approved']);self.assertGreater(len(touched),0)

    def test_identity_macro_differs_from_image_mae(self):
        rows=[row('a','p1',20.,21.),row('b','p1',22.,25.),row('c','p2',60.,80.)]
        result=summarize(rows,bootstrap=100)
        self.assertAlmostEqual(result['image_mae'],8.)
        self.assertAlmostEqual(result['identity_macro_mae'],11.)
        self.assertEqual(result['classification_end_to_end']['accuracy'],1.)
        with self.assertRaises(ValueError):summarize(rows,primary=True)

    def test_failures_preserved_in_accuracy_and_coverage_denominators(self):
        rows=[row('a','p1',20.,21.),row('b','p2',22.,25.),row('c','p3',60.,None,'no_face_detected')]
        result=summarize(rows,primary=True,bootstrap=0)
        self.assertAlmostEqual(result['classification_end_to_end']['accuracy'],2/3)
        self.assertEqual(result['classification_conditional']['accuracy'],1.)
        self.assertEqual(result['classification_end_to_end']['per_class']['60+']['recall'],0.)
        i=result['intervals']['80']['bounded']
        self.assertAlmostEqual(i['coverage_all_inputs'],2/3);self.assertEqual(i['coverage_conditional_available'],1.)
        self.assertEqual(i['unavailable_count'],1);self.assertEqual(i['available_count'],2)

    def test_out_of_domain_and_empty_intervals_not_filtered(self):
        rows=[row('a','p1',130.,100.),row('b','p2',0.,-50.)]
        result=summarize(rows,primary=True,bootstrap=0)
        self.assertEqual(result['target_outside_domain_count'],1)
        self.assertEqual(result['image_mae'],40.)
        self.assertEqual(result['intervals']['80']['bounded']['empty_count'],1)
        self.assertEqual(result['intervals']['80']['bounded']['coverage_all_inputs'],0.)
        self.assertEqual(result['classification_end_to_end']['out_of_domain_true_labels'],1)


if __name__=='__main__':unittest.main()
