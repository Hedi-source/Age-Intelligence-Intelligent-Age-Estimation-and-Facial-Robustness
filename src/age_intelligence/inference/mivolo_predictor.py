"""Hash-bound MiVOLO preview and final-evaluator predictor; no dataset access."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
from age_intelligence.inference.face_detection import YuNetFaceDetector,crop_face_square

ROOT=Path(__file__).resolve().parents[3]
MODEL_SHA='96efb47051c038ebeec74b73b4253c5fd000433e5afcab7deee0bd8f3fa7bf18'
DETECTOR_SHA='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
CALIBRATOR_SHAS={'80':'35ffaddfa7fec87af0a5cd6a8159003c1f81b38718a13fad53c985b5e7d2d317',
 '90':'03ed57b0b883c06e05e5e6d4417b9f14be058946410513806dd115e2444cf5f0'}
RADII={'80':9.441954553127289,'90':11.552233409136534}
LOCK_SHA='fcbb5b323c911634ef48a4e9cb9679a7505a2d0690e641cb48a84bddcda435df'


class PointPredictionFailure(RuntimeError):
    def __init__(self,message,face_count):
        super().__init__(message);self.face_count=face_count


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def age_band(age):
    if not np.isfinite(age) or not 0<=age<=120:return None
    return '0-12' if age<13 else '13-19' if age<20 else '20-39' if age<40 else '40-59' if age<60 else '60+'


def validate_calibrator(c,level,pipeline):
    if (c['target_coverage']!=int(level)/100 or c['calibration_count']!=90 or
        c['order_statistic_rank_1_based']!={'80':73,'90':82}[level] or
        c['radius_years']!=RADII[level] or c['support']!=[0.,120.] or
        c['score']!='absolute_real_age_minus_native_point_age' or c['pipeline']!=pipeline or
        c['model_sha256']!=MODEL_SHA or c['detector_sha256']!=DETECTOR_SHA or
        c['protocol_lock_sha256']!=LOCK_SHA or c['independent_coverage_evaluated'] is not False):
        raise ValueError('Unapproved MiVOLO calibrator contract')


def load_binding(manifest=ROOT/'config/mivolo_deployment.json'):
    deployment=json.loads(Path(manifest).read_text())
    if deployment['preview_only'] is not True:raise ValueError('Explicit integration preview required')
    for relative,pin in deployment['artifact_hashes'].items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=pin:raise ValueError('MiVOLO artifact/source hash mismatch')
    for package,version in deployment['packages'].items():
        if importlib.metadata.version(package)!=version:raise ValueError('Validated inference package version differs')
    sys.path.insert(0,str(ROOT/'scripts'))
    from mivolo_absolute_calibration_support import PIPELINE
    from run_mivolo_pilot import verify_downloads
    verify_downloads()
    if deployment['pipeline']!=PIPELINE:raise ValueError('Pipeline contract differs')
    directory=ROOT/'artifacts/mivolo_absolute_calibration_v1'
    if sha(directory/'protocol_lock.json')!=LOCK_SHA:raise ValueError('Calibration preparation lock differs')
    frozen=json.loads((directory/'protocol_lock.json').read_text())
    required=set(frozen['source_hashes'])|{'src/age_intelligence/inference/mivolo_predictor.py',
        'src/age_intelligence/backend/mivolo_service.py','scripts/serve_mivolo_backend.py'}
    if not required.issubset(deployment['artifact_hashes']):raise ValueError('Required deployment source pins missing')
    if any(sha(ROOT/p)!=pin for p,pin in frozen['source_hashes'].items()):raise ValueError('Frozen calibration source changed')
    for relative,pin in [('artifacts/mivolo_pilot/weights/v2/model.safetensors',MODEL_SHA),
                         ('artifacts/models/face_detection_yunet_2023mar.onnx',DETECTOR_SHA)]:
        if sha(ROOT/relative)!=pin:raise ValueError('Unapproved weights/detector')
    calibrators={}
    for level,pin in CALIBRATOR_SHAS.items():
        path=directory/f'calibrator_{level}.json'
        if sha(path)!=pin:raise ValueError('Approved calibrator file changed')
        c=json.loads(path.read_text());validate_calibrator(c,level,PIPELINE);calibrators[level]=c
    return deployment,calibrators


class MivoloPredictor:
    def __init__(self,manifest=ROOT/'config/mivolo_deployment.json',adapter=None,detector=None):
        self.deployment,self.calibrators=load_binding(manifest)
        sys.path.insert(0,str(ROOT/'scripts'))
        from mivolo_validation_support import MiVOLOAdapter
        self.adapter=adapter if adapter is not None else MiVOLOAdapter()
        self.detector=detector if detector is not None else YuNetFaceDetector(ROOT/'artifacts/models/face_detection_yunet_2023mar.onnx',score_threshold=.6)
        if (self.detector.score_threshold,self.detector.nms_threshold,self.detector.top_k,self.detector.MAX_DETECTION_SIDE)!=(.6,.3,5000,1280):
            raise ValueError('Runtime detector differs from calibration')

    def model_info(self):
        return dict(model_id='mivolo_v2_absolute_intervals_v1',model_sha256=MODEL_SHA,
            detector_model_sha256=DETECTOR_SHA,pipeline=self.deployment['pipeline'],
            target_coverages=[.8,.9],personal_confidence_available=False,automatic_quality_abstention_enabled=False,
            final_test_evaluated=False,weight_license='CC-BY-NC-4.0',code_license='Apache-2.0',
            pretraining_overlap='unknown; identity independence not established',integration_preview=True)

    def predict_rgb(self,rgb):
        image=np.asarray(rgb)
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or image.size==0:raise ValueError('Expected nonempty uint8 RGB')
        faces=self.detector.detect(image)
        common=dict(model_id='mivolo_v2_absolute_intervals_v1',model_sha256=MODEL_SHA,detector_model_sha256=DETECTOR_SHA,
            calibration_available=True,uncertainty=dict(method='absolute_residual_split_conformal',
            target_coverages=[.8,.9],interpretation='Population target across comparable people, not personal confidence.',
            independent_final_coverage_evaluated=False,pretraining_overlap='unknown',weight_license='CC-BY-NC-4.0'),
            face_count=len(faces),quality_signals=None)
        if not faces:return dict(common,status='no_face_detected',age_years=None,age_group=None,selected_face=None,
            scientific_intervals=None,calibration_applied=False,review_flags=['no_face_detected'])
        face=faces[0]
        try:point=float(self.adapter.predict(crop_face_square(image,face,0.)))
        except Exception as exc:raise PointPredictionFailure('Age inference failed',len(faces)) from exc
        if not np.isfinite(point):raise PointPredictionFailure('Nonfinite model age',len(faces))
        sys.path.insert(0,str(ROOT/'scripts'))
        from mivolo_absolute_calibration_support import intervals
        scientific={}
        for level,c in self.calibrators.items():
            lo,hi,empty=intervals(np.array([point]),c['radius_years'])
            scientific[level]=dict(target_coverage=c['target_coverage'],bounds_years=None if empty[0] else [float(lo[0]),float(hi[0])],
                width_years=0. if empty[0] else float(hi[0]-lo[0]),empty=bool(empty[0]))
        flags=['multiple_faces_detected'] if len(faces)>1 else []
        if age_band(point) is None:flags.append('point_outside_intended_age_domain')
        return dict(common,status='prediction_ready',age_years=point,age_group=age_band(point),
            scientific_intervals=scientific,calibration_applied=True,review_flags=flags,
            selected_face=dict(x=face.x,y=face.y,width=face.width,height=face.height,detector_score=face.score))
