"""Prepare/smoke/user-run APPA-REAL official-validation comparison only."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
from mivolo_appa_support import PROTOCOL,inputs,contract,compare
from mivolo_validation_support import MiVOLOAdapter
from prepare_mivolo_pilot import digest
OUT=ROOT/"artifacts/mivolo_appa_validation_v1"


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def check_record(record,row):
    if any(record[k]!=row[k] for k in ('filename','real_age','apparent_age','source_sha256')):raise ValueError('Cached image/labels changed')
    if record['status'] not in {'prediction_ready','no_face_detected','prediction_failed'}:raise ValueError('Invalid cached status')
    import math
    if record['status']=='prediction_ready' and not math.isfinite(float(record['point_age'])):raise ValueError('Nonfinite cached output')


def execute(root,smoke):
    import numpy as np
    import psutil
    from PIL import Image,ImageOps
    from age_intelligence.inference.face_detection import YuNetFaceDetector,crop_face_square
    rows=inputs(root);current=contract()
    if json.loads((OUT/'protocol_lock.json').read_text())!=current:raise ValueError('Protocol/source/runtime changed; do not resume')
    model=MiVOLOAdapter();detector=YuNetFaceDetector(ROOT/'artifacts/models/face_detection_yunet_2023mar.onnx',score_threshold=.6)
    model.predict(np.zeros((128,128,3),dtype=np.uint8))
    valid=(root/'valid').resolve();predictions=[]
    budget=OUT/('smoke_budget.json' if smoke else 'execution_budget.json')
    previous=json.loads(budget.read_text())['active_seconds'] if budget.exists() and not smoke else 0.
    started=time.perf_counter()
    try:
        for index,row in enumerate(rows[:2] if smoke else rows):
            if previous+time.perf_counter()-started>PROTOCOL['seconds_budget'] or psutil.Process().memory_info().rss>PROTOCOL['rss_gib']*1024**3:raise RuntimeError('Resource cap reached; preserve records')
            path=(valid/row['filename']).resolve()
            if not path.is_relative_to(valid) or digest(path)!=row['source_sha256']:raise ValueError('Source image differs from frozen validation')
            saved=OUT/('smoke_records' if smoke else 'records')/f'{index:04d}.json'
            if saved.exists() and not smoke:
                record=json.loads(saved.read_text());check_record(record,row)
            else:
                record={k:row[k] for k in ('filename','real_age','apparent_age','source_sha256')}
                record.update(status='prediction_failed',point_age=None,error=None,face_count=None,detector_score=None)
                before=time.perf_counter()
                try:
                    with Image.open(path) as image:rgb=np.asarray(ImageOps.exif_transpose(image).convert('RGB'),dtype=np.uint8)
                    faces=detector.detect(rgb);record['face_count']=len(faces)
                    if not faces:record['status']='no_face_detected'
                    else:
                        crop=crop_face_square(rgb,faces[0],0.)
                        record.update(point_age=model.predict(crop),status='prediction_ready',detector_score=faces[0].score)
                except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)
                record['image_seconds']=time.perf_counter()-before;write_json(saved,record)
            if smoke:
                if record['status']!=row['reference']['status']:raise ValueError('Smoke status differs from historical reference')
                if record['status']=='prediction_ready' and abs(record['detector_score']-float(row['reference']['detector_score']))>1e-5:raise ValueError('Smoke detector differs')
            predictions.append(record)
            if not smoke and (index+1)%100==0:print(f'Processed {index+1}/1500; failures retained.',flush=True)
    finally:write_json(budget,{'active_seconds':previous+time.perf_counter()-started,'completed_records_this_attempt':len(predictions)})
    if contract()!=current:raise ValueError('Execution inputs changed')
    if smoke:
        report={'technical_smoke_passed':True,'official_validation_fixtures':2,'detector_status_score_parity':True,
                'accuracy_metrics_computed':False,'full_evaluation_run':False,'calibration_or_test_accessed':False}
        write_json(OUT/'smoke.json',report)
    else:
        report=compare(rows,predictions);memory=psutil.Process().memory_info()
        report.update(protocol=PROTOCOL,execution=json.loads(budget.read_text()),peak_working_set_gib=getattr(memory,'peak_wset',memory.rss)/1024**3,
           face_detection={'reference_detected':sum(r['reference']['status']=='prediction_ready' for r in rows),
             'candidate_detected':sum((r.get('face_count') or 0)>0 for r in predictions),
             'candidate_detection_rate':sum((r.get('face_count') or 0)>0 for r in predictions)/len(rows),
             'reference_detection_rate':sum(r['reference']['status']=='prediction_ready' for r in rows)/len(rows),
             'candidate_detection_not_completed':sum(r.get('face_count') is None for r in predictions)},
           median_image_seconds=float(np.median([r['image_seconds'] for r in predictions])),p95_image_seconds=float(np.quantile([r['image_seconds'] for r in predictions],.95)),
           outside_support_count=sum(r['status']=='prediction_ready' and not 0<=r['point_age']<=120 for r in predictions),
           preprocessing='shared original images/YuNet/square margin0; CORAL TF128 PMF expectation versus MiVOLO official384 scalar age/black body',
           pretraining_overlap='unknown public/private overlap; not proven independent',intervals_produced=False,calibration_data_accessed=False,agedb_test_accessed=False)
        write_json(OUT/'comparison.json',report)
    print(json.dumps(report,indent=2,allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','smoke','run'],required=True)
    parser.add_argument('--dataset-root',type=Path,required=True)
    args=parser.parse_args()
    if args.stage=='prepare':
        rows=inputs(args.dataset_root);value=contract();path=OUT/'protocol_lock.json'
        if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Existing lock differs; do not overwrite')
        write_json(path,value);print(f'Prepared {len(rows)} official validation rows. No inference.')
    else:execute(args.dataset_root,args.stage=='smoke')


if __name__=='__main__':main()
