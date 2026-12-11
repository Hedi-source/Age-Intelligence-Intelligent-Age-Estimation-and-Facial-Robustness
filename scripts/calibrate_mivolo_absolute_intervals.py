"""Frozen 90-identity MiVOLO calibration; final-test identity metadata only for separation audit."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
from prepare_mivolo_pilot import BASE,EXPECTED_V2_SHA256,digest
from mivolo_absolute_calibration_support import PIPELINE,check_rows,audit_ids,absolute_fit,intervals,interval_diagnostics
OUT = ROOT/'artifacts/mivolo_absolute_calibration_v1'
SPLIT = ROOT/'work/agedb_calibration'
PINS = {'calibration_manifest.csv':'776d8c5a60b20ccaa1f00968c005f72e4298eb7bb5affc5aa97e7243ea259db0',
    'split_metadata.json':'c00169a780272fcc09cbcd16ace988af540e59a1d2eedefcf72e29061b525b28',
    'locked_test_selection.csv':'ac94af548c5cd64583622c31f4c2460143ecb245eda45a58e9aa23e689ad2043'}
DETECTOR_SHA='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def preflight(image_root):
    # Metadata only: do not open calibration images here, nor any final-test image/age labels anywhere.
    for name,pin in PINS.items():
        if digest(SPLIT/name)!=pin:raise ValueError('Frozen split metadata differs')
    metadata=json.loads((SPLIT/'split_metadata.json').read_text())
    if metadata['selection_seed']!='2026' or metadata['calibration_subjects']!=90 or metadata['locked_test_subjects']!=362 or metadata['age_labels_used_for_selection']:
        raise ValueError('Split rule differs')
    rows=read_csv(SPLIT/'calibration_manifest.csv');check_rows(rows)
    from evaluate_mivolo_validation import fixed_data
    _,development,_=fixed_data()
    development_ids=sorted({r['subject_id'] for r in development})
    with (SPLIT/'locked_test_selection.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['subject_id','filename','sha256']:raise ValueError('Final identity metadata unexpectedly contains labels')
        locked_ids=[r['subject_id'] for r in reader]  # Never access filenames/ages/pixels/results.
    audit=audit_ids([r['subject_id'] for r in rows],development_ids,locked_ids)
    if {r['sha256'] for r in rows} & {r['source_sha256'] for r in development}:raise ValueError('Calibration/development exact duplicate')
    from run_mivolo_pilot import verify_downloads
    verify_downloads()
    if digest(BASE/'weights/v2/model.safetensors')!=EXPECTED_V2_SHA256 or digest(ROOT/'artifacts/models/face_detection_yunet_2023mar.onnx')!=DETECTOR_SHA:
        raise ValueError('Weight/detector pin differs')
    previous=json.loads((ROOT/'artifacts/mivolo_validation_v1/protocol_lock.json').read_text())
    for path,pin in previous['source_sha256'].items():
        if digest(ROOT/path)!=pin:raise ValueError('Validated point-pipeline source changed')
    if digest(BASE/'downloads.json')!=previous['downloads_sha256']:raise ValueError('Upstream manifest changed')
    sources=['experiments/mivolo_pilot/final_calibration_protocol.md','scripts/calibrate_mivolo_absolute_intervals.py',
        'scripts/mivolo_absolute_calibration_support.py','scripts/mivolo_validation_support.py',
        'src/age_intelligence/inference/face_detection.py','artifacts/mivolo_pilot/downloads.json',
        'artifacts/mivolo_pilot/weights/v2/config.json','artifacts/mivolo_validation_v1/protocol_lock.json',
        'config/reference_deployment.json','artifacts/seed_comparison/coral_seed_43/best_model.keras']
    contract=dict(version='mivolo-absolute-calibration-v1',pipeline=PIPELINE,
        model_sha256=EXPECTED_V2_SHA256,detector_sha256=DETECTOR_SHA,split_hashes=PINS,
        source_hashes={p:digest(ROOT/p) for p in sources},identity_audit=audit,
        targets={'80':{'n':90,'rank':73},'90':{'n':90,'rank':82}},image_root=str(image_root.resolve()),
        python=sys.version,packages={p:importlib.metadata.version(p) for p in ['torch','torchvision','timm','numpy','Pillow','opencv-python-headless','safetensors']},
        seconds_cap=600,rss_gib_cap=6,point_clipping=False,fit_requires_all_90=True)
    return rows,contract


def prepare(image_root):
    _,contract=preflight(image_root)
    path=OUT/'protocol_lock.json'
    if path.exists() and json.loads(path.read_text())!=contract:raise ValueError('Existing lock differs; preserve it')
    write_json(path,contract)
    write_json(OUT/'preparation.json',dict(metadata_checks_passed=True,calibration_images_opened=False,
        locked_test_identity_metadata_checked=True,locked_test_images_opened=False,locked_test_labels_loaded=False,
        ranks={'80':73,'90':82},identity_audit=contract['identity_audit']))
    print('Preparation passed: 90 fixed identities, disjoint IDs; no calibration pixels or final images/labels accessed.')


def run(image_root):
    rows,contract=preflight(image_root)
    if json.loads((OUT/'protocol_lock.json').read_text())!=contract:raise ValueError('Protocol/source/runtime differs')
    smoke=json.loads((OUT/'parity_smoke.json').read_text())
    if not smoke['technical_parity_passed'] or smoke['lock_sha256']!=digest(OUT/'protocol_lock.json'):raise ValueError('Missing valid pre-calibration technical parity')
    from PIL import Image,ImageOps
    import psutil
    from mivolo_validation_support import MiVOLOAdapter
    from age_intelligence.inference.face_detection import YuNetFaceDetector,crop_face_square
    model=MiVOLOAdapter();detector=YuNetFaceDetector(ROOT/'artifacts/models/face_detection_yunet_2023mar.onnx',score_threshold=.6)
    key=digest(OUT/'protocol_lock.json');predictions=[];started=time.perf_counter()
    for i,row in enumerate(rows):
        if time.perf_counter()-started>600 or psutil.Process().memory_info().rss>6*1024**3:raise RuntimeError('Resource cap; preserve records')
        image=(image_root/row['filename']).resolve()
        if not image.is_relative_to(image_root.resolve()) or digest(image)!=row['sha256']:raise ValueError('Calibration source changed')
        path=OUT/'records'/f'{i:03d}.json'
        if path.exists():
            record=json.loads(path.read_text())
            if record['manifest_row']!=row or record['lock_sha256']!=key:raise ValueError('Cache provenance differs')
        else:
            record=dict(manifest_row=row,lock_sha256=key,status='prediction_failed',point_age=None,error=None)
            try:
                with Image.open(image) as img:rgb=np.asarray(ImageOps.exif_transpose(img).convert('RGB'),dtype=np.uint8)
                faces=detector.detect(rgb);record['face_count']=len(faces)
                if faces:
                    crop=crop_face_square(rgb,faces[0],0.)
                    record.update(status='prediction_ready',point_age=model.predict(crop),detector_score=faces[0].score)
                else:record['status']='no_face_detected'
            except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)
            write_json(path,record)
        predictions.append(record)
        if (i+1)%15==0:print(f'Calibration records {i+1}/90',flush=True)
    write_json(OUT/'execution.json',dict(active_seconds_this_invocation=time.perf_counter()-started,
        peak_working_set_gib=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)/1024**3))
    if preflight(image_root)[1]!=contract:raise ValueError('Contract changed during inference')
    if any(p['status']!='prediction_ready' for p in predictions):
        write_json(OUT/'failed_completion.json',dict(status='no_calibrators_released',failed_count=sum(p['status']!='prediction_ready' for p in predictions)))
        raise RuntimeError('All 90 successful predictions required; no replacement/exclusion')
    ages=np.array([float(r['age']) for r in rows]);points=np.array([p['point_age'] for p in predictions])
    fitted={level:absolute_fit(ages,points,level) for level in ['0.8','0.9']}
    if fitted['0.8']['order_statistic_rank_1_based']!=73 or fitted['0.9']['order_statistic_rank_1_based']!=82 or fitted['0.8']['radius_years']>fitted['0.9']['radius_years']:
        raise ValueError('Rank/nesting consistency failure')
    diagnostics={};output=[dict(subject_id=r['subject_id'],filename=r['filename'],true_age=float(r['age']),
        point_age=float(points[i]),absolute_error=float(abs(ages[i]-points[i]))) for i,r in enumerate(rows)]
    for level,calibrator in fitted.items():
        suffix='80' if level=='0.8' else '90';q=calibrator['radius_years']
        raw=intervals(points,q,False);bounded=intervals(points,q,True)
        if not np.array_equal((ages>=raw[0])&(ages<=raw[1]),(~bounded[2])&(ages>=bounded[0])&(ages<=bounded[1])):raise ValueError('Support intersection changed in-domain coverage')
        calibrator.update(model_sha256=contract['model_sha256'],detector_sha256=contract['detector_sha256'],
            pipeline=PIPELINE,calibration_manifest_sha256=PINS['calibration_manifest.csv'],protocol_lock_sha256=key,
            independent_coverage_evaluated=False,interpretation='marginal_target_not_individual_confidence',deployment_authorized=False)
        write_json(OUT/f'calibrator_{suffix}.json',calibrator)
        diagnostics[suffix]={'fit':fitted[level], 'raw':interval_diagnostics(ages,points,q,False),
            'bounded_0_120':interval_diagnostics(ages,points,q,True)}
        for i,item in enumerate(output):
            item.update({f'raw_lower_{suffix}':float(raw[0][i]),f'raw_upper_{suffix}':float(raw[1][i]),
                f'bounded_lower_{suffix}':None if bounded[2][i] else float(bounded[0][i]),
                f'bounded_upper_{suffix}':None if bounded[2][i] else float(bounded[1][i]),f'empty_{suffix}':bool(bounded[2][i])})
    for bounded in [False,True]:
        a=intervals(points,fitted['0.8']['radius_years'],bounded);b=intervals(points,fitted['0.9']['radius_years'],bounded)
        if np.any((~a[2])&((b[2])|(a[0]<b[0])|(a[1]>b[1]))):raise ValueError('Interval nesting failed')
    with (OUT/'calibration_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    report=dict(status='calibration_fitted_diagnostics_only',calibration_identities=90,successful_predictions=90,
        point_predictions_outside_support=int(((points<0)|(points>120)).sum()),levels=diagnostics,
        checks=dict(all_90_used=True,fixed_ranks_verified=True,interval_nesting_verified=True,support_membership_preserved=True,
            contract_unchanged=True,locked_test_identity_metadata_checked=True,locked_test_labels_loaded=False,locked_test_images_opened=False),
        independent_coverage_evaluated=False,method_or_model_selected_from_these_results=False,demo_changed=False)
    write_json(OUT/'calibration_diagnostics.json',report)
    print(json.dumps(report,indent=2,allow_nan=False))


def smoke(image_root):
    # Existing training-fixture parity; no calibration images.
    _,contract=preflight(image_root)
    if json.loads((OUT/'protocol_lock.json').read_text())!=contract:raise ValueError('Preparation lock differs')
    from evaluate_mivolo_validation import smoke as training_smoke
    training_smoke()
    result=json.loads((ROOT/'artifacts/mivolo_validation_v1/smoke.json').read_text())
    if result['maximum_pilot_difference_years']>=1e-4 or result['training_fixtures']!=2:raise ValueError('Point parity failed')
    write_json(OUT/'parity_smoke.json',dict(technical_parity_passed=True,training_fixtures=2,
        maximum_age_difference_years=result['maximum_pilot_difference_years'],lock_sha256=digest(OUT/'protocol_lock.json'),
        calibration_images_opened=False,locked_test_images_or_labels_accessed=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','smoke','run'],required=True)
    parser.add_argument('--image-root',type=Path,required=True)
    args=parser.parse_args()
    {'prepare':prepare,'smoke':smoke,'run':run}[args.stage](args.image_root)


if __name__=='__main__':main()
