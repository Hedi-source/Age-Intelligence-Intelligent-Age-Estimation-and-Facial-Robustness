"""Prepare without test access; execution additionally requires explicit separately approved authorization."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import unicodedata
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from age_intelligence.inference.mivolo_predictor import sha,load_binding,MivoloPredictor
OUT=ROOT/'artifacts/final_evaluation_preparation'
AUTH=ROOT/'config/final_evaluation_authorization.json'
PINS={'primary':'ac94af548c5cd64583622c31f4c2460143ecb245eda45a58e9aa23e689ad2043',
      'supplementary':'1a14cdd97f56f352e0fc49e5ad821b8a5da3c1bb5533ed1b30b8facf0bea5792'}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def preparation_contract():
    load_binding()  # Calibration artifacts only; never opens any test manifest/image/age.
    paths=['experiments/mivolo_pilot/final_evaluation_protocol.md','scripts/evaluate_final_mivolo.py',
        'src/age_intelligence/evaluation/final_mivolo_metrics.py','src/age_intelligence/inference/mivolo_predictor.py',
        'src/age_intelligence/evaluation/final_reporting_analysis.py','scripts/authorize_final_mivolo.py','config/mivolo_deployment.json']
    return dict(version='mivolo-final-evaluation-v3-scoped-execution',source_hashes={p:sha(ROOT/p) for p in paths},
        expected_final_manifest_hashes=PINS,execution_approved=False)


def prepare():
    value=preparation_contract();path=OUT/'lock.json'
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Final protocol differs; preserve prior lock')
    write(path,value)
    print('Final evaluator prepared. No final manifest/image/label accessed. Execution NOT authorized.')


def require_authorization(explicit_flag,cohort='primary'):
    # This guard MUST run before any test metadata loading or model construction.
    if not explicit_flag or not AUTH.exists():raise PermissionError('Final test locked: separate explicit user approval is required')
    value=json.loads(AUTH.read_text())
    if value.get('approved_by_user') is not True or value.get('preparation_lock_sha256')!=sha(OUT/'lock.json'):
        raise PermissionError('Missing or outdated final-evaluation authorization')
    if cohort not in value.get('allowed_cohorts',[]):raise PermissionError('This cohort is not explicitly authorized')
    if json.loads((OUT/'lock.json').read_text())!=preparation_contract():raise PermissionError('Approved evaluation code/artifacts changed')


def label_from_filename(filename):
    fields=Path(filename).stem.split('_')
    if len(fields)<4 or not fields[0].isdigit() or not fields[-2].isdigit() or fields[-1].casefold() not in {'f','m'}:
        raise ValueError('Unparseable official age label; do not omit sample')
    subject=unicodedata.normalize('NFC','_'.join(fields[1:-2]).strip()).casefold()
    return subject,float(fields[-2])  # Retain targets >120 in error/interval denominators.


def load_cohort(cohort):
    path=ROOT/'work/agedb_calibration'/('locked_test_selection.csv' if cohort=='primary' else 'locked_test_all_images.csv')
    if sha(path)!=PINS[cohort]:raise ValueError('Frozen final selection differs')
    with path.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    expected=362 if cohort=='primary' else 10212
    if len(rows)!=expected or len({r['filename'] for r in rows})!=expected or len({r['subject_id'] for r in rows})!=362:
        raise ValueError('Frozen final cohort count differs')
    for r in rows:
        name=Path(r['filename'])
        if name.is_absolute() or name.name!=r['filename'] or '..' in name.parts:raise ValueError('Unsafe final path')
        subject,age=label_from_filename(r['filename'])
        if subject!=r['subject_id']:raise ValueError('Final identity mismatch')
        r['age']=age
    return rows


def run(cohort,image_root,approved):
    require_authorization(approved,cohort)
    rows=load_cohort(cohort);binding=sha(OUT/'lock.json');predictor=MivoloPredictor()
    from PIL import Image,ImageOps
    import numpy as np
    from age_intelligence.evaluation.final_mivolo_metrics import summarize
    records=[];start=time.perf_counter()
    for index,row in enumerate(rows):
        if time.perf_counter()-start>900:raise RuntimeError('15-minute chunk limit; immutable checkpoints preserved for approved resume')
        path=(image_root/row['filename']).resolve()
        if not path.is_relative_to(image_root.resolve()) or sha(path)!=row['sha256']:raise ValueError('Final original hash differs')
        record_path=OUT/'records'/(row['sha256']+'.json')
        if record_path.exists():
            result=json.loads(record_path.read_text())
            if result['row']!=row or result['preparation_sha256']!=binding:raise ValueError('Cached final provenance differs')
        else:
            result=dict(row=row,preparation_sha256=binding,filename=row['filename'],subject_id=row['subject_id'],age=row['age'],
                point_age=None,status='prediction_failed',face_count=None,error=None)
            try:
                with Image.open(path) as img:rgb=np.asarray(ImageOps.exif_transpose(img).convert('RGB'),dtype=np.uint8)
                prediction=predictor.predict_rgb(rgb)
                result.update(point_age=prediction['age_years'],status=prediction['status'],face_count=prediction['face_count'])
            except Exception as exc:
                result['error']=type(exc).__name__+': '+str(exc)
                result['face_count']=getattr(exc,'face_count',None)
            write(record_path,result)
        records.append(result)
        if (index+1)%100==0:print(f'Approved {cohort}: {index+1}/{len(rows)}',flush=True)
    require_authorization(approved,cohort)
    summary=summarize(records,primary=cohort=='primary')
    from age_intelligence.evaluation.final_reporting_analysis import example_selection,consistency_analysis
    if cohort=='primary':write(OUT/'primary_example_selection.json',example_selection(records))
    else:write(OUT/'supplementary_age_consistency.json',consistency_analysis(records))
    write(OUT/f'{cohort}_results.json',dict(cohort=cohort,complete=True,preparation_sha256=binding,
        active_seconds_this_invocation=time.perf_counter()-start,metrics=summary,
        provenance='Unknown external-pretraining overlap; parsed identity independence only; noncommercial weights',
        recalibration_or_retuning_performed=False))
    print('Approved evaluation cohort complete; never retune from this result.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','run'],required=True)
    parser.add_argument('--cohort',choices=['primary','supplementary'],default='primary')
    parser.add_argument('--image-root',type=Path,default=(ROOT/'datasets/AgeDB/AgeDB/images'))
    parser.add_argument('--execute-approved-final-test',action='store_true')
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.cohort,args.image_root,args.execute_approved_final_test)


if __name__=='__main__':main()
