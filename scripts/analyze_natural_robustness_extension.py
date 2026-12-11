"""Saved-record-only analysis of the approved exploratory annotation extension.

Leaves the original time-limited audit code and protocol unchanged.
"""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import natural_robustness_audit as original

BASE = original.OUT
EXT = BASE / 'exploratory_extension_20261205'
VER = EXT / 'completion_verification_20261206'
OUT = EXT / 'analysis_exploratory_20261206'
CONTRASTS = dict(original.CONTRASTS, roll=('visible', 'no'))
BANDS = ['0-12', '13-19', '20-39', '40-59', '60+']


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def age_band(age):
    if not math.isfinite(age) or not 0 <= age <= 120:
        return 'outside_support'
    return '0-12' if age < 13 else '13-19' if age < 20 else '20-39' if age < 40 else '40-59' if age < 60 else '60+'


def distribution(values):
    import numpy as np
    return dict(count=len(values), minimum=float(min(values)), median=float(np.median(values)),
                p90=float(np.quantile(values, .9)), maximum=float(max(values))) if values else None


def summary(rows, errors=True):
    import numpy as np
    valid = [r for r in rows if r['status'] == 'prediction_ready']
    ev = [r['absolute_error'] for r in valid]
    return dict(inputs=len(rows), detected=sum((r['face_count'] or 0) > 0 for r in rows),
        successful=len(valid), no_face=sum(r['status'] == 'no_face_detected' for r in rows),
        prediction_failure=sum(r['status'] == 'prediction_failed' for r in rows),
        success_rate=len(valid) / len(rows) if rows else None,
        face_count_histogram=dict(sorted(Counter(str(r['face_count']) for r in rows).items())),
        multiple_faces=sum((r['face_count'] or 0) > 1 for r in rows),
        ambiguous_target=sum(r['labels']['target_ambiguity'] == 'uncertain' for r in rows),
        age_group_composition=dict(Counter(age_band(r['real_age']) for r in rows)),
        successful_age_group_composition=dict(Counter(age_band(r['real_age']) for r in valid)),
        true_age_summary=distribution([r['real_age'] for r in rows]),
        mae=float(np.mean(ev)) if ev and errors else None,
        median_absolute_error=float(np.median(ev)) if ev and errors else None,
        p90_absolute_error=float(np.quantile(ev, .9)) if ev and errors else None)


def condition_value(row, key):
    if key not in {'small_area', 'off_center', 'small_pixels'}:
        return row['labels'][key]
    g = row['geometry']; b = g['box']
    if b is None:
        return 'uncertain'
    x, y, w, h = b
    value = w * h / (g['width'] * g['height']) < .1 if key == 'small_area' else (
        not (.25 <= (x+w/2)/g['width'] <= .75 and .25 <= (y+h/2)/g['height'] <= .75)
        if key == 'off_center' else min(w, h) < 64)
    return 'yes' if value else 'no'


def exclusion_reasons(row):
    why = []
    if row['face_count'] != 1: why.append('not_exactly_one_detected_face')
    if row['labels']['manual_face_presence'] != 'yes': why.append('manual_face_not_confirmed')
    if row['labels']['target_ambiguity'] != 'no_obvious_ambiguity': why.append('target_ambiguous')
    return why


def phase_analysis(rows):
    eligible = [r for r in rows if not exclusion_reasons(r)]
    contrasts = {}
    for key, (positive, reference) in CONTRASTS.items():
        left = [r for r in eligible if condition_value(r, key) == positive]
        right = [r for r in eligible if condition_value(r, key) == reference]
        supported = min(sum(r['status']=='prediction_ready' for r in left),
                        sum(r['status']=='prediction_ready' for r in right)) >= 15
        a, b = summary(left, supported), summary(right, supported)
        contrasts[key] = dict(condition=positive, reference=reference, supported=supported,
            condition_group=a, reference_group=b,
            eligible_unknown=sum(condition_value(r, key)=='uncertain' for r in eligible),
            all_input_value_counts=dict(Counter(condition_value(r, key) for r in rows)),
            mae_difference_years=a['mae']-b['mae'] if supported else None,
            inferential_or_causal_claim=False)
    geometries = {}
    for name in ['box_area_fraction', 'minimum_box_pixels', 'center_x_fraction', 'center_y_fraction']:
        values = []
        for r in rows:
            g=r['geometry'];b=g['box']
            if b is None:continue
            x,y,w,h=b
            values.append(w*h/(g['width']*g['height']) if name=='box_area_fraction' else min(w,h)
                          if name=='minimum_box_pixels' else (x+w/2)/g['width'] if name=='center_x_fraction'
                          else (y+h/2)/g['height'])
        geometries[name]=distribution(values)
    cooccurrence={}
    for a,(av,_) in CONTRASTS.items():
        cooccurrence[a]={}
        for b,(bv,_) in CONTRASTS.items():
            known=[r for r in rows if condition_value(r,a)!='uncertain' and condition_value(r,b)!='uncertain']
            cooccurrence[a][b]=dict(both_positive=sum(condition_value(r,a)==av and condition_value(r,b)==bv for r in known),
                                   both_known_denominator=len(known))
    # Subgroups smaller than15 are count-only, not numerical multi-vs-single comparisons.
    multi=[r for r in rows if (r['face_count'] or 0)>1]
    return dict(all_inputs=summary(rows), primary_eligible=summary(eligible),
        exclusion_count=len(rows)-len(eligible),
        overlapping_exclusion_reasons=dict(Counter(reason for r in rows for reason in exclusion_reasons(r))),
        saved_status_counts=dict(Counter(r['status'] for r in rows)),
        manual_label_frequencies={key:dict(Counter(r['labels'][key] for r in rows)) for key in original.FIELDS},
        multiple_face_summary=summary(multi, errors=False),geometry=geometries,
        geometry_unavailable=sum(r['geometry']['box'] is None for r in rows),
        contrasts=contrasts,cooccurrence=cooccurrence)


def canonical_hash(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def main():
    protocol=original.verify_protocol()
    verification=load(VER/'verification.json');source=Path(verification['safe_copy_path'])
    if original.sha(source)!=verification['source_sha256']:raise ValueError('Validated human export changed')
    obj=load(source);selection=load(BASE/'selection.json')['images']
    labels=original.validate_annotations(obj,[s['sample_id'] for s in selection],protocol['selection_sha256'])
    if obj['reviewer']!='reviewer-1' or obj['complete'] is not True:raise ValueError('Reviewer or completion mismatch')
    prep=load(EXT/'preparation_record.json')
    if original.sha(prep['baseline_backup_path'])!=prep['baseline_backup_sha256']:raise ValueError('Baseline backup changed')
    for sid,h in prep['baseline_label_sha256'].items():
        if canonical_hash(labels[sid])!=h:raise ValueError('Initial65 label/notes changed')
    if any(original.sha(ROOT/p)!=h for p,h in prep['original_code_and_page_sha256'].items()):
        raise ValueError('Original annotation tooling changed')
    geometry_paths={s['sample_id']:BASE/'geometry'/(s['sample_id']+'.json') for s in selection}
    # Pin all labels, extension history, and analysis decisions BEFORE any numeric error join.
    OUT.mkdir(exist_ok=True)
    frozen=OUT/'frozen_annotations.json'
    if frozen.exists():
        if frozen.read_bytes()!=source.read_bytes():raise ValueError('Do not overwrite frozen labels')
    else:frozen.write_bytes(source.read_bytes())
    lock=dict(study='extended_exploratory_development_audit',date='2026-12-06',
        labels_sha256=original.sha(frozen),selection_sha256=original.sha(BASE/'selection.json'),
        original_protocol_sha256=original.sha(BASE/'protocol_lock.json'),
        annotation_verification_sha256=original.sha(VER/'verification.json'),
        extension_preparation_sha256=original.sha(EXT/'preparation_record.json'),
        extension_completion_sha256=original.sha(VER/'completion_event.json'),
        session_ledger_sha256=original.sha(EXT/'session_log.json'),
        script_sha256=original.sha(Path(__file__)),
        geometry_sha256={k:original.sha(p) for k,p in geometry_paths.items()},
        minimum_successes_each_group=15,contrasts=CONTRASTS,
        roll_contrast='requested by user before this analysis; originally annotated separately',
        phases=dict(initial65='N001-N065; incomplete original time-limited study',extension55='N066-N120',combined120='exploratory extended cohort'),
        eligible_rule=protocol['primary_eligibility'],
        example_rule='top5 absolute errors among eligible successful120; descending error then sample_id; top3 multiple-face raw label-prediction differences separately; no substitutions',
        new_inference=False,confidence_intervals=False,causal_tests=False,
        time=dict(initial_user_approx=125,extension_user_approx=75,total_user_approx=200,
                  final_counter=200.5,baseline_export=117.83333333333333,earlier_report=122,earlier_screenshot=126,exact_breaks_unknown=True))
    original.save(OUT/'analysis_input_lock.json',lock)
    # Validate old APPA provenance without constructing any predictor.
    from mivolo_appa_support import contract, MANIFEST
    old_contract_path=ROOT/'artifacts/mivolo_appa_validation_v1/protocol_lock.json'
    if contract()!=load(old_contract_path):raise ValueError('Historical APPA provenance no longer matches')
    if original.sha(old_contract_path)!=protocol['prediction_source_lock_sha256']:raise ValueError('APPA lock differs')
    manifest=list(csv.DictReader(MANIFEST.open(encoding='utf-8-sig',newline='')))
    rows=[]
    for s in selection:
        sid=s['sample_id'];mr=manifest[s['saved_record_index']]
        if mr['file_name']!=s['filename'] or mr['original_sha256']!=s['source_sha256']:
            raise ValueError('Selection/manifest mismatch')
        path=original.DATA/'valid'/s['filename']
        if not path.resolve().is_relative_to((original.DATA/'valid').resolve()) or original.sha(path)!=s['source_sha256']:
            raise ValueError('Original source hash/path differs')
        p=original.read_prediction(s);g=load(geometry_paths[sid])
        if (p['filename']!=s['filename'] or p['source_sha256']!=s['source_sha256'] or
            float(p['real_age'])!=float(mr['real_age']) or float(p['apparent_age'])!=float(mr['apparent_age_avg'])):
            raise ValueError('Saved prediction/real-age provenance mismatch')
        if (g['sample_id']!=sid or g['source_sha256']!=s['source_sha256'] or
            g['protocol_sha256']!=lock['original_protocol_sha256'] or g['face_count']!=p['face_count'] or
            g['detector_count_score_parity'] is not True):raise ValueError('Saved geometry provenance mismatch')
        if p['status'] not in {'prediction_ready','no_face_detected','prediction_failed'}:raise ValueError('Invalid status')
        if not math.isfinite(float(p['real_age'])):raise ValueError('Nonfinite true age')
        if p['status']=='prediction_ready':
            if not math.isfinite(float(p['point_age'])) or not p['face_count']:raise ValueError('Invalid successful point')
            err=abs(float(p['point_age'])-float(p['real_age']))
        else:
            if p['point_age'] is not None:raise ValueError('Unexpected failed point')
            err=None
        rows.append(dict(sample_id=sid,filename=s['filename'],source_sha256=s['source_sha256'],
            phase='initial65' if int(sid[1:])<=65 else 'extension55',
            real_age=float(p['real_age']),point_age=p['point_age'],absolute_error=err,status=p['status'],
            face_count=p['face_count'],inference_error=p['error'],labels=labels[sid],geometry=g))
    if len(rows)!=120 or len({r['sample_id'] for r in rows})!=120:raise ValueError('Incomplete join')
    original.save(OUT/'joined_records.json',rows)  # Local, contains ages and annotations; never publish raw faces.
    phases={'combined120':rows,'initial65':[r for r in rows if r['phase']=='initial65'],
            'extension55':[r for r in rows if r['phase']=='extension55']}
    report={k:phase_analysis(v) for k,v in phases.items()}
    eligible=[r for r in rows if not exclusion_reasons(r) and r['status']=='prediction_ready']
    high=sorted(eligible,key=lambda r:(-r['absolute_error'],r['sample_id']))[:5]
    multi=sorted([r for r in rows if (r['face_count'] or 0)>1 and r['status']=='prediction_ready'],
                 key=lambda r:(-r['absolute_error'],r['sample_id']))[:3]
    def example(r):
        return dict(sample_id=r['sample_id'],phase=r['phase'],real_age=r['real_age'],point_age=r['point_age'],
            absolute_label_prediction_difference=r['absolute_error'],face_count=r['face_count'],
            labels={k:v for k,v in r['labels'].items() if k!='notes'},
            target_identity_verified=False,causal_claim=False)
    original.save(OUT/'results.json',dict(phases=report,top5_eligible_examples=[example(r) for r in high],
        top3_multi_face_ambiguous_examples=[example(r) for r in multi],
        input_lock_sha256=original.sha(OUT/'analysis_input_lock.json'),
        joined_images=120,unmatched_ids=0,missing_records=0,new_age_predictions=0,new_detector_runs=0,
        original65_labels_preserved=True,second_reviewer_completed=False))
    # Output flattened data tables suitable for independent review, with stable IDs.
    with (OUT/'joined_records.csv').open('w',encoding='utf-8-sig',newline='') as f:
        names=['sample_id','phase','real_age','point_age','absolute_error','status','face_count','eligible']+list(original.FIELDS)
        writer=csv.DictWriter(f,fieldnames=names);writer.writeheader()
        for r in rows:writer.writerow({**{k:r[k] for k in names if k in r and k not in original.FIELDS},
            'eligible':not exclusion_reasons(r),**{k:r['labels'][k] for k in original.FIELDS}})
    print(json.dumps({k:dict(all=v['all_inputs'],eligible=v['primary_eligible'],excluded=v['exclusion_count'],
         supported={c:dict(n_yes=x['condition_group']['successful'],n_no=x['reference_group']['successful'],
            mae_yes=x['condition_group']['mae'],mae_no=x['reference_group']['mae'],delta=x['mae_difference_years'])
            for c,x in v['contrasts'].items() if x['supported']}) for k,v in report.items()},indent=2))


if __name__=='__main__':main()
