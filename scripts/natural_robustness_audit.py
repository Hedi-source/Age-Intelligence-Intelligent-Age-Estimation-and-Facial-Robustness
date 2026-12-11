"""Bounded, blinded APPA development annotation; reuse saved age predictions only."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
OUT = ROOT / 'artifacts/natural_robustness_audit_v1'
APP = ROOT / 'scripts/natural_robustness_annotation.html'
DATA = ROOT / 'datasets/APPA-REAL/appa-real-release'
PRED = ROOT / 'artifacts/mivolo_appa_validation_v1/records'
FIELDS = {
    'glasses': ['visible', 'no', 'uncertain'],
    'facial_hair': ['visible', 'no', 'uncertain'],
    'pose': ['near_frontal', 'clearly_nonfrontal', 'uncertain'],
    'roll': ['visible', 'no', 'uncertain'],
    'expression': ['approximately_neutral', 'visibly_nonneutral', 'uncertain'],
    'occlusion': ['visible', 'no', 'uncertain'],
    'exposure': ['detail_loss', 'ordinary', 'uncertain'],
    'background': ['plain', 'busy', 'uncertain'],
    'manual_face_presence': ['yes', 'no', 'uncertain'],
    'target_ambiguity': ['no_obvious_ambiguity', 'uncertain'],
}
CONTRASTS = {
    'glasses': ('visible', 'no'), 'facial_hair': ('visible', 'no'),
    'pose': ('clearly_nonfrontal', 'near_frontal'),
    'expression': ('visibly_nonneutral', 'approximately_neutral'),
    'occlusion': ('visible', 'no'), 'exposure': ('detail_loss', 'ordinary'),
    'background': ('busy', 'plain'),
    'small_area': ('yes', 'no'), 'off_center': ('yes', 'no'),
    'small_pixels': ('yes', 'no'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != obj:
            raise ValueError(f'Preserve existing immutable file; mismatch: {path.name}')
        return
    temp = path.with_suffix('.tmp')
    temp.write_text(s, encoding='utf-8')
    temp.replace(path)


def rank(name, key='2026|natural-condition-audit-v1|'):
    return hashlib.sha256((key + name).encode('utf-8')).hexdigest()


def select(rows):
    if len(rows) != 1500 or len({r['file_name'] for r in rows}) != 1500:
        raise ValueError('Expected exact 1500-image development list')
    for r in rows:
        if Path(r['file_name']).name != r['file_name'] or '..' in Path(r['file_name']).parts:
            raise ValueError('Unsafe filename')
    return sorted(rows, key=lambda r: (rank(r['file_name']), r['file_name']))[:120]


def prepare():
    from mivolo_appa_support import MANIFEST, PINS, contract
    from age_intelligence.inference.mivolo_predictor import load_binding
    load_binding()  # No construction of an age model and no data inference.
    if sha(MANIFEST) != PINS['manifest']:
        raise ValueError('Original development list changed')
    existing = ROOT / 'artifacts/mivolo_appa_validation_v1/protocol_lock.json'
    if contract() != json.loads(existing.read_text()):
        raise ValueError('Existing APPA scientific provenance changed')
    rows = list(csv.DictReader(io.StringIO(MANIFEST.read_text(encoding='utf-8-sig'))))
    chosen = select(rows)
    ids = {r['file_name']: i for i, r in enumerate(rows)}
    selection = [dict(sample_id=f'N{i+1:03d}', filename=r['file_name'],
                      source_sha256=r['original_sha256'], saved_record_index=ids[r['file_name']],
                      selection_key=rank(r['file_name'])) for i, r in enumerate(chosen)]
    # Freeze filenames BEFORE reading selected saved prediction records or images.
    save(OUT / 'selection.json', dict(method='fixed SHA256 rank; first120 of pinned1500',
                                    manifest_sha256=sha(MANIFEST), images=selection))
    selection_sha = sha(OUT / 'selection.json')
    second = sorted(selection, key=lambda r: rank(r['filename'], '2026|natural-review24-v1|'))[:24]
    protocol = dict(selection_sha256=selection_sha,
        plan_sha256=sha(ROOT / 'docs/natural_robustness_limited_plan.md'),
        analysis_source_sha256=sha(Path(__file__)), annotation_app_sha256=sha(APP),
        fields=FIELDS, contrasts=CONTRASTS, minimum_successes_each_compared_group=15,
        primary_eligibility='saved face_count==1 and manual_face_presence==yes and no_obvious_ambiguity',
        geometry_cutoffs=dict(area_fraction_lt=.1, center_outside=[.25,.75,.25,.75], min_box_dimension_lt=64),
        geometry_area='raw unchanged-detector box width*height / original image area',
        geometry_center='raw unchanged-detector box center divided by original dimensions; boundary is inside',
        reviewer24_ids=[r['sample_id'] for r in second],
        human_budget_minutes=120, lightweight_cpu_budget_seconds=900,
        prediction_source_lock_sha256=sha(existing), independent_evidence=False,
        primary_metric='real_age_absolute_error', statistical_tests=False,
        condition_labels_before_error_join=True)
    save(OUT / 'protocol_lock.json', protocol)
    pins = {}
    for s in selection:
        p = PRED / f"{s['saved_record_index']:04d}.json"
        r = json.loads(p.read_text())
        if r['filename'] != s['filename'] or r['source_sha256'] != s['source_sha256']:
            raise ValueError('Saved development prediction mismatch')
        pins[s['sample_id']] = sha(p)
    save(OUT / 'saved_prediction_hashes.json', pins)
    print('Selection frozen: 120; protocol frozen; no condition labels or age errors exposed.')


def geometry():
    import base64
    import numpy as np
    from PIL import Image, ImageOps
    from age_intelligence.inference.face_detection import YuNetFaceDetector
    protocol = verify_protocol()
    detector = YuNetFaceDetector(ROOT / 'artifacts/models/face_detection_yunet_2023mar.onnx', score_threshold=.6)
    assert (detector.nms_threshold, detector.top_k, detector.MAX_DETECTION_SIDE) == (.3, 5000, 1280)
    started = time.monotonic()
    selection = json.loads((OUT / 'selection.json').read_text())['images']
    displays = []
    for s in selection:
        if time.monotonic() - started > 900:
            raise RuntimeError('Lightweight budget exceeded; preserve partial geometry')
        target = OUT / 'geometry' / (s['sample_id'] + '.json')
        path = DATA / 'valid' / s['filename']
        if sha(path) != s['source_sha256']:
            raise ValueError('Original selected image differs')
        with Image.open(path) as image:
            im = ImageOps.exif_transpose(image).convert('RGB')
        if target.exists():
            g = json.loads(target.read_text())
            if g['source_sha256'] != s['source_sha256'] or g['protocol_sha256'] != sha(OUT/'protocol_lock.json'):
                raise ValueError('Incompatible cached geometry')
        else:
            faces = detector.detect(np.asarray(im, dtype=np.uint8))
            r = read_prediction(s)
            if len(faces) != r['face_count']:
                raise ValueError('Unchanged-detector count parity failed')
            if faces and abs(faces[0].score - float(r['detector_score'])) > 1e-5:
                raise ValueError('Unchanged-detector score parity failed')
            box = [faces[0].x, faces[0].y, faces[0].width, faces[0].height] if faces else None
            g = dict(sample_id=s['sample_id'], source_sha256=s['source_sha256'],
                     protocol_sha256=sha(OUT/'protocol_lock.json'), width=im.width, height=im.height,
                     face_count=len(faces), box=box, detector_count_score_parity=True)
            save(target, g)
        # A local rescaled display preserves the full original scene and aspect ratio.
        # Geometry is computed above at ORIGINAL resolution, never from this preview.
        im.thumbnail((1200, 1200))
        buf = io.BytesIO(); im.save(buf, format='JPEG', quality=94)
        normalized = [g['box'][0]/g['width'], g['box'][1]/g['height'],
                      g['box'][2]/g['width'], g['box'][3]/g['height']] if g['box'] else None
        displays.append(dict(id=s['sample_id'], image='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),
                             box=normalized, face_count=g['face_count'], original_uri=path.as_uri()))
    blinded = dict(selection_sha256=protocol['selection_sha256'], images=displays,
                   fields=FIELDS, reviewer24_ids=protocol['reviewer24_ids'])
    # Never embed true/predicted age, saved status, residual, intervals or metric groups.
    html = APP.read_text(encoding='utf-8').replace('__BLINDED_DATA__', json.dumps(blinded, ensure_ascii=False))
    (OUT / 'annotate.html').write_text(html, encoding='utf-8')
    review_data = dict(blinded, images=[r for r in displays if r['id'] in protocol['reviewer24_ids']],
                       review_only=True)
    (OUT / 'review24.html').write_text(APP.read_text(encoding='utf-8').replace(
        '__BLINDED_DATA__', json.dumps(review_data, ensure_ascii=False)), encoding='utf-8')
    save(OUT / 'geometry_receipt.json', dict(images=len(displays), detector_only=True,
         new_age_predictions=0, detector_parity=True, selection_sha256=protocol['selection_sha256']))
    print('Blinded offline annotation page:', OUT/'annotate.html')


def verify_protocol():
    p = json.loads((OUT / 'protocol_lock.json').read_text())
    if (p['selection_sha256'] != sha(OUT/'selection.json') or
        p['analysis_source_sha256'] != sha(Path(__file__)) or p['annotation_app_sha256'] != sha(APP) or
        p['plan_sha256'] != sha(ROOT/'docs/natural_robustness_limited_plan.md')):
        raise ValueError('Frozen natural-audit source or selection changed')
    return p


def read_prediction(s):
    path = PRED / f"{s['saved_record_index']:04d}.json"
    pins = json.loads((OUT/'saved_prediction_hashes.json').read_text())
    if sha(path) != pins[s['sample_id']]:
        raise ValueError('Saved age prediction changed')
    return json.loads(path.read_text())


def validate_annotations(obj, ids, selection_sha, role='primary'):
    if obj.get('selection_sha256') != selection_sha or obj.get('blinding_confirmed') is not True:
        raise ValueError('Wrong selection or unconfirmed blinding')
    if obj.get('role') != role or not str(obj.get('reviewer','')).strip():
        raise ValueError('Correct reviewer role and identifier required')
    rows = obj.get('annotations', [])
    if len(rows) != len(ids) or {r['sample_id'] for r in rows} != set(ids):
        raise ValueError('All fixed images required; retain incomplete audit rather than analyze a convenience subset')
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate annotations')
    for r in rows:
        if any(r.get(k) not in choices for k, choices in FIELDS.items()):
            raise ValueError('Missing/invalid explicit condition choice')
        if not isinstance(r.get('notes',''), str) or len(r.get('notes','')) > 2000:
            raise ValueError('Invalid annotation notes')
    return {r['sample_id']:r for r in rows}


def stats(rows):
    import numpy as np
    success = [r for r in rows if r['status']=='prediction_ready']
    errors = [abs(r['point_age']-r['real_age']) for r in success]
    def band(age):
        return '0-12' if age<13 else '13-19' if age<20 else '20-39' if age<40 else '40-59' if age<60 else '60+'
    return dict(inputs=len(rows), detected=sum((r.get('face_count') or 0)>0 for r in rows),
        successful=len(success), no_face=sum(r['status']=='no_face_detected' for r in rows),
        inference_failure=sum(r['status']=='prediction_failed' for r in rows),
        age_group_composition={b:sum(band(r['real_age'])==b for r in rows) for b in ['0-12','13-19','20-39','40-59','60+']},
        mae=float(np.mean(errors)) if errors else None,
        median_absolute_error=float(np.median(errors)) if errors else None,
        p90_absolute_error=float(np.quantile(errors,.9)) if errors else None)


def comparisons(rows, labels, geom):
    eligible = [r for r in rows if r['face_count']==1 and
        labels[r['sample_id']]['manual_face_presence']=='yes' and
        labels[r['sample_id']]['target_ambiguity']=='no_obvious_ambiguity']
    reports = {}
    for key, (condition, reference) in CONTRASTS.items():
        values = {}
        for r in rows:
            sid=r['sample_id'];g=geom[sid];box=g['box']
            if key not in ['small_area','off_center','small_pixels']:
                values[sid]=labels[sid][key]
            elif box is None:
                values[sid]='uncertain'
            else:
                x,y,w,h=box
                test = w*h/(g['width']*g['height']) < .1 if key=='small_area' else (
                    not (.25 <= (x+w/2)/g['width'] <= .75 and .25 <= (y+h/2)/g['height'] <= .75)
                    if key=='off_center' else min(w,h)<64)
                values[sid]='yes' if test else 'no'
        left=stats([r for r in eligible if values[r['sample_id']]==condition])
        right=stats([r for r in eligible if values[r['sample_id']]==reference])
        supported=min(left['successful'],right['successful'])>=15
        delta=left['mae']-right['mae'] if supported else None
        if not supported:
            for group in [left,right]:
                for metric in ['mae','median_absolute_error','p90_absolute_error']:
                    group[metric]=None
        reports[key]=dict(condition=condition,reference=reference,
            all120_label_counts={v:sum(x==v for x in values.values()) for v in [condition,reference,'uncertain']},
            eligible_uncertain=sum(values[r['sample_id']]=='uncertain' for r in eligible),
            condition_group=left,reference_group=right,supported=supported,
            mean_error_difference_years=delta,
            numeric_contrast_interpretable=False if not supported else 'descriptive_only_noncausal')
    return dict(all120=stats(rows),single_face_unambiguous=stats(eligible),
        multiple_face_cases=stats([r for r in rows if (r['face_count'] or 0)>1]),
        excluded_from_contrasts=len(rows)-len(eligible),conditions=reports)


def analyze(path, review_path=None):
    p=verify_protocol();selection=json.loads((OUT/'selection.json').read_text())['images']
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    labels=validate_annotations(obj,[s['sample_id'] for s in selection],p['selection_sha256'])
    # Freeze human labels before joining ANY saved numeric age/errors.
    save(OUT/'frozen_primary_annotations.json',obj)
    save(OUT/'annotation_freeze_receipt.json',dict(labels_sha256=sha(OUT/'frozen_primary_annotations.json'),
        protocol_sha256=sha(OUT/'protocol_lock.json'), selection_sha256=p['selection_sha256']))
    agreement=None
    if review_path is not None:
        review=json.loads(review_path.read_text(encoding='utf-8-sig'))
        second=validate_annotations(review,p['reviewer24_ids'],p['selection_sha256'],'secondary')
        if (review['reviewer']==obj['reviewer'] or review.get('independent_review_confirmed') is not True):
            raise ValueError('Actual different independent reviewer required')
        save(OUT/'frozen_secondary_annotations.json',review)
        agreement={key:dict(images=24,exact_agreement_count=sum(labels[sid][key]==second[sid][key] for sid in second),
            unresolved_disagreements=sum(labels[sid][key]!=second[sid][key] for sid in second),
            either_uncertain=sum('uncertain' in [labels[sid][key],second[sid][key]] for sid in second)) for key in FIELDS}
    geom={s['sample_id']:json.loads((OUT/'geometry'/(s['sample_id']+'.json')).read_text()) for s in selection}
    rows=[dict(read_prediction(s),sample_id=s['sample_id']) for s in selection]
    report=comparisons(rows,labels,geom)
    report.update(selection_sha256=p['selection_sha256'],primary_labels_sha256=sha(OUT/'frozen_primary_annotations.json'),
        single_human_rater=review_path is None,second_reviewer_completed=review_path is not None,
        reviewer24_agreement=agreement,primary_labels_not_replaced_by_review=True,independent_test=False,
        annotation_minutes_reported=obj.get('active_minutes'),new_age_inference=0,
        no_confidence_intervals=True,minimum_per_group=15)
    save(OUT/'condition_results.json',report)
    print('Frozen-label development analysis saved:', OUT/'condition_results.json')
    print('No automatic public scientific claims; inspect support and confounding before reporting.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','geometry','analyze'],required=True)
    parser.add_argument('--annotations',type=Path)
    parser.add_argument('--review-annotations',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='geometry':geometry()
    else:
        if args.annotations is None:parser.error('--annotations required')
        analyze(args.annotations,args.review_annotations)


if __name__=='__main__':main()
