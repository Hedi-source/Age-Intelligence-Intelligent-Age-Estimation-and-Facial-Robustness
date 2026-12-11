"""Preregistered consistency and illustration selection; pure saved-record analysis only."""
from collections import defaultdict
import hashlib
import math
import numpy as np
from age_intelligence.evaluation.final_mivolo_metrics import interval_values
from age_intelligence.inference.mivolo_predictor import age_band

GAPS=['same_recorded_age','over_0_to_2','over_2_to_5','over_5']
EXAMPLE_COUNTS={'outcome_blind_sample':5,'small_age_error':3,'large_age_error':3,
                'age_group_mismatch':3,'no_face_detected':3,'prediction_failed':3,'interval_90_miss':3}


def keyed_rank(category,row):
    value='|'.join(['2026','challenge7-examples-v1',category,row['subject_id'],row['filename']])
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def validate_rows(rows):
    if len({r['filename'] for r in rows})!=len(rows):raise ValueError('Duplicate analysis filename')
    for r in rows:
        if not r['subject_id'] or not math.isfinite(float(r['age'])):raise ValueError('Invalid subject/target')
        if r['status'] not in {'prediction_ready','no_face_detected','prediction_failed'}:raise ValueError('Unknown status')
        if r['status']=='prediction_ready' and not math.isfinite(float(r['point_age'])):raise ValueError('Nonfinite successful age')


def example_selection(rows):
    """Primary cohort ONLY; labels/errors select fixed eligible sets, hash selects within sets."""
    validate_rows(rows)
    if len({r['subject_id'] for r in rows})!=len(rows):raise ValueError('Illustrations require one fixed image per identity')
    def eligible(category,r):
        success=r['status']=='prediction_ready'
        if category=='outcome_blind_sample':return True
        if category in ['no_face_detected','prediction_failed']:return r['status']==category
        if not success:return False
        error=abs(r['point_age']-r['age'])
        if category=='small_age_error':return error<=3.
        if category=='large_age_error':return error>=10.
        if category=='interval_90_miss':return not interval_values(r,'90')['covered']
        true,pred=age_band(r['age']),age_band(r['point_age'])
        return true is not None and pred is not None and true!=pred
    result={}
    for category,count in EXAMPLE_COUNTS.items():
        pool=[r for r in rows if eligible(category,r)]
        selected=sorted(pool,key=lambda r:(keyed_rank(category,r),r['subject_id'],r['filename']))[:count]
        result[category]=dict(eligible_count=len(pool),requested=count,selected_count=len(selected),
            shortfall=count-len(selected),records=[dict(subject_id=r['subject_id'],filename=r['filename'],
                status=r['status'],true_age=r['age'],point_age=r['point_age'],
                absolute_error=abs(r['point_age']-r['age']) if r['status']=='prediction_ready' else None,
                true_age_group=age_band(r['age']),predicted_age_group=age_band(r['point_age']) if r['status']=='prediction_ready' else None,
                interval_membership={level:bool(interval_values(r,level)['covered']) for level in ['80','90']} if r['status']=='prediction_ready' else None,
                selection_key=keyed_rank(category,r)) for r in selected])
    return dict(selection='fixed eligibility then SHA256 ranking, no manual substitutions',
        categories=result,category_overlap_allowed=True,local_manifest_only=True,
        statistical_representativeness_claim=False,public_face_redistribution_authorized=False)


def consistency_analysis(rows,bootstrap=5000):
    validate_rows(rows)
    grouped=defaultdict(list)
    for r in rows:grouped[r['subject_id']].append(r)
    per_id=[];pooled={g:[] for g in ['all_pairs']+GAPS}
    for subject,images in sorted(grouped.items()):
        valid=sorted([r for r in images if r['status']=='prediction_ready'],key=lambda r:(r['age'],r['filename']))
        item=dict(subject_id=subject,input_images=len(images),successful_images=len(valid),
            all_image_age_span_years=float(max(r['age'] for r in images)-min(r['age'] for r in images)),
            successful_age_span_years=float(valid[-1]['age']-valid[0]['age']) if valid else None,
            possible_input_pairs=len(images)*(len(images)-1)//2,successful_pairs=len(valid)*(len(valid)-1)//2)
        if len(valid)>=2:
            age=np.array([r['age'] for r in valid]);point=np.array([r['point_age'] for r in valid])
            residual=point-age;i,j=np.triu_indices(len(valid),1)
            gaps=age[j]-age[i];tracking=abs((point[j]-point[i])-gaps)
            item['residual_std_ddof1_years']=float(np.std(residual,ddof=1))
            masks={'all_pairs':np.ones(len(gaps),dtype=bool),'same_recorded_age':gaps==0,
                'over_0_to_2':(gaps>0)&(gaps<=2),'over_2_to_5':(gaps>2)&(gaps<=5),'over_5':gaps>5}
            item['pair_metrics']={}
            for group,mask in masks.items():
                values=tracking[mask]
                item['pair_metrics'][group]=dict(pair_count=len(values),mean_tracking_error_years=float(values.mean()) if len(values) else None)
                if len(values):pooled[group].append(values)
        else:item.update(residual_std_ddof1_years=None,pair_metrics={})
        per_id.append(item)
    rng=np.random.default_rng(2026)
    def identity_summary(values):
        a=np.array([v for v in values if v is not None],dtype=float)
        if not len(a):return dict(eligible_identities=0,mean=None,median=None,p90=None,bootstrap95=None)
        ci=None
        if bootstrap and len(a)>=2:
            draws=rng.integers(0,len(a),size=(bootstrap,len(a)))
            ci=np.quantile(a[draws].mean(axis=1),[.025,.975]).tolist()
        return dict(eligible_identities=len(a),mean=float(a.mean()),median=float(np.median(a)),
                    p90=float(np.quantile(a,.9)),bootstrap95=ci)
    groups={}
    for group in ['all_pairs']+GAPS:
        a=np.concatenate(pooled[group]) if pooled[group] else np.array([])
        groups[group]=dict(successful_pairs=len(a),identity_macro=identity_summary([
            r['pair_metrics'].get(group,{}).get('mean_tracking_error_years') for r in per_id]),
            pair_weighted_mean=float(a.mean()) if len(a) else None,
            pair_weighted_median=float(np.median(a)) if len(a) else None,
            pair_weighted_p90=float(np.quantile(a,.9)) if len(a) else None)
    def distribution(values):
        a=np.array(values);return dict(min=float(a.min()),median=float(np.median(a)),p90=float(np.quantile(a,.9)),max=float(a.max())) if len(a) else None
    return dict(inputs=len(rows),identities=len(per_id),
        identities_with_at_least_two_predictions=sum(r['successful_images']>=2 for r in per_id),
        identities_not_evaluable=sum(r['successful_images']<2 for r in per_id),
        possible_input_pairs=sum(r['possible_input_pairs'] for r in per_id),successful_pairs=sum(r['successful_pairs'] for r in per_id),
        image_count_per_identity=distribution([r['input_images'] for r in per_id]),
        recorded_age_span_per_identity=distribution([r['all_image_age_span_years'] for r in per_id]),
        residual_std_identity_macro=identity_summary([r['residual_std_ddof1_years'] for r in per_id]),
        age_gap_groups=groups,bootstrap_draws=bootstrap,bootstrap_seed=2026,
        independent_pair_count_claim=False,natural_condition_labels_available=False,
        difference_interval_calibrated=False,per_identity_local_records=per_id)
