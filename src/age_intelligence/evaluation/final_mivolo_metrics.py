"""Frozen cohort metrics; synthetic-testable and independent of file/dataset loading."""
from collections import Counter,defaultdict
import math
import numpy as np
from age_intelligence.inference.mivolo_predictor import age_band,RADII

BANDS=['0-12','13-19','20-39','40-59','60+']


def classification(rows,conditional=False):
    matrix=np.zeros((5,6),dtype=int);ineligible=0
    for r in rows:
        true=age_band(r['age']);pred=age_band(r['point_age']) if r['status']=='prediction_ready' else None
        if true is None:ineligible+=1;continue
        if conditional and pred is None:continue
        matrix[BANDS.index(true),BANDS.index(pred) if pred is not None else 5]+=1
    support=matrix.sum(axis=1);tp=np.diag(matrix[:,:5]).astype(float)
    precision=np.divide(tp,matrix[:,:5].sum(axis=0),out=np.zeros(5),where=matrix[:,:5].sum(axis=0)>0)
    recall=np.divide(tp,support,out=np.zeros(5),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(5),where=precision+recall>0)
    return dict(true_classes=BANDS,predicted_columns=BANDS+['unavailable'],confusion_matrix=matrix.tolist(),
        count=int(support.sum()),out_of_domain_true_labels=ineligible,zero_division=0,
        accuracy=float(tp.sum()/support.sum()) if support.sum() else None,
        per_class={b:dict(support=int(support[i]),precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i])) for i,b in enumerate(BANDS)},
        macro_fixed_five=dict(precision=float(precision.mean()),recall=float(recall.mean()),f1=float(f1.mean())),
        weighted={key:float(np.average(values,weights=support)) if support.sum() else None for key,values in [('precision',precision),('recall',recall),('f1',f1)]})


def interval_values(r,level,bounded=True):
    if r['status']!='prediction_ready':return None
    point=r['point_age'];q=RADII[level];lo,hi=point-q,point+q
    if bounded:lo,hi=max(0.,lo),min(120.,hi)
    empty=lo>hi
    return dict(covered=not empty and lo<=r['age']<=hi,empty=empty,width=0. if empty else hi-lo)


def wilson(covered,n):
    if not n:return None
    z=1.959963984540054;p=covered/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-radius,center+radius]


def interval_metrics(rows,level,bounded=True,primary=False):
    values=[v for r in rows if (v:=interval_values(r,level,bounded)) is not None]
    widths=np.asarray([v['width'] for v in values]);nonempty=np.asarray([v['width'] for v in values if not v['empty']])
    count=sum(v['covered'] for v in values)
    def width_summary(a):
        return dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9))) if len(a) else None
    return dict(target_coverage=int(level)/100,inputs=len(rows),available_count=len(values),unavailable_count=len(rows)-len(values),
        covered_count=count,coverage_all_inputs=count/len(rows) if rows else None,
        coverage_conditional_available=count/len(values) if values else None,
        empty_count=sum(v['empty'] for v in values),nonempty_rate=sum(not v['empty'] for v in values)/len(values) if values else None,
        full_width_available_years=width_summary(widths),full_width_nonempty_years=width_summary(nonempty),
        wilson95_all_inputs=wilson(count,len(rows)) if primary else None,
        wilson95_conditional=wilson(count,len(values)) if primary else None)


def summarize(rows,primary=False,bootstrap=5000):
    if not rows or len({r['filename'] for r in rows})!=len(rows):raise ValueError('Empty/duplicate cohort')
    groups=defaultdict(list)
    for r in rows:
        if r['status'] not in {'prediction_ready','no_face_detected','prediction_failed'} or not np.isfinite(r['age']):raise ValueError('Invalid outcome')
        if r['status']=='prediction_ready' and (not np.isfinite(r['point_age']) or not r.get('face_count',0)):raise ValueError('Invalid successful prediction')
        groups[r['subject_id']].append(r)
    if primary and any(len(g)!=1 for g in groups.values()):raise ValueError('Primary cohort must have one image per identity')
    errors=[abs(r['age']-r['point_age']) for r in rows if r['status']=='prediction_ready']
    per_id=[np.mean([abs(r['age']-r['point_age']) for r in g if r['status']=='prediction_ready']) for g in groups.values() if any(r['status']=='prediction_ready' for r in g)]
    result=dict(inputs=len(rows),identities=len(groups),status_counts=dict(Counter(r['status'] for r in rows)),
        detected_count=sum(bool(r.get('face_count',0)) for r in rows),
        detection_rate=sum(bool(r.get('face_count',0)) for r in rows)/len(rows),
        detection_not_completed=sum(r.get('face_count') is None for r in rows),
        multiple_face_count=sum((r.get('face_count') or 0)>1 for r in rows),
        successful_prediction_count=len(errors),prediction_success_rate=len(errors)/len(rows),
        identities_with_prediction=len(per_id),identities_without_prediction=len(groups)-len(per_id),
        image_mae=float(np.mean(errors)) if errors else None,identity_macro_mae=float(np.mean(per_id)) if per_id else None,
        point_outside_domain_count=sum(r['status']=='prediction_ready' and not 0<=r['point_age']<=120 for r in rows),
        target_outside_domain_count=sum(not 0<=r['age']<=120 for r in rows),
        classification_end_to_end=classification(rows),classification_conditional=classification(rows,True),
        intervals={level:{'raw':interval_metrics(rows,level,False,primary),'bounded':interval_metrics(rows,level,True,primary)} for level in ['80','90']})
    result['by_real_age_band']={}
    for band in BANDS:
        selected=[r for r in rows if age_band(r['age'])==band]
        er=[abs(r['age']-r['point_age']) for r in selected if r['status']=='prediction_ready']
        result['by_real_age_band'][band]=dict(inputs=len(selected),successful_predictions=len(er),
            image_mae=float(np.mean(er)) if er else None,classification=classification(selected),
            intervals={level:interval_metrics(selected,level,True,primary) for level in ['80','90']})
    if bootstrap and per_id:
        group_list=list(groups.values());count=np.array([len(g) for g in group_list])
        success=np.array([sum(r['status']=='prediction_ready' for r in g) for g in group_list])
        sums=np.array([sum(abs(r['age']-r['point_age']) for r in g if r['status']=='prediction_ready') for g in group_list])
        means=np.divide(sums,success,out=np.full(len(groups),np.nan),where=success>0)
        draws=np.random.default_rng(2026).integers(0,len(groups),size=(bootstrap,len(groups)))
        denom=success[draws].sum(axis=1)
        def ci(v):
            valid=v[np.isfinite(v)];return np.quantile(valid,[.025,.975]).tolist() if len(valid) else None
        with np.errstate(invalid='ignore',divide='ignore'):
            stats=dict(image_mae=ci(sums[draws].sum(axis=1)/denom),identity_macro_mae=ci(np.nanmean(means[draws],axis=1)))
            for level in ['80','90']:
                covered=np.array([sum(bool((v or {}).get('covered')) for r in g for v in [interval_values(r,level)]) for g in group_list])
                stats['coverage_all_'+level]=ci(covered[draws].sum(axis=1)/count[draws].sum(axis=1))
                stats['coverage_conditional_'+level]=ci(covered[draws].sum(axis=1)/denom)
        result['identity_cluster_bootstrap95']=dict(draws=bootstrap,seed=2026,intervals=stats)
    return result
