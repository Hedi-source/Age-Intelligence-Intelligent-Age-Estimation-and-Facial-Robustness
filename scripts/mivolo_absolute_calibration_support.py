"""Pure validation and absolute-residual interval routines; no data access."""
from fractions import Fraction
import math
from pathlib import Path
import unicodedata
import numpy as np

PIPELINE = dict(model='MiVOLO V2 FP32 CPU', point_decoder='raw_scalar_times_122_plus_61_no_clipping',
    orientation='pillow_exif_transpose', input_color='RGB_uint8', detector_color='BGR',
    detector='YuNet2023mar', detector_threshold=.6, nms_threshold=.3, top_k=5000, max_detection_side=1280,
    face_selection='largest_box_area', crop='square_max_dimension_margin0_black_boundary_pad',
    age_preprocess='official384_letterbox_ImageNet_RGB', missing_body='official_normalized_black',
    torch_threads=4, torch_interop_threads=2)


def canonical(s):
    return unicodedata.normalize('NFC', s).strip().casefold()


def check_rows(rows, n=90):
    if len(rows) != n:
        raise ValueError('Exactly the frozen calibration count is required')
    for column in ['subject_id', 'filename', 'sha256']:
        values = [r[column] for r in rows]
        if any(not v or v != v.strip() for v in values) or len(set(values)) != n:
            raise ValueError('Blank or duplicate calibration identity/file/hash')
    if len({canonical(r['subject_id']) for r in rows}) != n:
        raise ValueError('Canonical calibration identity collision')
    for row in rows:
        p = Path(row['filename'])
        if p.is_absolute() or p.name != row['filename'] or '..' in p.parts:
            raise ValueError('Unsafe calibration path')
        if len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256']):
            raise ValueError('Malformed image hash')
        age = float(row['age'])
        if not math.isfinite(age) or not 0 <= age <= 120:
            raise ValueError('Calibration target outside frozen support')


def audit_ids(calibration, development, locked, counts=(90,115,362)):
    sets = []
    for ids, count in zip([calibration, development, locked], counts):
        normalized = [canonical(s) for s in ids]
        if any(not s for s in normalized) or len(normalized) != count or len(set(normalized)) != count:
            raise ValueError('Unexpected identity count or alias collision')
        sets.append(set(normalized))
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError('Identity overlap across protected roles')
    return dict(calibration_identities=counts[0], development_identities=counts[1],
                locked_test_metadata_identities=counts[2], parsed_identity_overlap=0,
                alias_resolution_guaranteed=False, final_test_images_or_labels_accessed=False)


def absolute_fit(ages, points, coverage):
    ages, points = np.asarray(ages, dtype=float), np.asarray(points, dtype=float)
    if ages.ndim != 1 or ages.shape != points.shape or not len(ages) or not np.isfinite(ages).all() or not np.isfinite(points).all():
        raise ValueError('Invalid paired finite calibration data')
    level = Fraction(str(coverage))
    if not 0 < level < 1:
        raise ValueError('Invalid coverage')
    rank = math.ceil((len(ages)+1)*level)
    if rank > len(ages):
        raise ValueError('Insufficient calibration size for finite radius')
    q = float(np.sort(abs(ages-points))[rank-1])
    return dict(target_coverage=float(level), calibration_count=len(ages), order_statistic_rank_1_based=rank,
                radius_years=q, score='absolute_real_age_minus_native_point_age', support=[0.,120.])


def intervals(points, q, bounded=True):
    points = np.asarray(points, dtype=float)
    if points.ndim != 1 or not np.isfinite(points).all() or not math.isfinite(q) or q < 0:
        raise ValueError('Invalid prediction/radius')
    lo, hi = points-q, points+q
    if bounded:
        lo, hi = np.maximum(0.,lo), np.minimum(120.,hi)
    empty = lo > hi
    return lo, hi, empty


def interval_diagnostics(ages, points, q, bounded=True):
    ages = np.asarray(ages, dtype=float)
    lo, hi, empty = intervals(points, q, bounded)
    if ages.shape != lo.shape or not len(ages) or not np.isfinite(ages).all():
        raise ValueError('Invalid diagnostic target')
    covered = (~empty) & (ages >= lo) & (ages <= hi)
    widths = np.where(empty,0.,hi-lo)
    def widths_summary(v):
        return dict(mean_width_years=float(v.mean()), median_width_years=float(np.median(v)),
                    p90_width_years=float(np.quantile(v,.9))) if len(v) else None
    return dict(count=len(ages), covered_count=int(covered.sum()), coverage=float(covered.mean()),
                **widths_summary(widths), empty_count=int(empty.sum()), nonempty_count=int((~empty).sum()),
                nonempty_rate=float((~empty).mean()), nonempty_only_width=widths_summary(widths[~empty]),
                interpretation='in_sample_calibration_fit_diagnostic_not_independent_coverage')
