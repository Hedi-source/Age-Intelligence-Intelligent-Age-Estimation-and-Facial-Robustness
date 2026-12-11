"""Small identity-aware risk regressions and development metrics; no file I/O."""
import numpy as np

SEED = 20261201
LAMBDAS = (.1, 1., 10., 100.)
FEATURE_SETS = {'age': [0, 1], 'quality': list(range(2, 8)), 'age_quality': list(range(8))}
RETENTION = np.array([.25, .5, .75, .9, 1.])


def folds(ids, k, seed=SEED):
    unique = np.asarray(sorted(set(ids)))
    if len(unique) < k:
        raise ValueError('Insufficient identities')
    np.random.default_rng(seed).shuffle(unique)
    return [part.tolist() for part in np.array_split(unique, k)]


def identity_weights(ids):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def fit(x, y, ids, kind, penalty=1.):
    weights = identity_weights(ids)
    if kind == 'constant':
        return {'kind': kind, 'mean': float(np.average(y, weights=weights))}
    columns = FEATURE_SETS[kind]
    z = x[:, columns]
    mean = np.average(z, axis=0, weights=weights)
    scale = np.sqrt(np.average((z-mean)**2, axis=0, weights=weights))
    scale = np.maximum(scale, 1e-8)
    design = np.column_stack([np.ones(len(z)), (z-mean)/scale])
    regularizer = np.diag([0.] + [penalty]*len(columns))
    coef = np.linalg.solve(design.T @ (weights[:, None]*design)+regularizer,
                           design.T @ (weights*y))
    return {'kind': kind, 'penalty': penalty, 'mean': mean.tolist(),
            'scale': scale.tolist(), 'coef': coef.tolist()}


def predict(model, x):
    if model['kind'] == 'constant':
        return np.full(len(x), max(.25, model['mean']))
    z = (x[:, FEATURE_SETS[model['kind']]]-model['mean'])/model['scale']
    return np.maximum(.25, np.column_stack([np.ones(len(z)), z]) @ model['coef'])


def tune(x, y, ids, kinds, seed=SEED):
    ids = np.asarray(ids)
    partitions = folds(ids, 4, seed)
    candidates = []
    for kind in kinds:
        for penalty in LAMBDAS:
            squared = np.empty(len(y))
            for held in partitions:
                test = np.isin(ids, held)
                model = fit(x[~test], y[~test], ids[~test], kind, penalty)
                squared[test] = (predict(model, x[test])-y[test])**2
            score = float(np.average(squared, weights=identity_weights(ids)))
            candidates.append({'kind': kind, 'penalty': penalty, 'inner_identity_mse': score})
    best = min(candidates, key=lambda c: c['inner_identity_mse'])
    return fit(x, y, ids, best['kind'], best['penalty']), candidates


def rank(values):
    values = np.asarray(values)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    midpoints = np.cumsum(counts)-(counts-1)/2
    return midpoints[inverse]


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def acceptance_weights(risk, fraction):
    """Fractional boundary ties: a constant score is random acceptance in expectation."""
    risk = np.asarray(risk)
    target = len(risk)*fraction
    result = np.zeros(len(risk))
    for value in np.unique(risk):
        mask = risk == value
        mass = min(float(mask.sum()), target)
        result[mask] = mass/mask.sum()
        target -= mass
        if target <= 1e-10:
            break
    return result


def curve(error, risk, outer):
    result = []
    for fraction in RETENTION:
        numerator = denominator = 0.
        for f in np.unique(outer):
            mask = outer == f
            weights = acceptance_weights(risk[mask], fraction)
            numerator += float(weights @ error[mask])
            denominator += weights.sum()
        result.append(numerator/denominator)
    return np.asarray(result)


def numeric(error, risk, weights=None):
    return {'risk_rmse_years': float(np.sqrt(np.average((error-risk)**2, weights=weights))),
            'risk_mae_years': float(np.average(abs(error-risk), weights=weights)),
            'risk_bias_years': float(np.average(risk-error, weights=weights)),
            'actual_age_mae_years': float(np.average(error, weights=weights)),
            'mean_predicted_risk_years': float(np.average(risk, weights=weights))}


def summarize(error, predictions, outer, labels, bands, bootstrap=2000):
    result = {}
    for name, risk in predictions.items():
        c = curve(error, risk, outer)
        bins = {}
        for group in range(3):
            mask = labels[name] == group
            bins[str(group)] = {'count': int(mask.sum()), **(numeric(error[mask], risk[mask]) if mask.any() else {})}
        groups = {}
        for band in sorted(set(bands)):
            mask = bands == band
            # Ranking remains across the entire held-out fold, never within a true-age band.
            acceptance = np.empty(len(error))
            for f in np.unique(outer):
                fm = outer == f
                acceptance[fm] = acceptance_weights(risk[fm], .75)
            w = acceptance[mask]
            groups[band] = {'count': int(mask.sum()), **numeric(error[mask], risk[mask]),
                'retention_at_75_percent': float(w.mean()),
                'accepted_age_mae_at_75_percent': float(np.average(error[mask], weights=w)) if w.sum() else None}
        result[name] = {**numeric(error, risk), 'spearman': spearman(error, risk),
            'risk_groups_train_defined': bins, 'by_real_age_band': groups,
            'risk_coverage_detected_fraction': RETENTION.tolist(), 'risk_coverage_mae': c.tolist(),
            'partial_aurc_25_to_100': float(np.trapz(c, RETENTION))}
    if not bootstrap:
        return result
    rng = np.random.default_rng(SEED)
    samples = {k: [] for k in ['rho', 'mse_vs_constant', 'mse_vs_age', 'area_vs_constant', 'area_vs_age']}
    for _ in range(bootstrap):
        selected = np.concatenate([rng.choice(np.flatnonzero(outer == f), sum(outer == f), replace=True) for f in np.unique(outer)])
        e, o = error[selected], outer[selected]
        p = {name: r[selected] for name, r in predictions.items()}
        rho = spearman(e, p['candidate'])
        if rho is not None:
            samples['rho'].append(rho)
        for baseline in ['constant', 'age']:
            samples['mse_vs_'+baseline].append(float(np.mean((e-p['candidate'])**2-(e-p[baseline])**2)))
            delta = curve(e, p['candidate'], o)-curve(e, p[baseline], o)
            samples['area_vs_'+baseline].append(float(np.trapz(delta, RETENTION)))
    ci = {key: np.quantile(values, [.025, .975]).tolist() if values else None for key, values in samples.items()}
    passed = ci['rho'] is not None and ci['rho'][0] > 0 and all(ci[key][1] < 0 for key in ci if key != 'rho')
    return {'models': result, 'descriptive_stratified_identity_bootstrap_ci': ci,
            'adaptive_research_gate_passed': bool(passed), 'bootstrap_draws': bootstrap}


def conformal_q(errors, coverage):
    if not 0 < coverage < 1 or not len(errors):
        raise ValueError('Invalid conformal input')
    order = int(np.ceil((len(errors)+1)*coverage))
    return (float(np.sort(errors)[order-1]) if order <= len(errors) else float('inf')), order


def interval_summary(age, point, q):
    raw_lo, raw_hi = point-q, point+q
    lo, hi = np.maximum(0, raw_lo), np.minimum(120, raw_hi)
    if np.any(lo > hi):
        raise ValueError('Empty support intersection; stop rather than invent interval')
    def metrics(lower, upper):
        widths = upper-lower
        covered = (age >= lower) & (age <= upper)
        return {'count': len(age), 'covered': int(covered.sum()), 'coverage': float(covered.mean()),
                'mean_width': float(widths.mean()), 'median_width': float(np.median(widths)),
                'p90_width': float(np.quantile(widths, .9))}
    return {'raw': metrics(raw_lo, raw_hi), 'bounded_0_120': metrics(lo, hi)}
