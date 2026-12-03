"""
analysis/dependence.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

from typing import Dict, List, Sequence, Tuple
import numpy as np
from Inference.stats_utils import BOOT_SEED, N_PERM, _upper_p, hypergeometric_support, jackknife_se, kappa_2x2, kappa_p, log_odds_ratio, permutation_draws, positive_bootstrap_p, table_from_shared
METRICS = {'excess_shared_miss': 'difference', 'miss_rate_first': 'proportion', 'miss_rate_second': 'proportion', 'false_call_rate_first': 'proportion', 'false_call_rate_second': 'proportion', 'agreement': 'proportion', 'pair_sensitivity_or': 'proportion', 'pair_sensitivity_and': 'proportion', 'pair_fpr_or': 'proportion', 'pair_fpr_and': 'proportion', 'sensitivity_gain': 'difference', 'catch_by_first': 'proportion', 'catch_by_second': 'proportion', 'catch_pooled': 'proportion'}

def _log_or(*t):
    return log_odds_ratio(*t)[0]

def calls_table(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (c[..., 3] + c[..., 4], c[..., 2] + c[..., 5], c[..., 1] + c[..., 6], c[..., 0] + c[..., 7])

def rates(c: np.ndarray, better: int) -> Dict[str, np.ndarray]:
    c = np.asarray(c, dtype=float)
    pos, neg = (c[..., :4].sum(axis=-1), c[..., 4:].sum(axis=-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        miss_1, miss_2 = ((c[..., 0] + c[..., 1]) / pos, (c[..., 0] + c[..., 2]) / pos)
        out = {'excess_shared_miss': c[..., 0] / pos - miss_1 * miss_2, 'miss_rate_first': miss_1, 'miss_rate_second': miss_2, 'false_call_rate_first': (c[..., 4] + c[..., 5]) / neg, 'false_call_rate_second': (c[..., 4] + c[..., 6]) / neg, 'pair_sensitivity_or': 1.0 - c[..., 0] / pos, 'pair_sensitivity_and': c[..., 3] / pos, 'pair_fpr_or': 1.0 - c[..., 7] / neg, 'pair_fpr_and': c[..., 4] / neg, 'agreement': (c[..., 0] + c[..., 3] + c[..., 4] + c[..., 7]) / (pos + neg), 'catch_by_first': c[..., 2] / (c[..., 0] + c[..., 2]), 'catch_by_second': c[..., 1] / (c[..., 0] + c[..., 1]), 'catch_pooled': (c[..., 1] + c[..., 2]) / (2.0 * c[..., 0] + c[..., 1] + c[..., 2])}
    out['sensitivity_gain'] = out['pair_sensitivity_or'] - (1.0 - (miss_1 if better == 0 else miss_2))
    return out

def pair_statistics(cells: np.ndarray, weights: np.ndarray, n_perm: int=N_PERM, seed: int=BOOT_SEED, symmetric_pool: bool=False) -> Dict:
    cells = np.asarray(cells, dtype=np.float64)
    if not symmetric_pool and np.any(cells != np.floor(cells)):
        raise ValueError('Fractional pair cells require symmetric_pool=True')
    point = cells.sum(axis=0)
    boot = np.asarray(weights, dtype=np.float64) @ cells.astype(np.float64)
    out = {'point_cells': point, 'n_ref_positive_rows': int(point[:4].sum()), 'n_ref_negative_rows': int(point[4:].sum()), 'n_ref_positive_cases': int((cells[:, :4].sum(axis=1) > 0).sum()), 'n_ref_negative_cases': int((cells[:, 4:].sum(axis=1) > 0).sum()), 'n_cases': int((cells.sum(axis=1) > 0).sum()), 'n_miss_first_cases': int((cells[:, 0] + cells[:, 1] > 0).sum()), 'n_miss_second_cases': int((cells[:, 0] + cells[:, 2] > 0).sum()), 'n_miss_any_cases': int((cells[:, :3].sum(axis=1) > 0).sum())}
    for name, sl in (('miss', slice(0, 4)), ('false_call', slice(4, 8))):
        t = point[sl]
        lor, corrected = log_odds_ratio(*t)
        if symmetric_pool:
            observed, permuted = (float(lor), np.full(n_perm, np.nan))
        else:
            observed, permuted = permutation_draws(_log_or, *t, n_perm=n_perm, seed=seed)
        finite = permuted[np.isfinite(permuted)]
        out[f'log_or_{name}'] = float(lor) if t.sum() else float('nan')
        out[f'haldane_{name}'] = bool(corrected)
        out[f'p_permutation_{name}'] = _upper_p(permuted, observed)
        out[f'perm_median_{name}'] = float(np.median(finite)) if finite.size else float('nan')
        out[f'perm_sd_{name}'] = float(np.std(finite, ddof=1)) if finite.size > 1 else float('nan')
        out[f'boot_log_or_{name}'] = log_odds_ratio(*boot[:, sl].T)[0]
        out[f'p_{name}'] = positive_bootstrap_p(out[f'boot_log_or_{name}'], out[f'log_or_{name}'])
    kt = calls_table(point)
    out['kappa'] = float(kappa_2x2(*kt))
    out['p_kappa'] = positive_bootstrap_p(kappa_2x2(*calls_table(boot)), out['kappa']) if symmetric_pool else kappa_p(*kt, n_perm=n_perm, seed=seed)
    point_rates = rates(point, 0)
    better = 0 if not point_rates['miss_rate_first'] > point_rates['miss_rate_second'] else 1
    out['better_member'] = better
    out['point_metrics'] = {k: float(v) for k, v in rates(point, better).items()}
    out['boot_metrics'] = rates(boot, better)
    return out

def enough_cases(stats: Dict, minimum: int) -> bool:
    return stats['n_ref_positive_cases'] >= int(minimum)

def contrast(point_first: Dict[str, Sequence[float]], point_second: Dict[str, Sequence[float]], boot_first: Dict[str, np.ndarray], boot_second: Dict[str, np.ndarray]) -> Dict:
    findings = [f for f in point_first if f in point_second and len(point_first[f]) and len(point_second[f])]
    per = {}
    for f in findings:
        point = float(np.median(point_first[f]) - np.median(point_second[f]))
        reps = np.median(np.atleast_2d(boot_first[f]), axis=1) - np.median(np.atleast_2d(boot_second[f]), axis=1)
        per[f] = (point, reps)
    if not per:
        return {'per_finding': {}, 'summary': (float('nan'), np.array([]))}
    summary_point = float(np.median([per[f][0] for f in findings]))
    summary_reps = np.median(np.stack([per[f][1] for f in findings], axis=1), axis=1)
    return {'per_finding': per, 'summary': (summary_point, summary_reps)}

def median_permutation_p(tables: np.ndarray, n_perm: int=N_PERM, seed: int=BOOT_SEED) -> float:
    t = np.asarray(tables, dtype=np.int64)
    if t.ndim != 2 or t.shape[1] != 4 or (not len(t)):
        raise ValueError(f'median_permutation_p takes (F, 4) tables, got shape {t.shape}')
    rng = np.random.RandomState(seed)
    observed = float(np.median(_log_or(*t.T)))
    perm = np.empty((n_perm, len(t)))
    for k, (n11, n10, n01, n00) in enumerate(t):
        n, k_a, k_b = (int(n11 + n10 + n01 + n00), int(n11 + n10), int(n11 + n01))
        support = hypergeometric_support(n, k_a, k_b)
        draws = np.full(n_perm, support[0]) if support.size <= 1 else rng.hypergeometric(k_a, n - k_a, k_b, size=n_perm)
        perm[:, k] = _log_or(*table_from_shared(draws, n, k_a, k_b))
    return _upper_p(np.median(perm, axis=1), observed)

def permutation_control(perm_medians: Sequence[float], perm_sds: Sequence[float]) -> Tuple[float, float]:
    m = np.asarray(perm_medians, dtype=float)
    s = np.asarray(perm_sds, dtype=float)
    m, s = (m[np.isfinite(m)], s[np.isfinite(s)])
    if not m.size or not s.size:
        raise ValueError('the permutation control got no finite permuted values')
    centre, spread = (float(np.median(m)), float(np.median(s)))
    if abs(centre) > spread:
        raise RuntimeError(f'permutation control failed: the median permuted log odds ratio is {centre:.4f}, beyond its permutation SD {spread:.4f}; the odds ratio computation or the Haldane rule is wrong, so the stage writes nothing')
    return (centre, spread)

def jackknife_over_readers(pairs: List[Tuple[str, str]], values: Sequence[float], statistic=np.median) -> Tuple[float, float]:
    v = np.asarray(values, dtype=float)
    readers = sorted({r for p in pairs for r in p})
    loo = []
    for r in readers:
        keep = np.array([r not in p for p in pairs])
        loo.append(float(statistic(v[keep])) if keep.any() else float('nan'))
    return (float(statistic(v)), jackknife_se(np.asarray(loo)))
