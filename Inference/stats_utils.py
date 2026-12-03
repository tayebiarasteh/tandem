"""
Inference/stats_utils.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
from typing import Callable, Dict, Sequence, Tuple
import numpy as np
N_BOOT = 1000
N_PERM = 1000
BOOT_SEED = 0
_DRAW_BLOCK = 100

def _is_missing(g) -> bool:
    if g is None:
        return True
    if isinstance(g, (float, np.floating)) and (not np.isfinite(g)):
        return True
    return str(g).strip().lower() in ('', 'nan', 'none', '<na>', 'nat')

def cluster_index(groups: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    groups = list(groups)
    missing = sum((1 for g in groups if _is_missing(g)))
    if missing:
        raise ValueError(f'{missing} of {len(groups)} rows have no group id; the cluster bootstrap needs one for every row.')
    if not groups:
        raise ValueError('the cluster bootstrap got no rows.')
    keys = np.asarray([str(g) for g in groups], dtype=object)
    uniq, inverse = np.unique(keys, return_inverse=True)
    return (uniq, np.asarray(inverse, dtype=np.int64).ravel())

def cluster_layout(groups: Sequence) -> Dict[str, np.ndarray]:
    uniq, cluster_of_row = cluster_index(groups)
    order = np.argsort(cluster_of_row, kind='stable')
    sizes = np.bincount(cluster_of_row, minlength=len(uniq)).astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    return {'flat': order.astype(np.int64), 'sizes': sizes, 'starts': starts, 'cluster_of_row': cluster_of_row}

def cluster_draws(n_clusters: int, n_boot: int=N_BOOT, seed: int=BOOT_SEED) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, n_clusters, size=(n_boot, n_clusters))

def rows_of_draw(layout: Dict[str, np.ndarray], draw: np.ndarray) -> np.ndarray:
    sizes = layout['sizes'][draw]
    total = int(sizes.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(sizes)
    offsets = np.repeat(layout['starts'][draw], sizes)
    within = np.arange(total) - np.repeat(ends - sizes, sizes)
    return layout['flat'][offsets + within]

def cluster_weights(groups: Sequence, n_boot: int=N_BOOT, seed: int=BOOT_SEED, dtype=np.float32) -> np.ndarray:
    _, inverse = cluster_index(groups)
    n_c = int(inverse.max()) + 1
    sizes = np.bincount(inverse, minlength=n_c)
    rng = np.random.RandomState(seed)
    out = np.empty((n_boot, inverse.size), dtype=dtype)
    for start in range(0, n_boot, _DRAW_BLOCK):
        k = min(_DRAW_BLOCK, n_boot - start)
        draws = rng.randint(0, n_c, size=(k, n_c))
        counts = np.bincount((draws + n_c * np.arange(k)[:, None]).ravel(), minlength=k * n_c).reshape(k, n_c)
        if np.dtype(dtype) == np.float32 and int((counts * sizes).sum(axis=1).max()) >= 2 ** 24:
            raise ValueError('a replicate has 2**24 rows or more, and float32 counts cannot sum them exactly; pass dtype=np.float64.')
        out[start:start + k] = counts[:, inverse]
    return out

def weighted_auroc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    from scipy import sparse
    y = np.asarray(labels, dtype=np.float64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    if y.size == 0 or y.size != s.size or w.shape[1] != y.size:
        raise ValueError(f'weighted_auroc got {y.size} labels, {s.size} scores, and weights of shape {w.shape}.')
    if not (np.all(np.isfinite(s)) and np.all((y == 0) | (y == 1))):
        raise ValueError('weighted_auroc needs finite scores and labels of 0 or 1; mask the other rows first.')
    _, grp = np.unique(s, return_inverse=True)
    grp = np.asarray(grp).ravel()
    groups = sparse.csr_matrix((np.ones(y.size), (np.arange(y.size), grp)), shape=(y.size, int(grp.max()) + 1))
    pos = np.asarray(groups.T @ (w * y).T).T
    neg = np.asarray(groups.T @ (w * (1.0 - y)).T).T
    below = np.cumsum(neg, axis=1) - neg
    num = (pos * (below + 0.5 * neg)).sum(axis=1)
    den = pos.sum(axis=1) * neg.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)

def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=float).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    keep = np.isfinite(y) & np.isfinite(s)
    if not keep.any():
        return float('nan')
    return float(weighted_auroc(y[keep], s[keep], np.ones((1, int(keep.sum()))))[0])

def bootstrap_summary(boot: np.ndarray) -> Tuple[float, float, float, float, int]:
    b = np.asarray(boot, dtype=float).ravel()
    b = b[np.isfinite(b)]
    if b.size == 0:
        return (float('nan'), float('nan'), float('nan'), float('nan'), 0)
    sd = float(np.std(b, ddof=1)) if b.size > 1 else float('nan')
    return (float(np.mean(b)), sd, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(b.size))

def shift_reflect_p(boot: np.ndarray, point: float) -> float:
    b = np.asarray(boot, dtype=float).ravel()
    b = b[np.isfinite(b)]
    if b.size == 0 or not np.isfinite(point):
        return float('nan')
    p = float(np.mean(np.abs(b - point) >= abs(point)))
    return max(p, 1.0 / b.size)

def positive_bootstrap_p(boot: np.ndarray, point: float) -> float:
    b = np.asarray(boot, dtype=float).ravel()
    b = b[np.isfinite(b)]
    if b.size == 0 or not np.isfinite(point):
        return float('nan')
    return max(float(np.mean(b - point >= point)), 1.0 / b.size)

def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = p.copy()
    valid = np.where(np.isfinite(p))[0]
    m = len(valid)
    if m == 0:
        return out
    order = np.argsort(p[valid], kind='stable')
    adj = p[valid][order] * m / (np.arange(m, dtype=float) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    back = np.empty(m, dtype=float)
    back[order] = adj
    out[valid] = back
    return out

def spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    from scipy.stats import spearmanr
    a, b = (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    keep = np.isfinite(a) & np.isfinite(b)
    n = int(keep.sum())
    if n < 3 or np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
        return (float('nan'), float('nan'), n)
    rho, p = spearmanr(a[keep], b[keep])
    return (float(rho), float(p), n)

def _cells(n11, n10, n01, n00):
    cells = np.broadcast_arrays(*(np.asarray(c, dtype=np.float64) for c in (n11, n10, n01, n00)))
    if any((np.any(c < 0) for c in cells)):
        raise ValueError('a 2 x 2 table has a negative cell.')
    return cells

def log_odds_ratio(n11, n10, n01, n00) -> Tuple[np.ndarray, np.ndarray]:
    a, b, c, d = _cells(n11, n10, n01, n00)
    corrected = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    a, b, c, d = (np.where(corrected, x + 0.5, x) for x in (a, b, c, d))
    return (np.log(a * d / (b * c)), corrected)

def kappa_2x2(n11, n10, n01, n00) -> np.ndarray:
    a, b, c, d = _cells(n11, n10, n01, n00)
    n = a + b + c + d
    with np.errstate(invalid='ignore', divide='ignore'):
        p_a, p_b = ((a + b) / n, (a + c) / n)
        chance = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
        return np.where((n > 0) & (chance < 1.0), ((a + d) / n - chance) / (1.0 - chance), np.nan)

def hypergeometric_support(n: int, k_a: int, k_b: int) -> np.ndarray:
    return np.arange(max(0, k_a + k_b - n), min(k_a, k_b) + 1, dtype=np.int64)

def table_from_shared(n11, n: int, k_a: int, k_b: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n11 = np.asarray(n11, dtype=np.int64)
    return (n11, k_a - n11, k_b - n11, n - k_a - k_b + n11)

def _upper_p(permuted: np.ndarray, observed: float) -> float:
    v = np.asarray(permuted, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0 or not np.isfinite(observed):
        return float('nan')
    b = int(np.sum(v >= observed - 1e-12 * max(1.0, abs(observed))))
    return (b + 1.0) / (v.size + 1.0)

def permutation_draws(statistic: Callable, n11: int, n10: int, n01: int, n00: int, n_perm: int=N_PERM, seed: int=BOOT_SEED) -> Tuple[float, np.ndarray]:
    n11, n10, n01, n00 = (int(x) for x in (n11, n10, n01, n00))
    n, k_a, k_b = (n11 + n10 + n01 + n00, n11 + n10, n11 + n01)
    if n == 0:
        return (float('nan'), np.full(n_perm, np.nan))
    support = hypergeometric_support(n, k_a, k_b)
    values = np.asarray(statistic(*table_from_shared(support, n, k_a, k_b)), dtype=float)
    if support.size == 1:
        draws = np.full(n_perm, support[0], dtype=np.int64)
    else:
        draws = np.random.RandomState(seed).hypergeometric(k_a, n - k_a, k_b, size=n_perm)
    return (float(values[n11 - support[0]]), values[draws - support[0]])

def permutation_p(statistic: Callable, n11: int, n10: int, n01: int, n00: int, n_perm: int=N_PERM, seed: int=BOOT_SEED) -> float:
    observed, permuted = permutation_draws(statistic, n11, n10, n01, n00, n_perm, seed)
    return _upper_p(permuted, observed)

def odds_ratio_p(n11: int, n10: int, n01: int, n00: int, n_perm: int=N_PERM, seed: int=BOOT_SEED) -> float:
    return permutation_p(lambda *t: log_odds_ratio(*t)[0], n11, n10, n01, n00, n_perm, seed)

def kappa_p(n11: int, n10: int, n01: int, n00: int, n_perm: int=N_PERM, seed: int=BOOT_SEED) -> float:
    return permutation_p(kappa_2x2, n11, n10, n01, n00, n_perm, seed)

def _mh_pooled(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = t.sum(axis=-1)
    safe = np.where(n > 0, n, 1.0)
    num = np.where(n > 0, t[..., 0] * t[..., 3] / safe, 0.0).sum(axis=-1)
    den = np.where(n > 0, t[..., 1] * t[..., 2] / safe, 0.0).sum(axis=-1)
    return (num, den)

def mantel_haenszel_log_or(tables) -> Tuple[np.ndarray, np.ndarray]:
    t = np.asarray(tables, dtype=np.float64)
    if np.any(t < 0):
        raise ValueError('a stratum has a negative cell.')
    num, den = _mh_pooled(t)
    corrected = (num == 0) | (den == 0)
    if np.any(corrected):
        num_c, den_c = _mh_pooled(np.where((t.sum(axis=-1) > 0)[..., None], t + 0.5, t))
        num, den = (np.where(corrected, num_c, num), np.where(corrected, den_c, den))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (np.log(num / den), corrected)

def mantel_haenszel_p(tables, n_perm: int=N_PERM, seed: int=BOOT_SEED) -> float:
    t = np.asarray(tables, dtype=np.int64)
    if t.ndim != 2 or t.shape[1] != 4:
        raise ValueError(f'mantel_haenszel_p takes (K, 4) tables, got shape {t.shape}.')
    rng = np.random.RandomState(seed)
    perm = np.empty((n_perm, t.shape[0], 4), dtype=np.int64)
    for k, (n11, n10, n01, n00) in enumerate(t):
        n, k_a, k_b = (n11 + n10 + n01 + n00, n11 + n10, n11 + n01)
        support = hypergeometric_support(int(n), int(k_a), int(k_b))
        draws = np.full(n_perm, support[0]) if support.size == 1 else rng.hypergeometric(k_a, n - k_a, k_b, size=n_perm)
        perm[:, k, :] = np.stack(table_from_shared(draws, n, k_a, k_b), axis=-1)
    values = mantel_haenszel_log_or(np.concatenate([t[None], perm], axis=0))[0]
    return _upper_p(values[1:], float(values[0]))

def jackknife_se(leave_one_out: np.ndarray) -> float:
    v = np.asarray(leave_one_out, dtype=float).ravel()
    if v.size < 2 or not np.all(np.isfinite(v)):
        return float('nan')
    return float(np.sqrt((v.size - 1) / v.size * np.sum((v - v.mean()) ** 2)))

def t_test_p(estimate: float, se: float, df: float) -> float:
    from scipy.stats import t
    if not (np.isfinite(estimate) and np.isfinite(se) and (se > 0) and np.isfinite(df) and (df >= 1)):
        return float('nan')
    return float(2.0 * t.sf(abs(estimate / se), df))

def resample_hash(n_boot: int, seed: int, groups: Sequence) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f'{int(n_boot)}|{int(seed)}|'.encode('ascii'))
    for g in groups:
        h.update(str(g).encode('utf-8', 'replace') + b'\x1f')
    return h.hexdigest()

def check_interval(point: float, lo: float, hi: float, what: str) -> None:
    vals = (point, lo, hi)
    if not all((v is not None and np.isfinite(v) for v in vals)):
        return
    tol = 1e-09 * max(1.0, abs(point), abs(lo), abs(hi))
    if not lo - tol <= point <= hi + tol:
        raise ValueError(f'{what}: the interval [{lo}, {hi}] does not contain its point estimate {point}.')
