"""
Inference/report_utils.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from Inference.stats_utils import bh_fdr, bootstrap_summary, check_interval
UNITS = ('proportion', 'difference')
BOUND = {'proportion': 1.0, 'difference': 2.0}
LEGACY_UNITS = {'percent': 'proportion', 'percentage_points': 'difference'}
DISPLAY = ('mean', 'std', 'ci_low', 'ci_high')

def _finite(x) -> bool:
    return x is not None and np.isfinite(float(x))

def fmt_metric(x, bound: float=1.0) -> float:
    if not _finite(x):
        return float('nan')
    x = float(x)
    if abs(x) > bound + 1e-09:
        raise ValueError(f'fmt_metric got {x}, outside [-{bound:g}, {bound:g}]: a caller already scaled it to percent.')
    return float(Decimal(repr(round(x, 10))).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))

def keep_p(p) -> float:
    return float(p) if _finite(p) else float('nan')

def metric_row(point, sd, lo, hi, n: int, unit: str, what: str) -> Dict:
    if unit not in UNITS:
        raise ValueError(f'{what}: unit {unit!r} is not one of {UNITS}')
    check_interval(point, lo, hi, what)
    raw = {k: float(v) if _finite(v) else float('nan') for k, v in (('mean_raw', point), ('std_raw', sd), ('ci_low_raw', lo), ('ci_high_raw', hi))}
    b = BOUND[unit]
    return {'mean': fmt_metric(point, b), 'std': fmt_metric(sd, b), 'ci_low': fmt_metric(lo, b), 'ci_high': fmt_metric(hi, b), **raw, 'n': int(n), 'unit': unit}

def rescale_metric_table(df: pd.DataFrame, what: str) -> pd.DataFrame:
    if not len(df) or 'mean_raw' not in df.columns:
        return df
    df = df.copy()
    units = df['unit'].map(lambda u: LEGACY_UNITS.get(u, u))
    bad = sorted(set(units.astype(str)) - set(UNITS))
    if bad:
        raise ValueError(f'[{what}] metric rows with units {bad} outside {UNITS}')
    df['unit'] = units
    bounds = units.map(BOUND)
    for col in DISPLAY:
        df[col] = [fmt_metric(v, b) for v, b in zip(df[f'{col}_raw'], bounds)]
    return df.drop(columns=[c for c in ('mean_pct', 'std_pct', 'ci_low_pct', 'ci_high_pct') if c in df.columns])

def metric_from_replicates(boot, n: int, unit: str, what: str) -> Dict:
    mean, sd, lo, hi, n_rep = bootstrap_summary(boot)
    return {**metric_row(mean, sd, lo, hi, n, unit, what), 'n_replicates': int(n_rep)}

def stat_row(value, p, n: int) -> Dict:
    return {'value': float(value) if _finite(value) else float('nan'), 'p_raw': keep_p(p), 'n': int(n)}

def add_fdr(df: pd.DataFrame, family_cols: Optional[List[str]]=None, p_col: str='p_raw', out_col: str='p_fdr') -> pd.DataFrame:
    df = df.copy()
    if p_col not in df.columns:
        return df
    df[out_col] = np.nan
    if family_cols:
        for _, idx in df.groupby(family_cols, dropna=False).groups.items():
            df.loc[idx, out_col] = bh_fdr(df.loc[idx, p_col].to_numpy(dtype=float))
    else:
        df[out_col] = bh_fdr(df[p_col].to_numpy(dtype=float))
    df['significant_fdr05'] = df[out_col].apply(lambda q: bool(q < 0.05) if pd.notna(q) else False)
    return df

def effective_p(row) -> float:
    for key in ('p_fdr', 'p_raw'):
        v = row.get(key) if hasattr(row, 'get') else None
        if v is not None and _finite(v):
            return float(v)
    return 1.0
