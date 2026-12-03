"""
analysis/fdr.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

from typing import Tuple, List
import numpy as np
import pandas as pd
from Inference.stats_utils import bh_fdr
from Inference.resume_utils import write_csv_atomic

def verify_fdr(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, List[str]]:
    df = df.copy()
    checked, applied = (0, [])
    for family, idx in df[df['fdr_family'] != ''].groupby('fdr_family').groups.items():
        p = df.loc[idx, 'p_raw'].to_numpy(dtype=float)
        if not np.isfinite(p).any():
            continue
        stage = df.loc[idx, 'p_fdr'].to_numpy(dtype=float)
        again = bh_fdr(p)
        if not np.isfinite(stage[np.isfinite(p)]).any():
            df.loc[idx, 'p_fdr'] = again
            applied.append(family)
            continue
        if not np.allclose(again, stage, rtol=1e-12, atol=0.0, equal_nan=True):
            raise ValueError(f'[decision_rules] the FDR values of family {family} differ from BH-FDR over its {int(np.isfinite(p).sum())} p-values; a stage grouped it differently')
        checked += 1
    q = df['p_fdr'].to_numpy(dtype=float)
    df['significant_fdr05'] = np.where(np.isfinite(q), np.where(q < 0.05, 'True', 'False'), '')
    return (df, checked, applied)

def main_fdr(input_csv, output_csv):
    values = pd.read_csv(input_csv, low_memory=False)
    result, checked, applied = verify_fdr(values)
    write_csv_atomic(result, output_csv)
    return (checked, applied)
