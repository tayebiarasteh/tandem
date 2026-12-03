"""
analysis/designs.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
RULES = ('single', 'majority', 'any', 'all', 'agree')
DESIGNS: Dict[str, Tuple[Optional[int], Optional[str], Optional[int], Optional[str], bool]] = {'held_out_1': (1, 'single', None, None, False), 'majority_3': (3, 'majority', None, None, False), 'majority_5': (5, 'majority', None, None, False), 'majority_3_agree_2': (3, 'majority', 2, 'agree', False), 'any_of_2': (2, 'any', None, None, False), 'all_of_2': (2, 'all', None, None, False), 'label': (None, None, None, None, True), 'consensus_3': (None, None, None, None, True), 'agree_2': (2, 'agree', None, None, False), 'agree_3': (3, 'agree', None, None, False), 'agree_5': (5, 'agree', None, None, False)}
CASE_LABELS = {'consensus_3': ('k_readers', 3)}

def check_design(name: str) -> None:
    if name not in DESIGNS:
        raise ValueError(f'unknown reference design {name!r}; the designs are {sorted(DESIGNS)}')
    size, rule, fsize, frule, label = DESIGNS[name]
    if not label and (rule not in RULES or not size or (fsize is not None and frule not in RULES)):
        raise ValueError(f'the design {name} is malformed: {DESIGNS[name]}')

def reference_value(H: np.ndarray, rule: str) -> np.ndarray:
    s = np.nansum(H, axis=1)
    k = H.shape[1]
    if rule == 'single':
        return H[:, 0].astype(float)
    if rule == 'majority':
        return (2 * s > k).astype(float)
    if rule == 'any':
        return (s >= 1).astype(float)
    if rule == 'all':
        return (s == k).astype(float)
    if rule == 'agree':
        return np.where((s == 0) | (s == k), (s == k).astype(float), np.nan)
    raise ValueError(f'unknown reference rule {rule!r}')

def human_matrix(reads: pd.DataFrame, finding: str, case_ids: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    r = reads[reads['finding'] == finding]
    n_slots = int(r['slot'].max()) + 1 if len(r) else 0
    pos = {c: i for i, c in enumerate(case_ids)}
    H = np.full((len(case_ids), n_slots), np.nan)
    R = np.full((len(case_ids), n_slots), '', dtype=object)
    rows = r['case_id'].map(pos)
    if rows.isna().any():
        raise ValueError(f'[{finding}] reads name cases outside the case list')
    rows, slots = (rows.to_numpy(dtype=np.int64), r['slot'].to_numpy(dtype=np.int64))
    H[rows, slots] = r['call'].to_numpy(dtype=float)
    R[rows, slots] = r['reader'].astype(str).to_numpy()
    return (H, R)

def label_vector(labels: pd.DataFrame, finding: str, case_ids: List[str]) -> np.ndarray:
    lab = labels[labels['finding'] == finding].set_index('case_id')['label']
    return lab.reindex(case_ids).to_numpy(dtype=float)
