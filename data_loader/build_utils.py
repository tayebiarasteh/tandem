"""
data_loader/build_utils.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import re
from typing import Dict, Iterable, List, Optional, Sequence
import numpy as np
import pandas as pd
from Inference.resume_utils import MissingInput, digest_file

def read_csv_defensively(path: str, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding='utf-8', low_memory=False, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='latin-1', low_memory=False, **kwargs)

def require_files(owner: str, *paths: str) -> None:
    absent = [p for p in paths if not os.path.exists(p)]
    if absent:
        raise MissingInput(f'[{owner}] {len(absent)} input(s) not on disk yet, first: {absent[0]}')

def file_signature(path: str, digest_max_bytes: int=64 * 1024 ** 2) -> Dict:
    if not os.path.isfile(path):
        return {'size': None, 'digest': None}
    size = int(os.path.getsize(path))
    return {'size': size} if size > digest_max_bytes else {'size': size, 'digest': digest_file(path)}

def content_signature(path: str) -> Dict:
    return file_signature(path, digest_max_bytes=2 ** 40)

def rel_to_root(path: str, root: str) -> str:
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        raise ValueError(f'{path} is not under the datasets root {root}')
    return rel

def assign_folds(groups: Sequence, n_folds: int, seed: int) -> np.ndarray:
    keys = np.asarray([str(g) for g in groups], dtype=object)
    uniq, inverse = np.unique(keys, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of_group = np.empty(len(uniq), dtype=np.int64)
    fold_of_group[order] = np.arange(len(uniq)) % int(n_folds)
    return fold_of_group[np.asarray(inverse).ravel()]

def normalize_name(name) -> str:
    return re.sub('[^a-z0-9]', '', str(name).lower())

def find_column(df: pd.DataFrame, candidates: Iterable[str], owner: str, what: str) -> str:
    by_norm = {normalize_name(c): c for c in df.columns}
    for cand in candidates:
        hit = by_norm.get(normalize_name(cand))
        if hit is not None:
            return hit
    raise ValueError(f'[{owner}] no column for {what} (looked for {list(candidates)}); the columns are {list(df.columns)}')

def yes_no(series: pd.Series, owner: str, allowed: Sequence[str]=('YES', 'NO')) -> pd.Series:
    v = series.astype(str).str.strip().str.upper()
    bad = sorted(set(v) - set(allowed))
    if bad:
        raise ValueError(f'[{owner}] values {bad} are outside the documented {list(allowed)}')
    return v

def first_existing(root: str, stem: str, extensions: Sequence[str]) -> Optional[str]:
    for ext in extensions:
        p = os.path.join(root, stem + ext)
        if os.path.exists(p):
            return p
    return None

def long_reads(case_ids: Sequence[str], slots: Sequence[int], readers: Sequence[str], calls: Dict[str, Sequence], extra: Optional[Dict[str, Dict[str, Sequence]]]=None) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for finding, values in calls.items():
        f = pd.DataFrame({'case_id': list(case_ids), 'finding': finding, 'slot': np.asarray(slots, dtype=np.int64), 'reader': list(readers), 'call': np.asarray(values, dtype=np.int64)})
        for col, per_finding in (extra or {}).items():
            f[col] = np.asarray(per_finding[finding], dtype=float)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)
