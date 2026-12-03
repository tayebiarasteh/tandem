"""
readers_ct/ct_data.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from data_loader.build_utils import read_csv_defensively
from data_loader.references import read_reference, table_path
from data_loader.volume_utils import read_oriented, resize_channels, windows_uint8
from Inference.resume_utils import MissingInput
FINDINGS = ('ich', 'iph', 'ivh', 'sdh', 'edh', 'sah')

def rsna_training(cfg: Dict) -> Tuple[pd.DataFrame, np.ndarray]:
    c = cfg['ct']
    path = os.path.join(c['rsna_dir'], 'slices.csv')
    if not os.path.exists(path):
        raise MissingInput(f"[operating_points] no RSNA slice table at {path}; run main_preprocess_download(cfg, 'rsna_ich') and move its output there")
    t = read_csv_defensively(path, dtype={'sop': str, 'patient': str, 'study': str, 'series': str, 'file': str})
    t = t[t['bhsd'] == 0].sort_values(['series', 'slice_index']).reset_index(drop=True)
    labels = np.stack([t[c['rsna_subtypes'][f]].to_numpy(dtype=np.int64) for f in FINDINGS], axis=1)
    return (t, labels)

def scan_labels(slices: pd.DataFrame, labels: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
    codes, uniques = pd.factorize(slices['series'], sort=True)
    out = np.zeros((len(uniques), labels.shape[1]), dtype=np.int64)
    np.maximum.at(out, codes, labels)
    scans = slices.groupby('series', sort=True).agg(patient=('patient', 'first'), study=('study', 'first'), n_slices=('sop', 'size')).reset_index()
    return (scans, out)

def _hu_index(cfg: Dict, dataset: str) -> pd.DataFrame:
    root = cfg['ct'][f'{dataset}_dir']
    path = os.path.join(root, 'preprocess_index_hu.csv')
    if not os.path.exists(path):
        raise MissingInput(f"[operating_points] no HU copy of {dataset} at {path}; run main_preprocess_download(cfg, '{dataset}_hu') and move its output there")
    return read_csv_defensively(path, dtype=str)

def bhsd_volumes(cfg: Dict) -> List[Dict]:
    root = cfg['ct']['bhsd_dir']
    idx = _hu_index(cfg, 'bhsd')
    idx = idx[idx['kind'] == 'volume'].sort_values('file')
    return [{'id': os.path.basename(r['file'])[:-len('.nii.gz')], 'hu': os.path.join(root, r['file']), 'label': os.path.join(root, r['label'])} for r in idx.to_dict(orient='records')]

def cq500_volumes(cfg: Dict) -> Tuple[np.ndarray, Dict[str, str]]:
    if not os.path.exists(table_path(cfg, 'cq500', 'cases')):
        raise MissingInput("[operating_points] no references for cq500; run main_build_references(cfg, 'cq500') first")
    cases = read_reference(cfg, 'cq500', 'cases')['case_id'].astype(str).to_numpy()
    idx = _hu_index(cfg, 'cq500')
    idx = idx[idx['kind'] == 'volume']
    return (cases, {r['id']: os.path.join(cfg['ct']['cq500_dir'], r['file']) for r in idx.to_dict(orient='records')})

def bhsd_slice_labels(label: np.ndarray, values: Dict[str, int]) -> np.ndarray:
    out = np.zeros((label.shape[0], len(FINDINGS)), dtype=np.int64)
    flat = label.reshape(label.shape[0], -1)
    for j, f in enumerate(FINDINGS):
        out[:, j] = (flat > 0).any(axis=1) if f == 'ich' else (flat == int(values[f])).any(axis=1)
    return out

def volume_slices(path: str, windows: List, size: int) -> np.ndarray:
    _, hu = read_oriented(path)
    return np.stack([resize_channels(windows_uint8(s, windows), size) for s in hu])

def adjacent_mean(features: np.ndarray, groups: np.ndarray) -> np.ndarray:
    f = np.asarray(features, dtype=np.float32)
    out = f.copy()
    count = np.ones(len(f), dtype=np.float32)
    same_prev = np.r_[False, groups[1:] == groups[:-1]]
    same_next = np.r_[groups[:-1] == groups[1:], False]
    out[1:][same_prev[1:]] += f[:-1][same_prev[1:]]
    count[1:][same_prev[1:]] += 1
    out[:-1][same_next[:-1]] += f[1:][same_next[:-1]]
    count[:-1][same_next[:-1]] += 1
    return out / count[:, None]
