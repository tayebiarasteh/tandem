"""
data_loader/sources/vindr_cxr.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
from data_loader.build_utils import long_reads, read_csv_defensively, rel_to_root
from data_loader.findings import VINDR_CLASSES, VINDR_NO_FINDING
FINDINGS = tuple(VINDR_CLASSES)
_BOX = ['x_min', 'y_min', 'x_max', 'y_max']

def inputs(dcfg: Dict) -> List[str]:
    return [dcfg['annotations_csv'], dcfg['master_csv'], *dcfg['metadata_csvs']]

def _annotations(dcfg: Dict, split: str) -> pd.DataFrame:
    a = read_csv_defensively(dcfg['annotations_csv'], usecols=['image_id', 'split', 'rad_id', 'class_name'] + _BOX)
    return a[a['split'] == split].copy()

def _master(dcfg: Dict, split: str) -> pd.DataFrame:
    m = read_csv_defensively(dcfg['master_csv'], usecols=['image_id', 'split', 'age', 'gender'])
    return m[m['split'] == split].sort_values('image_id').reset_index(drop=True)

def _sizes(dcfg: Dict) -> pd.DataFrame:
    return pd.concat([read_csv_defensively(p, usecols=['image_id', 'Rows', 'Columns']) for p in dcfg['metadata_csvs']], ignore_index=True)

def _area_share(rows: pd.DataFrame, sizes: pd.DataFrame) -> np.ndarray:
    r = rows.merge(sizes, on='image_id', how='left', validate='many_to_one')
    if r['Rows'].isna().any():
        raise ValueError(f"[vindr_cxr] {int(r['Rows'].isna().sum())} boxes have no image size in the metadata")
    w = np.clip(r['x_max'], 0, r['Columns']) - np.clip(r['x_min'], 0, r['Columns'])
    h = np.clip(r['y_max'], 0, r['Rows']) - np.clip(r['y_min'], 0, r['Rows'])
    return (np.clip(w, 0, None) * np.clip(h, 0, None) / (r['Rows'] * r['Columns'])).to_numpy(dtype=float)

def _images(dcfg: Dict, ids: List[str], split: str, root: str) -> pd.DataFrame:
    p224 = [os.path.join(dcfg['images_224'], split, f'{i}.jpg') for i in ids]
    p512 = [os.path.join(dcfg['images_512'], split, f'{i}.jpg') for i in ids]
    absent = [p for p in p224 + p512 if not os.path.exists(p)]
    if absent:
        raise ValueError(f'[vindr_cxr] {len(absent)} stored images are missing, first: {absent[0]}')
    return pd.DataFrame({'case_id': ids, 'image_id': ids, 'view': '', 'path_224': [rel_to_root(p, root) for p in p224], 'path_512': [rel_to_root(p, root) for p in p512]})

def _reader_order(rad_id: str) -> int:
    return int(str(rad_id).lstrip('R'))

def build_train(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    a = _annotations(dcfg, 'train')
    master = _master(dcfg, 'train')
    ids = master['image_id'].tolist()
    if set(a['image_id']) != set(ids):
        raise ValueError(f"[vindr_cxr] the annotations name {a['image_id'].nunique()} training images and the master list {len(ids)}")
    n_reads = a.groupby('image_id')['rad_id'].nunique()
    if not (n_reads == 3).all():
        raise ValueError(f'[vindr_cxr] reads per training image: {n_reads.value_counts().to_dict()}, not 3 everywhere')
    reads = a[['image_id', 'rad_id']].drop_duplicates()
    reads = reads.assign(order=reads['rad_id'].map(_reader_order)).sort_values(['image_id', 'order']).reset_index(drop=True)
    reads['slot'] = reads.groupby('image_id').cumcount()
    boxes = a[a['class_name'] != VINDR_NO_FINDING].copy()
    boxes['area'] = _area_share(boxes[['image_id'] + _BOX], _sizes(dcfg))
    best = boxes.groupby(['image_id', 'rad_id', 'class_name'])['area'].max().unstack('class_name')
    best = best.reindex(pd.MultiIndex.from_frame(reads[['image_id', 'rad_id']]))
    calls, areas = ({}, {})
    for finding, cls in VINDR_CLASSES.items():
        area = best[cls].to_numpy(dtype=float) if cls in best.columns else np.full(len(reads), np.nan)
        calls[finding], areas[finding] = (np.isfinite(area).astype(int), area)
    long = long_reads(reads['image_id'].tolist(), reads['slot'].tolist(), reads['rad_id'].tolist(), calls, {'box_area': areas})
    n_vlm = int(rcfg['vlm_subset_size'])
    cases = pd.DataFrame({'case_id': ids, 'group_id': ids, 'patient_id': ids, 'age': master['age'], 'sex': master['gender'], 'vlm_subset': [int(k < n_vlm) for k in range(len(ids))]})
    return {'cases': cases, 'images': _images(dcfg, ids, 'train', root), 'reads': long}

def build_test(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    a = _annotations(dcfg, 'test')
    master = _master(dcfg, 'test')
    ids = master['image_id'].tolist()
    if set(a['image_id']) != set(ids):
        raise ValueError(f"[vindr_cxr] the annotations name {a['image_id'].nunique()} test images and the master list {len(ids)}")
    present = set(zip(a['image_id'], a['class_name']))
    labels = pd.concat([pd.DataFrame({'case_id': ids, 'finding': f, 'label': [int((i, cls) in present) for i in ids], 'source': 'consensus of 5'}) for f, cls in VINDR_CLASSES.items()], ignore_index=True)
    n_e7 = int(rcfg['e7_unlabeled_size'])
    cases = pd.DataFrame({'case_id': ids, 'group_id': ids, 'patient_id': ids, 'age': master['age'], 'sex': master['gender'], 'e7_unlabeled': [int(k < n_e7) for k in range(len(ids))]})
    return {'cases': cases, 'images': _images(dcfg, ids, 'test', root), 'labels': labels}
