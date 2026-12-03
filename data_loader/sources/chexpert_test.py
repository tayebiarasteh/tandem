"""
data_loader/sources/chexpert_test.py
Created on November 3, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
from data_loader.build_utils import long_reads, read_csv_defensively, rel_to_root
READER_FILES = {'bc1': 'radiologists/groundtruth/bc1_gt.csv', 'bc2': 'radiologists/groundtruth/bc2_gt.csv', 'bc3': 'radiologists/groundtruth/bc3_gt.csv', 'bc4': 'radiologists/benchmark_radiologists/bc4.csv', 'bc5': 'radiologists/groundtruth/bc5_gt.csv', 'bc6': 'radiologists/benchmark_radiologists/bc6.csv', 'bc7': 'radiologists/groundtruth/bc7_gt.csv', 'bc8': 'radiologists/benchmark_radiologists/bc8.csv'}
GROUND_TRUTH = 'groundtruth.csv'
PREDICTIONS = 'example_models/predictions/standard/{model}_predictions.csv'
COLUMNS = {'atelectasis': 'Atelectasis', 'cardiomegaly': 'Cardiomegaly', 'consolidation': 'Consolidation', 'edema': 'Edema', 'pleural_effusion': 'Pleural Effusion', 'lung_opacity': 'Lung Opacity'}

def study_id(value: str) -> str:
    parts = [p for p in str(value).strip().split('/') if p]
    i = next((k for k, p in enumerate(parts) if p.startswith('patient')), None)
    if i is None or i + 1 >= len(parts) or (not parts[i + 1].startswith('study')):
        raise ValueError(f'[chexpert_test] {value!r} names no patient and study')
    return f'{parts[i]}/{parts[i + 1]}'

def labels_folder(dcfg: Dict, models: List[str]=()) -> str:
    from Inference.fetch_utils import fetch_github
    required = list(READER_FILES.values()) + [GROUND_TRUTH] + [PREDICTIONS.format(model=m) for m in models]
    return fetch_github(dcfg['github'], dcfg['commit'], dcfg['labels_dir'], required=required)

def inputs(dcfg: Dict) -> List[str]:
    folder = labels_folder(dcfg)
    return [dcfg['image_list_csv'], dcfg['images_224'], dcfg['images_512'], os.path.join(folder, GROUND_TRUTH)] + [os.path.join(folder, f) for f in READER_FILES.values()]

def _calls(t: pd.DataFrame, owner: str) -> Dict[str, np.ndarray]:
    out = {}
    for f, col in COLUMNS.items():
        if col not in t.columns:
            raise ValueError(f'[{owner}] no column {col!r}; the columns are {list(t.columns)}')
        v = pd.to_numeric(t[col], errors='coerce')
        if not v.isin([0, 1]).all():
            raise ValueError(f'[{owner}] {col} holds values outside 0 and 1: {sorted(v.dropna().unique())[:5]}')
        out[f] = v.astype(int).to_numpy()
    return out

def _by_study(path: str, owner: str) -> pd.DataFrame:
    t = read_csv_defensively(path)
    t['case_id'] = [study_id(s) for s in t['Study']]
    if t['case_id'].duplicated().any():
        raise ValueError(f'[{owner}] a study repeats in {os.path.basename(path)}')
    return t.sort_values('case_id').reset_index(drop=True)

def build(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    owner = 'chexpert_test'
    folder = labels_folder(dcfg)
    tables = {r: _by_study(os.path.join(folder, f), f'{owner} {r}') for r, f in READER_FILES.items()}
    ids = tables['bc1']['case_id'].tolist()
    for r, t in tables.items():
        if t['case_id'].tolist() != ids:
            raise ValueError(f'[{owner}] the studies of {r} differ from those of bc1')
    gt = _by_study(os.path.join(folder, GROUND_TRUTH), f'{owner} ground truth')
    if gt['case_id'].tolist() != ids:
        raise ValueError(f"[{owner}] the studies of the ground truth differ from the radiologists'")
    calls = {r: _calls(t, f'{owner} {r}') for r, t in tables.items()}
    released = _calls(gt, f'{owner} ground truth')
    for f in COLUMNS:
        majority = (sum((calls[r][f] for r in dcfg['ground_truth_readers'])) * 2 > len(dcfg['ground_truth_readers'])).astype(int)
        differ = int((majority != released[f]).sum())
        if differ:
            raise ValueError(f"[{owner}] the released ground truth of {f} differs from the majority of {dcfg['ground_truth_readers']} on {differ} studies")
    readers = sorted(READER_FILES)
    case_col, slot_col, reader_col = ([], [], [])
    per_finding = {f: [] for f in COLUMNS}
    for slot, r in enumerate(readers):
        case_col += ids
        slot_col += [slot] * len(ids)
        reader_col += [r] * len(ids)
        for f in COLUMNS:
            per_finding[f].append(calls[r][f])
    reads = long_reads(case_col, slot_col, reader_col, {f: np.concatenate(v) for f, v in per_finding.items()})
    labels = pd.concat([pd.DataFrame({'case_id': ids, 'finding': f, 'label': released[f], 'source': 'released ground truth (majority of bc1, bc2, bc3, bc5, bc7)'}) for f in COLUMNS], ignore_index=True)
    listing = read_csv_defensively(dcfg['image_list_csv'], usecols=['Path'])
    listing['case_id'] = [study_id(p) for p in listing['Path']]
    stems = ['_'.join(p.split('/')[-3:]).rsplit('.', 1)[0] for p in listing['Path']]
    listing['image_id'] = stems
    listing['view'] = ['frontal' if s.endswith('_frontal') else 'lateral' if s.endswith('_lateral') else '' for s in stems]
    if (listing['view'] == '').any() or set(listing['case_id']) != set(ids):
        raise ValueError(f"[{owner}] the image list names a view other than frontal and lateral, or studies other than the radiologists'")
    frontal = listing[listing['view'] == 'frontal'].sort_values(['case_id', 'image_id']).reset_index(drop=True)
    p224 = [os.path.join(dcfg['images_224'], f'{s}.png') for s in frontal['image_id']]
    p512 = [os.path.join(dcfg['images_512'], f'{s}.png') for s in frontal['image_id']]
    absent = [p for p in p224 + p512 if not os.path.exists(p)]
    if absent:
        raise ValueError(f'[{owner}] {len(absent)} stored images are missing, first: {absent[0]}')
    without = sorted(set(ids) - set(frontal['case_id']))
    if without:
        raise ValueError(f'[{owner}] {len(without)} studies have no frontal image, first: {without[0]}')
    patients = [c.split('/')[0] for c in ids]
    cases = pd.DataFrame({'case_id': ids, 'group_id': patients, 'patient_id': patients, 'n_frontal': frontal.groupby('case_id').size().reindex(ids).to_numpy()})
    images = pd.DataFrame({'case_id': frontal['case_id'], 'image_id': frontal['image_id'], 'view': frontal['view'], 'path_224': [rel_to_root(p, root) for p in p224], 'path_512': [rel_to_root(p, root) for p in p512]})
    return {'cases': cases, 'images': images, 'reads': reads, 'labels': labels}
