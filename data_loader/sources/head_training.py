"""
data_loader/sources/head_training.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import glob
import os
from typing import Dict, List
import pandas as pd
from data_loader.build_utils import rel_to_root
from data_loader.findings import GLEASON_4_5

def sicapv2_inputs(dcfg: Dict) -> List[str]:
    return [os.path.join(dcfg['dir'], f) for f in dcfg['partition_files']] + [os.path.join(dcfg['dir'], dcfg['images_dir']), os.path.join(dcfg['dir'], dcfg['wsi_labels'])]

def _patient_of(dcfg: Dict, slides: pd.Series) -> pd.Series:
    path = os.path.join(dcfg['dir'], dcfg['wsi_labels'])
    w = pd.read_excel(path, dtype=str)
    slide_col = next((c for c in w.columns if 'slide' in c.lower() or 'wsi' in c.lower()), None)
    patient_col = next((c for c in w.columns if 'patient' in c.lower()), None)
    if not (slide_col and patient_col):
        raise ValueError(f'[sicapv2] {path} has no slide and patient columns; its columns are {list(w.columns)}')
    mapping = {str(a).strip(): str(b).strip() for a, b in zip(w[slide_col], w[patient_col]) if pd.notna(a) and pd.notna(b) and str(b).strip()}
    patient = slides.map(mapping)
    unnamed = sorted(set(slides[patient.isna()]))
    if unnamed:
        raise ValueError(f'[sicapv2] {len(unnamed)} slides have no patient mapping; first: {unnamed[0]}')
    return patient

def build_sicapv2(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    owner = 'sicapv2'
    parts = [pd.read_excel(os.path.join(dcfg['dir'], f), dtype=str) for f in dcfg['partition_files']]
    t = pd.concat(parts, ignore_index=True).drop_duplicates('image_name')
    need = [c for c in ('image_name', 'NC', 'G3', 'G4', 'G5') if c not in t.columns]
    if need:
        raise ValueError(f'[{owner}] the partition files lack {need}; their columns are {list(t.columns)}')
    onehot = t[[c for c in ('NC', 'G3', 'G4', 'G5', 'G4C') if c in t.columns]].astype(float).astype(int)
    if not (onehot.sum(axis=1) >= 1).all():
        raise ValueError(f'[{owner}] a patch has no label')
    t['stem'] = t['image_name'].str.strip().str.replace('\\.(jpg|png)$', '', regex=True)
    t['slide'] = t['stem'].str.split('_').str[0]
    positive = onehot[[c for c in ('G4', 'G5', 'G4C') if c in onehot.columns]].max(axis=1)
    folder = os.path.join(dcfg['dir'], dcfg['images_dir'])
    found = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(folder, '*'))}
    absent = [s for s in t['stem'] if s not in found]
    if absent:
        raise ValueError(f'[{owner}] {len(absent)} patches of the partition files are not in {folder}, first: {absent[0]}')
    t['patient'] = _patient_of(dcfg, t['slide'])
    t = t.assign(label=positive.to_numpy()).sort_values('stem').reset_index(drop=True)
    cases = pd.DataFrame({'case_id': t['stem'], 'group_id': t['patient'], 'patient_id': t['patient'], 'slide': t['slide']})
    images = pd.DataFrame({'case_id': t['stem'], 'image_id': t['stem'], 'view': '', 'path_512': [rel_to_root(found[s], root) for s in t['stem']]})
    labels = pd.DataFrame({'case_id': t['stem'], 'finding': GLEASON_4_5, 'label': t['label'].astype(int), 'source': 'patch label'})
    return {'cases': cases, 'images': images, 'labels': labels}
