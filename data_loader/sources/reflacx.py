"""
data_loader/sources/reflacx.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
from data_loader.build_utils import find_column, long_reads, read_csv_defensively, rel_to_root
PHASE_LABELS = {1: {'cardiomegaly': ('Enlarged cardiac silhouette',), 'consolidation': ('Consolidation',), 'atelectasis': ('Atelectasis',), 'pneumothorax': ('Pneumothorax',), 'nodule_mass': ('Nodule', 'Mass'), 'pleural_effusion': ('Pleural effusion',), 'pleural_thickening': ('Pleural thickening',), 'pulmonary_fibrosis': ('Fibrosis',)}, 2: {'cardiomegaly': ('Enlarged cardiac silhouette',), 'consolidation': ('Consolidation',), 'atelectasis': ('Atelectasis',), 'pneumothorax': ('Pneumothorax',), 'nodule_mass': ('Lung nodule or mass',)}}

def inputs(dcfg: Dict) -> List[str]:
    if len(dcfg['phase_csvs']) != len(PHASE_LABELS):
        raise ValueError(f"[reflacx] phase_csvs names {len(dcfg['phase_csvs'])} files for {len(PHASE_LABELS)} phases")
    return list(dcfg['phase_csvs']) + [dcfg['mimic_master_csv']]

def build(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    owner = 'reflacx'
    threshold = int(dcfg['certainty_present'])
    frames, calls, cert = ([], {}, {})
    for (phase, labels), path in zip(sorted(PHASE_LABELS.items()), dcfg['phase_csvs']):
        t = read_csv_defensively(path, dtype=str)
        cols = {k: find_column(t, (k,), owner, k) for k in ('id', 'dicom_id', 'subject_id')}
        t = t.rename(columns={v: k for k, v in cols.items()})
        t['phase'] = phase
        for f, names in labels.items():
            vals = np.max(np.stack([pd.to_numeric(t[find_column(t, (n,), owner, n)], errors='raise').to_numpy(dtype=float) for n in names]), axis=0)
            if np.isnan(vals).any() or not np.isin(vals, np.arange(6)).all():
                raise ValueError(f'[{owner}] phase {phase}, {f}: certainties outside 0 to 5')
            t[f'cert__{f}'] = vals
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    per_image = t.groupby('dicom_id').size()
    if not (per_image == 5).all():
        raise ValueError(f'[{owner}] readings per image of phases 1 and 2: {per_image.value_counts().to_dict()}, not 5 everywhere')
    t['reader'] = ''
    t = t.sort_values(['dicom_id', 'id']).reset_index(drop=True)
    t['slot'] = t.groupby('dicom_id').cumcount()
    for f in sorted({f for labels in PHASE_LABELS.values() for f in labels}):
        keep = t[f'cert__{f}'].notna() if f'cert__{f}' in t else pd.Series(False, index=t.index)
        calls[f] = (t.loc[keep, f'cert__{f}'] >= threshold).astype(int)
        cert[f] = t.loc[keep, f'cert__{f}']
    long = pd.concat([long_reads(t.loc[calls[f].index, 'dicom_id'].tolist(), t.loc[calls[f].index, 'slot'].tolist(), t.loc[calls[f].index, 'reader'].tolist(), {f: calls[f].to_numpy()}, {'certainty': {f: cert[f].to_numpy()}}) for f in calls], ignore_index=True)
    mimic = read_csv_defensively(dcfg['mimic_master_csv'], usecols=['jpg_rel_path', 'subject_id'])
    mimic['dicom_id'] = mimic['jpg_rel_path'].str.rsplit('/', n=1).str[-1].str.replace('.jpg', '', regex=False)
    img = t.drop_duplicates('dicom_id')[['dicom_id', 'subject_id', 'phase']].merge(mimic[['dicom_id', 'jpg_rel_path']], on='dicom_id', how='left')
    if img['jpg_rel_path'].isna().any():
        raise ValueError(f"[{owner}] {int(img['jpg_rel_path'].isna().sum())} REFLACX images are not in the MIMIC-CXR master list")
    tail = img['jpg_rel_path'].str.replace('mimic-cxr-jpg/files/', '', n=1, regex=False)
    p224 = [os.path.join(dcfg['images_224'], r) for r in tail]
    p512 = [os.path.join(dcfg['images_512'], r) for r in tail]
    absent = [p for p in p224 + p512 if not os.path.exists(p)]
    if absent:
        raise ValueError(f'[{owner}] {len(absent)} stored images are missing, first: {absent[0]}')
    ids = img['dicom_id'].tolist()
    sid = img['subject_id'].astype(str).str.strip().tolist()
    cases = pd.DataFrame({'case_id': ids, 'group_id': sid, 'patient_id': sid, 'phase': img['phase'].to_numpy()})
    images = pd.DataFrame({'case_id': ids, 'image_id': ids, 'view': '', 'path_224': [rel_to_root(p, root) for p in p224], 'path_512': [rel_to_root(p, root) for p in p512]})
    return {'cases': cases, 'images': images, 'reads': long}
