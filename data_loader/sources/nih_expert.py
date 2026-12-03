"""
data_loader/sources/nih_expert.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
from data_loader.build_utils import find_column, long_reads, read_csv_defensively, rel_to_root, yes_no
IMAGE = ('Image Index', 'Image ID', 'image_id', 'Image')
READER = ('Reader ID', 'reader_id', 'Reader')
FOUR = {'airspace_opacity': ('Airspace opacity', 'Airspace_Opacity', 'Opacity'), 'pneumothorax': ('Pneumothorax',), 'nodule_mass': ('Nodule or mass', 'Nodule/mass', 'Nodule_Mass', 'Nodule mass'), 'fracture': ('Fracture',)}
ALL = {'cardiomegaly': (('Cardiomegaly',),), 'pleural_effusion': (('Effusion', 'Pleural effusion', 'Pleural_Effusion'),), 'consolidation': (('Consolidation',),), 'atelectasis': (('Atelectasis',),), 'pneumothorax': (('Pneumothorax',),), 'nodule_mass': (('Nodule',), ('Mass',)), 'pleural_thickening': (('Pleural Thickening', 'Pleural_Thickening'),), 'infiltration': (('Infiltration', 'Infiltrate'),), 'pulmonary_fibrosis': (('Fibrosis', 'Pulmonary fibrosis'),)}

def inputs(dcfg: Dict) -> List[str]:
    return [dcfg['readers_csv'], dcfg['labels_csv'], dcfg['master_csv']]

def _master(dcfg: Dict) -> pd.DataFrame:
    return read_csv_defensively(dcfg['master_csv'], usecols=['image_id', 'img_rel_path', 'patient_id', 'split', 'age', 'gender', 'view_position'])

def _image_key(values: pd.Series, master: pd.DataFrame, owner: str) -> pd.Series:
    known = set(master['image_id'])
    keys = values.astype(str).str.strip()
    keys = keys.where(keys.isin(known), keys + '.png')
    absent = sorted(set(keys) - known)
    if absent:
        raise ValueError(f'[{owner}] {len(absent)} image ids are not in the NIH master list, first: {absent[0]}')
    return keys

def _cases_and_images(ids: List[str], master: pd.DataFrame, dcfg: Dict, root: str, owner: str) -> Dict[str, pd.DataFrame]:
    m = master.set_index('image_id').loc[ids]
    if m['patient_id'].isna().any():
        raise ValueError(f'[{owner}] an image has no patient id in the master list')
    p224 = [os.path.join(dcfg['images_224'], r) for r in m['img_rel_path']]
    p512 = [os.path.join(dcfg['images_512'], r) for r in m['img_rel_path']]
    absent = [p for p in p224 + p512 if not os.path.exists(p)]
    if absent:
        raise ValueError(f'[{owner}] {len(absent)} stored images are missing, first: {absent[0]}')
    pid = m['patient_id'].astype(int).astype(str).tolist()
    cases = pd.DataFrame({'case_id': ids, 'group_id': pid, 'patient_id': pid, 'age': m['age'].to_numpy(), 'sex': m['gender'].to_numpy(), 'view': m['view_position'].to_numpy(), 'nih_split': m['split'].to_numpy()})
    images = pd.DataFrame({'case_id': ids, 'image_id': ids, 'view': m['view_position'].to_numpy(), 'path_224': [rel_to_root(p, root) for p in p224], 'path_512': [rel_to_root(p, root) for p in p512]})
    return {'cases': cases, 'images': images}

def _slots(t: pd.DataFrame, image_col: str, reader_col: str) -> pd.DataFrame:
    t = t.sort_values([image_col, reader_col]).reset_index(drop=True)
    t['slot'] = t.groupby(image_col).cumcount()
    return t

def build_four_findings(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    owner = 'nih_4findings'
    master = _master(dcfg)
    lab = read_csv_defensively(dcfg['labels_csv'], dtype=str)
    lab_img = find_column(lab, IMAGE, owner, 'the image')
    lab_cols = {f: find_column(lab, c, owner, f) for f, c in FOUR.items()}
    lab = lab.dropna(subset=list(lab_cols.values()))
    lab['key'] = _image_key(lab[lab_img], master, owner)
    ids = sorted(lab['key'].unique())
    reads = read_csv_defensively(dcfg['readers_csv'], dtype=str)
    img_col, rdr_col = (find_column(reads, IMAGE, owner, 'the image'), find_column(reads, READER, owner, 'the reader'))
    read_cols = {f: find_column(reads, c, owner, f) for f, c in FOUR.items()}
    reads['key'] = _image_key(reads[img_col], master, owner)
    reads = reads[reads['key'].isin(set(ids))].copy()
    n_calls = reads.groupby(['key', rdr_col])[list(read_cols.values())].nunique()
    conflicts = {(k, str(r), f) for f, col in read_cols.items() for k, r in n_calls.index[n_calls[col] > 1]}
    reads = _slots(reads.drop_duplicates(['key', rdr_col]).copy(), 'key', rdr_col)
    calls, hedge = ({}, {})
    for f, col in read_cols.items():
        v = yes_no(reads[col], owner, ('YES', 'NO', 'HEDGE'))
        calls[f], hedge[f] = ((v == 'YES').astype(int).to_numpy(), (v == 'HEDGE').astype(float).to_numpy())
    long = long_reads(reads['key'].tolist(), reads['slot'].tolist(), reads[rdr_col].astype(str).tolist(), calls, {'hedge': hedge})
    if conflicts:
        differ = np.array([(c, r, f) in conflicts for c, r, f in zip(long['case_id'], long['reader'], long['finding'])])
        long = long[~differ].reset_index(drop=True)
    labels = pd.concat([pd.DataFrame({'case_id': lab['key'].to_numpy(), 'finding': f, 'label': (yes_no(lab[c], owner) == 'YES').astype(int).to_numpy(), 'source': 'adjudicated'}) for f, c in lab_cols.items()], ignore_index=True)
    return {**_cases_and_images(ids, master, dcfg, root, owner), 'reads': long, 'labels': labels}

def _merged_calls(t: pd.DataFrame, owner: str) -> Dict[str, np.ndarray]:
    out = {}
    for f, groups in ALL.items():
        cols = [find_column(t, c, owner, f) for c in groups]
        out[f] = np.max(np.stack([(yes_no(t[c], owner) == 'YES').to_numpy() for c in cols]), axis=0).astype(int)
    return out

def build_all_findings(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    owner = 'nih_810'
    master = _master(dcfg)
    reads = read_csv_defensively(dcfg['readers_csv'], dtype=str)
    img_col, rdr_col = (find_column(reads, IMAGE, owner, 'the image'), find_column(reads, READER, owner, 'the reader'))
    reads['key'] = _image_key(reads[img_col], master, owner)
    reads = _slots(reads, 'key', rdr_col)
    ids = sorted(reads['key'].unique())
    long = long_reads(reads['key'].tolist(), reads['slot'].tolist(), reads[rdr_col].astype(str).tolist(), _merged_calls(reads, owner))
    lab = read_csv_defensively(dcfg['labels_csv'], dtype=str)
    lab['key'] = _image_key(lab[find_column(lab, IMAGE, owner, 'the image')], master, owner)
    merged = _merged_calls(lab, owner)
    labels = pd.concat([pd.DataFrame({'case_id': lab['key'].to_numpy(), 'finding': f, 'label': v, 'source': 'released majority of 3 readers'}) for f, v in merged.items()], ignore_index=True)
    return {**_cases_and_images(ids, master, dcfg, root, owner), 'reads': long, 'labels': labels}
