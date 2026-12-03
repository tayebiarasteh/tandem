"""
data_loader/sources/cq500.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import pandas as pd
from data_loader.build_utils import long_reads, read_csv_defensively, rel_to_root
from data_loader.findings import CQ500_ALL
COLUMNS = {'ich': 'ICH', 'iph': 'IPH', 'ivh': 'IVH', 'sdh': 'SDH', 'edh': 'EDH', 'sah': 'SAH', 'chronic_bleed': 'ChronicBleed', 'fracture': 'Fracture', 'calvarial_fracture': 'CalvarialFracture', 'other_fracture': 'OtherFracture', 'mass_effect': 'MassEffect', 'midline_shift': 'MidlineShift'}
READERS = ('R1', 'R2', 'R3')

def inputs(dcfg: Dict) -> List[str]:
    return [dcfg['reads_csv'], dcfg['index_csv']]

def build(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    owner = 'cq500'
    if set(COLUMNS) != set(CQ500_ALL):
        raise ValueError(f'[{owner}] the column map and the CQ500 vocabulary differ')
    r = read_csv_defensively(dcfg['reads_csv'], dtype=str)
    need = ['name', 'Category'] + [f'{rd}:{c}' for rd in READERS for c in COLUMNS.values()]
    missing = [c for c in need if c not in r.columns]
    if missing:
        raise ValueError(f'[{owner}] reads.csv lacks {missing}')
    r['name'] = r['name'].str.strip()
    if r['name'].duplicated().any():
        raise ValueError(f'[{owner}] a scan appears twice in reads.csv')
    r = r.sort_values('name', key=lambda s: s.str.extract('(\\d+)$')[0].astype(int)).reset_index(drop=True)
    ids = r['name'].tolist()
    idx = read_csv_defensively(dcfg['index_csv'], dtype=str)
    vol = idx[idx['kind'] == 'volume'].set_index('source')
    if not set(idx['source']) <= set(ids):
        raise ValueError(f'[{owner}] the stored index names scans that reads.csv does not')
    case_ids, slots, readers, calls = ([], [], [], {f: [] for f in COLUMNS})
    for k, rd in enumerate(READERS):
        case_ids += ids
        slots += [k] * len(ids)
        readers += [rd] * len(ids)
        for f, c in COLUMNS.items():
            v = pd.to_numeric(r[f'{rd}:{c}'], errors='raise')
            if not v.isin([0, 1]).all():
                raise ValueError(f'[{owner}] {rd}:{c} has values outside 0 and 1')
            calls[f] += v.astype(int).tolist()
    has_thick = [int(s in vol.index) for s in ids]
    cases = pd.DataFrame({'case_id': ids, 'group_id': ids, 'patient_id': ids, 'category': r['Category'].to_numpy(), 'has_thick_series': has_thick})
    images = pd.DataFrame({'case_id': [s for s in ids if s in vol.index], 'image_id': [s for s in ids if s in vol.index], 'view': '', 'path_volume': [rel_to_root(os.path.join(dcfg['dir'], vol.at[s, 'file']), root) for s in ids if s in vol.index]})
    return {'cases': cases, 'images': images, 'reads': long_reads(case_ids, slots, readers, calls)}
