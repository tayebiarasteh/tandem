"""
data_loader/sources/question_sets.py
Created on November 3, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import pandas as pd
from data_loader.build_utils import read_csv_defensively
from data_loader.sources.skin_reference import SOURCE_FIELDS, reference_labels
QUESTION_SETS = {'qs_cxr__vindr_cxr': ('cxr', 'vindr_cxr'), 'qs_mammo__vindr_mammo': ('mammo', 'vindr_mammo'), 'qs_fundus__ddr': ('fundus', 'ddr'), 'qs_derm__isic2019': ('derm', 'isic2019'), 'qs_histo__nct_crc': ('histo', 'nct_crc'), 'qs_histo__pcam': ('histo', 'pcam'), 'qs_ct__bhsd': ('ct', 'bhsd'), 'qs_ct__lidc': ('ct', 'lidc'), 'qs_mri__brats2021': ('mri', 'brats2021'), 'qs_mri__picai': ('mri', 'picai'), 'qs_us__busbra': ('us', 'busbra'), 'qs_us__busi': ('us', 'busi'), 'qs_ext_aptos__aptos': ('ext_aptos', 'aptos'), 'qs_ext_idrid__idrid': ('ext_idrid', 'idrid'), 'qs_ext_messidor2__messidor2': ('ext_messidor2', 'messidor2'), 'qs_ext_cmmd__cmmd': ('ext_cmmd', 'cmmd'), 'qs_ext_cbis_ddsm__cbis_ddsm': ('ext_cbis_ddsm', 'cbis_ddsm'), 'qs_ext_breast__breast': ('ext_breast', 'breast'), 'qs_ext_busi__busi': ('ext_busi', 'busi'), 'qs_ext_camelyon17_h1__camelyon17': ('ext_camelyon17_h1', 'camelyon17'), 'qs_ext_camelyon17_h2__camelyon17': ('ext_camelyon17_h2', 'camelyon17'), 'qs_ext_chestxdet__chestxdet': ('ext_chestxdet', 'chestxdet'), 'qs_ext_padchest__padchest': ('ext_padchest', 'padchest'), 'qs_ext_taix__taix': ('ext_taix', 'taix'), 'qs_ext_cq500__cq500': ('ext_cq500', 'cq500'), 'qs_ext_ddi__ddi': ('ext_ddi', 'ddi'), 'qs_ext_fitzpatrick17k__fitzpatrick17k': ('ext_fitzpatrick17k', 'fitzpatrick17k'), 'qs_ext_derm7pt__derm7pt': ('ext_derm7pt', 'derm7pt'), 'qs_ext_padufes__padufes': ('ext_padufes', 'padufes'), 'qs_ext_picai__picai': ('ext_picai', 'picai')}

def dataset_name(qset: str, source: str) -> str:
    return f'qs_{qset}__{source}'

def manifest_path(dcfg: Dict, qset: str) -> str:
    return os.path.join(dcfg['manifests_dir'], f'manifest_{qset}.csv')

def inputs(qset: str, dcfg: Dict) -> List[str]:
    return [manifest_path(dcfg, qset)] + ([dcfg[SOURCE_FIELDS[qset]]] if qset in SOURCE_FIELDS else [])

def questions(dcfg: Dict, qset: str, source: str) -> pd.DataFrame:
    t = read_csv_defensively(manifest_path(dcfg, qset), usecols=['question_id', 'dataset', 'case_id', 'group_id', 'finding', 'label'], dtype={'question_id': str, 'dataset': str, 'case_id': str, 'group_id': str, 'finding': str})
    t = t[t['dataset'] == source].reset_index(drop=True)
    owner = f'question set {qset} {source}'
    if t.empty:
        raise ValueError(f'[{owner}] the manifest has no question of {source}')
    if t['question_id'].duplicated().any() or t.duplicated(['case_id', 'finding']).any():
        raise ValueError(f'[{owner}] a question or a (case, finding) repeats')
    if (t.groupby('case_id')['group_id'].nunique() > 1).any():
        raise ValueError(f'[{owner}] a case belongs to 2 groups')
    if not t['label'].isin([0, 1]).all():
        raise ValueError(f'[{owner}] labels outside 0 and 1')
    return t

def build(qset: str, source: str, dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    q = questions(dcfg, qset, source)
    q = q.assign(label=reference_labels(qset, q, dcfg))
    cases = q.drop_duplicates('case_id')[['case_id', 'group_id']].sort_values('case_id').reset_index(drop=True)
    cases['patient_id'] = cases['group_id']
    labels = q[['case_id', 'finding', 'label']].assign(label=q['label'].astype(int), source=f'question label of {qset}').sort_values(['finding', 'case_id'])
    return {'cases': cases, 'labels': labels.reset_index(drop=True)}
