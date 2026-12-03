"""
data_loader/references.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import os
from functools import partial
from typing import Callable, Dict, List, Tuple
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import assign_folds, file_signature, read_csv_defensively, rel_to_root, require_files
from data_loader.sources import chexpert_test, cq500, gleason2019, head_training, nih_expert, question_sets, reflacx, vindr_cxr
from Inference.resume_utils import append_status, run_build_unit, run_build_units, status_path, write_csv_atomic
PROJECT = 'Tandem'
BUILD_VERSION = 1
DATASETS: Dict[str, Tuple[Callable, Callable, str, Tuple[str, ...]]] = {'vindr_cxr': (vindr_cxr.inputs, vindr_cxr.build_train, 'vindr_cxr', ('images', 'reads')), 'vindr_cxr_test': (vindr_cxr.inputs, vindr_cxr.build_test, 'vindr_cxr', ('images', 'labels')), 'nih_4findings': (nih_expert.inputs, nih_expert.build_four_findings, 'nih_4findings', ('images', 'reads', 'labels')), 'nih_810': (nih_expert.inputs, nih_expert.build_all_findings, 'nih_810', ('images', 'reads', 'labels')), 'reflacx': (reflacx.inputs, reflacx.build, 'reflacx', ('images', 'reads')), 'chexpert_test': (chexpert_test.inputs, chexpert_test.build, 'chexpert_test', ('images', 'reads', 'labels')), 'cq500': (cq500.inputs, cq500.build, 'cq500', ('images', 'reads')), 'gleason2019': (gleason2019.inputs, gleason2019.build, 'gleason2019', ('images', 'reads')), 'sicapv2': (head_training.sicapv2_inputs, head_training.build_sicapv2, 'sicapv2', ('images', 'labels'))}
_MODULE_OF = {'vindr_cxr': vindr_cxr, 'vindr_cxr_test': vindr_cxr, 'nih_4findings': nih_expert, 'nih_810': nih_expert, 'reflacx': reflacx, 'chexpert_test': chexpert_test, 'cq500': cq500, 'gleason2019': gleason2019, 'sicapv2': head_training}
for _name, (_qset, _source) in question_sets.QUESTION_SETS.items():
    DATASETS[_name] = (partial(question_sets.inputs, _qset), partial(question_sets.build, _qset, _source), 'question_sets', ('labels',))
    _MODULE_OF[_name] = question_sets
REQUIRED = {'cases': ('case_id', 'group_id', 'patient_id', 'fold'), 'images': ('case_id', 'image_id', 'view'), 'reads': ('case_id', 'finding', 'slot', 'reader', 'call'), 'labels': ('case_id', 'finding', 'label', 'source')}

def reference_dir(cfg: Dict, dataset: str) -> str:
    return os.path.join(cfg['references']['dir'], dataset)

def table_path(cfg: Dict, dataset: str, table: str) -> str:
    return os.path.join(reference_dir(cfg, dataset), f'{table}.csv')
ID_COLUMNS = ('case_id', 'group_id', 'patient_id', 'reader', 'image_id', 'series_id', 'finding', 'source', 'view')

def read_reference(cfg: Dict, dataset: str, table: str) -> pd.DataFrame:
    path = table_path(cfg, dataset, table)
    head = read_csv_defensively(path, nrows=0).columns
    return read_csv_defensively(path, dtype={c: str for c in ID_COLUMNS if c in head}, keep_default_na=False, na_values=[''], float_precision='round_trip')

def _code_digest(dataset: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.abspath(__file__), os.path.join(here, 'build_utils.py'), os.path.join(here, 'findings.py'), _MODULE_OF[dataset].__file__]
    if dataset in question_sets.QUESTION_SETS:
        files.append(os.path.join(here, 'sources', 'skin_reference.py'))
    h = hashlib.blake2b(digest_size=16)
    for f in files:
        with open(f, 'rb') as fh:
            h.update(os.path.basename(f).encode('utf-8') + b'\x00' + fh.read())
    return h.hexdigest()

def _rules(dcfg: Dict) -> Dict:

    def is_path(v):
        vals = v if isinstance(v, list) else list(v.values()) if isinstance(v, dict) else [v]
        return any((isinstance(x, str) and os.path.isabs(x) for x in vals))
    return {k: v for k, v in dcfg.items() if not is_path(v)}

def _params(cfg: Dict, root: str, dataset: str, paths: List[str]) -> Dict:
    rcfg = cfg['references']
    block = DATASETS[dataset][2]
    sig = {}
    for p in paths:
        try:
            name = rel_to_root(p, root)
        except ValueError:
            name = os.path.basename(p)
        sig[name] = file_signature(p) if os.path.isfile(p) else {'dir': True, 'n_files': len(os.listdir(p))}
    return {'stage': 'references', 'version': BUILD_VERSION, 'dataset': dataset, 'code': _code_digest(dataset), 'inputs': sig, 'rules': {'n_folds': int(rcfg['n_folds']), 'fold_seed': int(rcfg['fold_seed']), 'vlm_subset_size': int(rcfg['vlm_subset_size']), 'e7_unlabeled_size': int(rcfg['e7_unlabeled_size']), 'dataset': _rules(cfg['datasets'][block])}}

def _check(dataset: str, tables: Dict[str, pd.DataFrame]) -> None:
    cases = tables['cases']
    if cases.empty or cases['case_id'].duplicated().any():
        raise ValueError(f'[{dataset}] the cases are empty or a case id repeats')
    for col in ('group_id', 'patient_id'):
        bad = cases[col].isna() | cases[col].astype(str).str.strip().str.lower().isin(['', 'nan', 'none', '<na>'])
        if bad.any():
            raise ValueError(f'[{dataset}] {int(bad.sum())} cases have no {col}')
    known = set(cases['case_id'])
    for name, keys, col in (('reads', ['case_id', 'finding', 'slot'], 'call'), ('labels', ['case_id', 'finding'], 'label')):
        t = tables.get(name)
        if t is None:
            continue
        if t.duplicated(keys).any():
            raise ValueError(f'[{dataset}] {name} repeat a key of {keys}')
        if not t[col].isin([0, 1]).all():
            raise ValueError(f'[{dataset}] {name} hold values of {col} outside 0 and 1')
        if not set(t['case_id']) <= known:
            raise ValueError(f'[{dataset}] {name} name cases that the cases table does not')
    if 'images' in tables and (not set(tables['images']['case_id']) <= known):
        raise ValueError(f'[{dataset}] images name cases that the cases table does not')

def _counts(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    reads = tables.get('reads')
    if reads is not None:
        for f, g in reads.groupby('finding', sort=False):
            per_case = g.groupby('case_id')['call'].agg(['sum', 'count'])
            rows.append({'finding': f, 'cases_read': len(per_case), 'reads': int(per_case['count'].sum()), 'reads_positive': int(per_case['sum'].sum()), 'cases_any': int((per_case['sum'] >= 1).sum()), 'cases_majority': int((2 * per_case['sum'] > per_case['count']).sum()), 'cases_all': int((per_case['sum'] == per_case['count']).sum())})
    labels = tables.get('labels')
    if labels is not None:
        for f, g in labels.groupby('finding', sort=False):
            rows.append({'finding': f, 'cases_labeled': len(g), 'labels_positive': int(g['label'].sum())})
    out = pd.DataFrame(rows)
    return out.groupby('finding', sort=False).first().reset_index() if not out.empty else out

def _valid(cfg: Dict, dataset: str) -> bool:
    try:
        for table in ('cases',) + DATASETS[dataset][3]:
            path = table_path(cfg, dataset, table)
            cols = set(read_csv_defensively(path, nrows=1).columns)
            if not set(REQUIRED.get(table, ('case_id',) if table != 'series' else ())) <= cols:
                return False
        return len(read_csv_defensively(table_path(cfg, dataset, 'cases'), usecols=['case_id'])) > 0
    except (OSError, ValueError):
        return False

def main_build_references(cfg_path: str, dataset: str) -> None:
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    root = full['datasets_root']
    if dataset not in DATASETS:
        raise ValueError(f'[references] unknown dataset {dataset!r}; the datasets are {sorted(DATASETS)}')
    inputs, builder, block, extra = DATASETS[dataset]
    dcfg, rcfg = (cfg['datasets'][block], cfg['references'])
    paths = inputs(dcfg)
    require_files(f'references {dataset}', *paths)
    params = _params(cfg, root, dataset, paths)
    artifact = table_path(cfg, dataset, 'cases')

    def build():
        tables = builder(dcfg, rcfg, root)
        missing = [t for t in extra if t not in tables]
        if missing:
            raise ValueError(f'[references {dataset}] the builder returned no {missing}')
        cases = tables['cases'].copy()
        cases['fold'] = assign_folds(cases['patient_id'], int(rcfg['n_folds']), int(rcfg['fold_seed']))
        tables['cases'] = cases
        _check(dataset, tables)
        counts = _counts(tables)
        for name in extra:
            write_csv_atomic(tables[name], table_path(cfg, dataset, name))
        write_csv_atomic(counts, table_path(cfg, dataset, 'counts'))
        write_csv_atomic(cases, artifact)
        n_groups = cases['group_id'].nunique()
        append_status(status_path(cfg, 'references'), f"{dataset}: {len(cases)} cases, {n_groups} groups, tables {['cases', *extra, 'counts']}")

    def valid():
        return _valid(cfg, dataset)
    run_build_units([(f'references_{dataset}', lambda wait: run_build_unit(cfg, f'references_{dataset}', artifact, params, valid, build, wait=wait))], f'[references {dataset}]')
