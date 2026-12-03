"""
reported/context.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from analysis.operating_points import point_path
from config.serde import read_config
from data_loader.build_utils import read_csv_defensively
from data_loader.references import DATASETS, read_reference, table_path
from readers.panel import READERS, readers_of
from readers_cxr.controlled import controlled_models
from readers_cxr.public import chest_readers
from Inference.resume_utils import write_csv_atomic

class Inputs:

    def read(self, path):
        if not os.path.exists(path):
            return None
        try:
            t = read_csv_defensively(path, float_precision='round_trip')
        except pd.errors.EmptyDataError:
            return None
        return t if len(t) else None
PROJECT = 'Tandem'

def _context(kind: str, field: str, value, **ids) -> Dict:
    return {'kind': kind, **ids, 'field': field, 'value': '' if value is None else str(value)}

def dataset_rows(cfg: Dict, inp: Inputs) -> List[Dict]:
    modality = {ds: m for m, sets in cfg['dependence']['datasets'].items() for ds in sets}
    rows = []
    for ds in DATASETS:
        if not os.path.exists(table_path(cfg, ds, 'cases')):
            continue
        cases = read_reference(cfg, ds, 'cases')
        ids = {'modality': modality.get(ds, 'training'), 'dataset': ds}
        rows += [_context('dataset', 'cases', len(cases), **ids), _context('dataset', 'groups', cases['group_id'].nunique(), **ids), _context('dataset', 'patients', cases['patient_id'].nunique(), **ids), _context('dataset', 'folds', cases['fold'].nunique(), **ids), _context('dataset', 'design', cfg['designs'].get(ds, ''), **ids)]
        if os.path.exists(table_path(cfg, ds, 'images')):
            rows.append(_context('dataset', 'images', len(read_reference(cfg, ds, 'images')), **ids))
        if os.path.exists(table_path(cfg, ds, 'reads')):
            reads = read_reference(cfg, ds, 'reads')
            rows += [_context('dataset', 'human_slots', int(reads['slot'].max()) + 1 if len(reads) else 0, **ids), _context('dataset', 'named_readers', reads['reader'].replace('', np.nan).dropna().nunique(), **ids)]
        counts = inp.read(table_path(cfg, ds, 'counts'))
        for r in [] if counts is None else counts.to_dict(orient='records'):
            rows += [_context('dataset_finding', k, v, **ids, finding=r['finding']) for k, v in r.items() if k != 'finding']
    return rows

def reader_rows(cfg: Dict) -> Tuple[List[Dict], int]:
    rows, n = ([], 0)
    checkpoints = [r for r in chest_readers(cfg) if r['id'] not in {x['id'] for x in READERS}]
    for r in list(READERS) + checkpoints:
        n += 1
        for field in ('tag', 'family', 'developer', 'lineage', 'source', 'encoder', 'role', 'objective'):
            rows.append(_context('reader', field, r.get(field, ''), modality=r['tag'], reader=r['id']))
        rows.append(_context('reader', 'training_data', ';'.join(r.get('training_data', ())), modality=r['tag'], reader=r['id']))
        rows.append(_context('reader', 'members', ';'.join(r.get('members', ())), modality=r['tag'], reader=r['id']))
    for m in controlled_models(cfg):
        n += 1
        for field in ('recipe', 'data', 'objective', 'report', 'init', 'backbone_impl', 'size', 'seed', 'label_form', 'family'):
            rows.append(_context('reader', field, m.get(field, ''), modality='ctrl', reader=m['id']))
    return (rows, n)
POINT_MEMBERS = ('findings', 'rules', 'thresholds', 'radiologist_level', 'fpr_at_radiologist_sensitivity', 'auroc_calibration', 'target_fpr', 'target_sensitivity', 'credible', 'degenerate', 'distinct_values')
FINDING_MEMBERS = ('radiologist_level', 'fpr_at_radiologist_sensitivity', 'credible', 'degenerate', 'distinct_values')

def point_members(cfg: Dict, dataset: str, reader: str) -> Optional[Dict[str, np.ndarray]]:
    path = point_path(cfg, dataset, reader)
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in POINT_MEMBERS if k in z.files}

def chest_panel(cfg: Dict) -> List[Dict]:
    variants = [r for r in READERS if r['role'] == 'variant']
    return chest_readers(cfg) + variants + readers_of('vlm') + readers_of('vlm38') + controlled_models(cfg)

def point_rows(cfg: Dict) -> List[Dict]:
    rows = []
    for m, sets in cfg['dependence']['datasets'].items():
        readers = chest_panel(cfg) if m == 'cxr' else readers_of(m)
        for ds in sets:
            targets = False
            for r in readers:
                pts = point_members(cfg, ds, r['id'])
                if pts is None:
                    continue
                findings, rules = (list(pts['findings'].astype(str)), list(pts['rules'].astype(str)))
                ids = {'modality': m, 'dataset': ds, 'reader': r['id']}
                for j, f in enumerate(findings):
                    for key in FINDING_MEMBERS:
                        if key in pts and pts[key].shape[0] > j:
                            rows.append(_context('operating_point', key, float(pts[key][j]), **ids, finding=f))
                    if 'auroc_calibration' in pts:
                        rows.append(_context('operating_point', 'auroc_calibration_mean', float(np.nanmean(pts['auroc_calibration'][:, j])), **ids, finding=f))
                    for ri, rule in enumerate(rules):
                        for k in range(pts['thresholds'].shape[1]):
                            rows.append(_context('operating_point', f'threshold_{rule}_fold{k}', float(pts['thresholds'][ri, k, j]), **ids, finding=f))
                if not targets:
                    targets = True
                    for key in ('target_fpr', 'target_sensitivity'):
                        if key in pts:
                            for j, f in enumerate(findings):
                                for k in range(pts[key].shape[0]):
                                    rows.append(_context('operating_target', f'{key}_fold{k}', float(pts[key][k, j]), modality=m, dataset=ds, finding=f))
    return rows

def panel_rows(cfg: Dict, panels: Dict) -> List[Dict]:
    from analysis.rules import summary_paths, unit_coverage
    rc, rows = (cfg['rules'], [])
    modality_of = {d: m for m, ds in cfg['dependence']['datasets'].items() for d in ds}
    for dataset in dict.fromkeys(list(rc['human_pair_sets']) + list(cfg['groups']['designs_k3']) + list(rc['chosen_pair_datasets'].values())):
        m = modality_of[dataset]
        cov = unit_coverage(cfg, dataset, panels[m](cfg), *summary_paths(cfg, m, dataset, 'pairs'))
        rows += [_context('panel_coverage', 'readers', len(cov['panel']), modality=m, dataset=dataset), _context('panel_coverage', 'readers_with_points', len(cov['with_points']), modality=m, dataset=dataset), _context('panel_coverage', 'readers_newer_than_pair_units', len(cov['stale']), modality=m, dataset=dataset)]
    return rows

def main_context(cfg_path, output_csv):
    cfg = read_config(cfg_path)[PROJECT]
    panels = {'cxr': chest_readers, 'ct': lambda c: readers_of('ct'), 'path': lambda c: readers_of('path')}
    rows = dataset_rows(cfg, Inputs()) + reader_rows(cfg)[0] + point_rows(cfg) + panel_rows(cfg, panels)
    result = pd.DataFrame(rows)
    write_csv_atomic(result, output_csv)
    return result
