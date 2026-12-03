"""
analysis/disjoint_training.py
Created on November 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
from analysis.dependence import contrast, enough_cases, pair_statistics
from analysis.operating_points import dataset_references
from analysis.pairs import PROJECT, ai_calls, finding_pairs, pair_design, primary_rule, summaries_over_sets
from config.serde import read_config
from data_loader.build_utils import file_signature
from Inference.report_utils import stat_row
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic
from Inference.stats_utils import cluster_weights, shift_reflect_p
VERSION = 1
HEAD_LABELS = 'VinDr-CXR'
PANELS = ('all', 'disjoint')

def training_sources(reader: Dict) -> frozenset:
    data = set(reader.get('training_data', ()))
    if reader.get('tag') == 'cxr' and reader.get('family') == 'head':
        data.add(HEAD_LABELS)
    return frozenset(data)

def disjoint(a: Dict, b: Dict) -> bool:
    sa, sb = (training_sources(a), training_sources(b))
    return bool(sa) and bool(sb) and (not sa & sb)

def output_dir(cfg: Dict) -> str:
    return os.path.join(os.path.dirname(cfg['outputs']['final_tables_dir']), 'analysis_validation', 'disjoint_training')

def dataset_rows(cfg: Dict, dataset: str, refs: Dict, ai: Dict[str, Dict], rule: str) -> List[Dict]:
    scfg, dcfg = (cfg['stats'], cfg['dependence'])
    W = cluster_weights(refs['groups'], int(scfg['n_boot']), int(scfg['boot_seed']), dtype=np.float64)
    points = {k: {} for k in ('HA',) + PANELS}
    boots = {k: {} for k in ('HA',) + PANELS}
    for finding in refs['findings']:
        for p in finding_pairs(refs, finding, ai, False, True):
            if not p['level'] or p['type'] not in ('HA', 'AA-cross'):
                continue
            panels = ('HA',) if p['type'] == 'HA' else ('all', 'disjoint') if disjoint(ai[p['first']]['reader'], ai[p['second']]['reader']) else ('all',)
            st = pair_statistics(p['cells'], W, int(scfg['n_perm']), int(scfg['boot_seed']))
            if not enough_cases(st, int(dcfg['min_positive_cases'])):
                continue
            for k in panels:
                points[k].setdefault(finding, []).append(st['log_or_miss'])
                boots[k].setdefault(finding, []).append(np.asarray(st['boot_log_or_miss'], dtype=np.float64))
    rows = []
    for panel in PANELS:
        bf = {f: np.stack(v, axis=1) for f, v in boots['HA'].items()}
        bs = {f: np.stack(v, axis=1) for f, v in boots[panel].items()}
        out = contrast(points['HA'], points[panel], bf, bs)
        base = {'dataset': dataset, 'rule': rule, 'design': refs['design'], 'panel': panel, 'contrast': 'HA_minus_AA-cross', 'subset': 'radiologist_level', 'measure': 'median_log_or_difference'}
        for f, (point, reps) in out['per_finding'].items():
            rows.append({**base, 'finding': f, 'n_first': len(points['HA'][f]), 'n_second': len(points[panel][f]), **stat_row(point, shift_reflect_p(reps, point), len(points['HA'][f]) + len(points[panel][f]))})
        if out['per_finding']:
            point, reps = out['summary']
            n = len(out['per_finding'])
            rows.append({**base, 'finding': 'summary', 'n_first': n, 'n_second': n, **stat_row(point, shift_reflect_p(reps, point), n)})
    return rows

def main_disjoint_training(cfg_path: str, readers) -> pd.DataFrame:
    cfg = read_config(cfg_path)[PROJECT]
    rule = primary_rule(cfg, 'cxr')
    out_dir = output_dir(cfg)
    os.makedirs(out_dir, exist_ok=True)
    attempts, paths = ([], [])
    for dataset in cfg['dependence']['datasets']['cxr']:
        refs = dataset_references(cfg, dataset, design=pair_design(cfg, dataset))
        if max((refs['per'][f]['H'].shape[1] for f in refs['findings'])) < 2:
            continue
        ai, missing = ai_calls(cfg, dataset, readers(cfg), rule)
        if missing or not ai:
            raise MissingInput(f"[disjoint training] {dataset}: no operating points of {', '.join(missing) or 'any reader'}")
        for rid, d in ai.items():
            if not np.array_equal(d['case_ids'], refs['case_ids']) or d['findings'] != refs['findings']:
                raise ValueError(f'[disjoint training] the operating points of {rid} on {dataset} are not on the reference cases and findings')
        path = os.path.join(out_dir, f'{dataset}.csv')
        params = {'stage': 'disjoint_training', 'version': VERSION, 'dataset': dataset, 'rule': rule, 'design': refs['design'], 'references': refs['identity'], 'min_positive_cases': int(cfg['dependence']['min_positive_cases']), 'n_boot': int(cfg['stats']['n_boot']), 'n_perm': int(cfg['stats']['n_perm']), 'boot_seed': int(cfg['stats']['boot_seed']), 'points': {rid: d['signature'] for rid, d in sorted(ai.items())}, 'training': {rid: sorted(training_sources(d['reader'])) for rid, d in sorted(ai.items())}}

        def build(dataset=dataset, refs=refs, ai=ai, path=path):
            write_csv_atomic(pd.DataFrame(dataset_rows(cfg, dataset, refs, ai, rule)), path)

        def valid(path=path):
            return os.path.exists(path) and os.path.getsize(path) > 1
        attempts.append((f'disjoint_training_{dataset}', lambda wait, dataset=dataset, path=path, params=params, valid=valid, build=build: run_build_unit(cfg, f'disjoint_training_{dataset}', path, params, valid, build, wait=wait)))
        paths.append(path)
    run_build_units(attempts, '[disjoint training]')
    table = pd.concat([pd.read_csv(p, float_precision='round_trip', low_memory=False) for p in paths], ignore_index=True)
    table = summaries_over_sets(table)
    summary = os.path.join(out_dir, 'disjoint_training.csv')
    write_csv_atomic(table, summary)
    for path in paths:
        append_status(status_path(cfg, 'disjoint_training'), f'Disjoint training: {os.path.basename(path)} {file_signature(path)}')
    return table
