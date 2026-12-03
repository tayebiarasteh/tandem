"""
readers_cxr/leaderboard.py
Created on November 3, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from itertools import combinations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import content_signature, file_signature, read_csv_defensively
from data_loader.references import read_reference, table_path
from data_loader.sources.chexpert_test import PREDICTIONS, labels_folder, study_id
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_if_changed, write_npz_atomic
from readers.panel import LEADERBOARD, LEADERBOARD_DUPLICATES
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1
COLUMNS = {'atelectasis': 'Atelectasis', 'cardiomegaly': 'Cardiomegaly', 'consolidation': 'Consolidation', 'edema': 'Edema', 'pleural_effusion': 'Pleural Effusion'}

def predictions(folder: str, model: str, case_ids: List[str]) -> np.ndarray:
    t = read_csv_defensively(os.path.join(folder, PREDICTIONS.format(model=model)))
    t['case_id'] = [study_id(s) for s in t['Study']]
    missing = [c for c in COLUMNS.values() if c not in t.columns]
    if missing or t['case_id'].duplicated().any():
        raise ValueError(f'[reader_inputs leaderboard] {model}: columns {missing} absent or a study repeats')
    t = t.set_index('case_id')
    absent = sorted(set(case_ids) - set(t.index))
    if absent:
        raise ValueError(f'[reader_inputs leaderboard] {model} has no prediction for {len(absent)} studies, first: {absent[0]}')
    return t.loc[case_ids, list(COLUMNS.values())].to_numpy(dtype=np.float64)

def median_spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    return float(np.median([spearmanr(a[:, j], b[:, j]).statistic for j in range(a.shape[1])]))

def groups(models: List[str], rho: Dict[Tuple[str, str], float], cut: float) -> List[Tuple[str, ...]]:
    parent = {m: m for m in models}

    def root(m):
        while parent[m] != m:
            m = parent[m]
        return m
    for (a, b), r in rho.items():
        if r >= cut:
            parent[root(b)] = root(a)
    out: Dict[str, List[str]] = {}
    for m in models:
        out.setdefault(root(m), []).append(m)
    return sorted((tuple(sorted(g)) for g in out.values()), key=lambda g: g[0])

def check_rules(models: List[str], scores: Dict[str, np.ndarray], duplicate_rho: float, lineage_rho: float) -> Dict:
    rho = {(a, b): median_spearman(scores[a], scores[b]) for a, b in combinations(models, 2)}
    duplicates = [g for g in groups(models, rho, duplicate_rho) if len(g) > 1]
    want = sorted((tuple(sorted(v)) for v in LEADERBOARD_DUPLICATES.values()))
    if duplicates != want:
        raise ValueError(f'[reader_inputs leaderboard] the duplicates at a median Spearman of {duplicate_rho} are {duplicates}, while the registry names {want}')
    kept = [m for m in models if m in LEADERBOARD]
    lineages = groups(kept, {k: v for k, v in rho.items() if k[0] in LEADERBOARD and k[1] in LEADERBOARD}, lineage_rho)
    registry: Dict[str, List[str]] = {}
    for m in kept:
        registry.setdefault(LEADERBOARD[m][0], []).append(m)
    want_lineages = sorted((tuple(sorted(g)) for g in registry.values()), key=lambda g: g[0])
    if lineages != want_lineages:
        raise ValueError(f'[reader_inputs leaderboard] the lineages at a median Spearman of {lineage_rho} are {lineages}, while the registry names {want_lineages}')
    return {'duplicates': duplicates, 'lineages': lineages, 'rho': {f'{a}|{b}': v for (a, b), v in sorted(rho.items())}}

def main_leaderboard_reads(cfg_path: str) -> None:
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    lcfg = cfg['leaderboard']
    dataset = lcfg['dataset']
    if not os.path.exists(table_path(cfg, dataset, 'cases')):
        raise MissingInput(f'[reader_inputs leaderboard] no references for {dataset}; run main_build_references(cfg, {dataset!r}) first')
    folder = labels_folder(cfg['datasets'][dataset], list(lcfg['models']))
    case_ids = read_reference(cfg, dataset, 'cases')['case_id'].astype(str).tolist()
    models = sorted(lcfg['models'])
    scores = {m: predictions(folder, m, case_ids) for m in models}
    found = check_rules(models, scores, float(lcfg['duplicate_rho']), float(lcfg['lineage_rho']))
    attempts = []
    for m in sorted(LEADERBOARD):
        reader = f'cxr__lb_{m}'
        out = score_cache_path(cfg, reader, dataset)
        src = os.path.join(folder, PREDICTIONS.format(model=m))
        params = {'stage': 'reader_inputs', 'version': VERSION, 'reader': reader, 'model': m, 'predictions': content_signature(src), 'findings': list(COLUMNS), 'cases': file_signature(table_path(cfg, dataset, 'cases')), 'rules': {'duplicate_rho': float(lcfg['duplicate_rho']), 'lineage_rho': float(lcfg['lineage_rho'])}}

        def build(m=m, out=out, reader=reader):
            write_npz_atomic(out, scores=scores[m].astype(np.float32), findings=np.array(list(COLUMNS), dtype=object), image_ids=np.array(case_ids, dtype=object), case_ids=np.array(case_ids, dtype=object))
            append_status(status_path(cfg, 'reader_inputs'), f'{reader} {dataset}: {len(case_ids)} studies from the released predictions')

        def valid(out=out):
            try:
                with np.load(out, allow_pickle=True) as z:
                    return z['case_ids'].astype(str).tolist() == case_ids and z['scores'].shape == (len(case_ids), len(COLUMNS))
            except (OSError, KeyError, ValueError):
                return False
        attempts.append((f'reader_inputs_{reader}__{dataset}', lambda wait, o=out, p=params, v=valid, b=build, r=reader: run_build_unit(cfg, f'reader_inputs_{r}__{dataset}', o, p, v, b, wait=wait)))
    run_build_units(attempts, '[reader_inputs leaderboard]')
    write_csv_if_changed(pd.DataFrame({'pair': list(found['rho']), 'median_spearman': list(found['rho'].values())}), os.path.join(cfg['scores']['dir'], 'leaderboard_rho.csv'))
