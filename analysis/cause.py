"""
analysis/cause.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from itertools import combinations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from analysis.operating_points import dataset_references
from analysis.pair_cells import aa_cells
from analysis.pairs import ai_calls
from config.serde import read_config
from data_loader.build_utils import file_signature
from Inference.report_utils import add_fdr, stat_row
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic, write_csv_if_changed, write_npz_atomic
from Inference.stats_utils import jackknife_se, log_odds_ratio, t_test_p
PROJECT = 'Tandem'
VERSION = 1
FACTORS = ('same_data', 'overlapping_data', 'disjoint_data', 'same_objective', 'same_report', 'same_init', 'same_size', 'same_seed', 'same_recipe')
PANELS = ('',)
OWN = '__own'

def data_relation(a: str, b: str) -> str:
    if a == b:
        return 'same'
    if {a, b} == {'cxrh1', 'cxrh2'}:
        return 'disjoint'
    if 'taix' in (a, b):
        return 'different'
    return 'overlapping'

def pair_factors(a: Dict, b: Dict) -> np.ndarray:
    rel = data_relation(a['data'], b['data'])
    return np.array([rel == 'same', rel == 'overlapping', rel == 'disjoint', a['objective'] == b['objective'], a['report'] == b['report'], a['init'] == b['init'], a['size'] == b['size'], a['seed'] == b['seed'], a['recipe'] == b['recipe']], dtype=np.float64)

def kept_factors(fixed: np.ndarray, F: np.ndarray) -> List[int]:
    kept, X = ([], fixed)
    rank = np.linalg.matrix_rank(X)
    for j in range(F.shape[1]):
        trial = np.hstack([X, F[:, [j]]])
        r = np.linalg.matrix_rank(trial)
        if r > rank:
            kept.append(j)
            X, rank = (trial, r)
    return kept

def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]

def fit(y: np.ndarray, F: np.ndarray, fixed: np.ndarray, members: List[Tuple[str, str]]) -> Dict:
    n_fixed = fixed.shape[1]
    factor_keep = kept_factors(fixed, F)
    X = np.hstack([fixed, F[:, factor_keep]])
    beta = ols(y, X)
    models = sorted({m for p in members for m in p})
    loo = np.full((len(models), len(factor_keep)), np.nan)
    for i, m in enumerate(models):
        rows = np.array([m not in p for p in members])
        if rows.sum() > X.shape[1]:
            loo[i] = ols(y[rows], X[rows])[n_fixed:]
    coef = np.full(F.shape[1], np.nan)
    se = np.full(F.shape[1], np.nan)
    coef[factor_keep] = beta[n_fixed:]
    for k, j in enumerate(factor_keep):
        se[j] = jackknife_se(loo[:, k])
    return {'coef': coef, 'se': se, 'n_models': len(models), 'kept': factor_keep}

def _pairs_unit(cfg: Dict, refs: Dict, finding: str, models: Dict[str, Dict], ai: Dict[str, Dict], root: str, panel: str):
    dataset = refs['dataset']
    out = os.path.join(root, dataset, f'{finding}.npz')
    params = {'stage': 'controlled_reads', 'analysis': 'E4', 'version': VERSION, 'dataset': dataset, 'finding': finding, 'design': refs['design'], 'references': refs['identity'], 'min_positive_cases': int(cfg['dependence']['min_positive_cases']), 'rule': cfg['dependence']['rule'], 'points': {rid: d['signature'] for rid, d in sorted(ai.items())}}

    def build():
        per = refs['per'][finding]
        rows = []
        for a, b in combinations(sorted(ai), 2):
            ja, jb = (ai[a]['findings'].index(finding), ai[b]['findings'].index(finding))
            c = aa_cells(per['H'], ai[a]['calls'][:, ja], ai[b]['calls'][:, jb], refs['design'], per['label'])
            cells, n_pos = (c.sum(axis=0), int((c[:, :4].sum(axis=1) > 0).sum()))
            lor, corrected = log_odds_ratio(*cells[:4])
            rows.append((a, b, float(lor), bool(corrected), n_pos, pair_factors(models[a], models[b])))
        entered = np.array([r[4] >= int(cfg['dependence']['min_positive_cases']) for r in rows], dtype=bool)
        write_npz_atomic(out, first=np.array([r[0] for r in rows], dtype=object), second=np.array([r[1] for r in rows], dtype=object), log_or=np.array([r[2] for r in rows]), haldane=np.array([r[3] for r in rows], dtype=bool), n_pos=np.array([r[4] for r in rows]), entered=entered, factors=np.stack([r[5] for r in rows]) if rows else np.zeros((0, len(FACTORS))), factor_names=np.array(FACTORS, dtype=object))
        append_status(status_path(cfg, 'controlled_reads'), f'E4 {dataset} {finding}: {len(rows)} pairs, {int(entered.sum())} entered')

    def valid():
        return os.path.exists(out)
    tag = f'controlled_reads_E4{panel}_{dataset}__{finding}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def _regression_unit(cfg: Dict, dataset: str, findings: List[str], root: str, panel: str):
    d = os.path.join(root, dataset)
    out_pairs, out_coef = (os.path.join(d, 'pairs.csv'), os.path.join(d, 'coefficients.csv'))
    params = {'stage': 'controlled_reads', 'analysis': 'E4', 'version': VERSION, 'dataset': dataset, 'findings': {f: file_signature(os.path.join(d, f'{f}.npz')) for f in findings}}

    def build():
        blocks, rows = ([], [])
        for f in findings:
            with np.load(os.path.join(d, f'{f}.npz'), allow_pickle=True) as z:
                keep = z['entered']
                if not keep.any():
                    continue
                blocks.append((f, z['log_or'][keep], z['factors'][keep], list(zip(z['first'][keep].astype(str), z['second'][keep].astype(str)))))
                rows.append(pd.DataFrame({'experiment': 'E4', 'dataset': dataset, 'finding': f, 'first': z['first'][keep].astype(str), 'second': z['second'][keep].astype(str), 'log_odds_ratio_miss': z['log_or'][keep], 'haldane': z['haldane'][keep], 'n_ref_positive_cases': z['n_pos'][keep], **{name: z['factors'][keep][:, j] for j, name in enumerate(FACTORS)}}))
        coef_rows = []
        for f, y, F, members in blocks:
            coef_rows += _rows(dataset, f, fit(y, F, np.ones((len(y), 1)), members), len(y))
        if blocks:
            y = np.concatenate([b[1] for b in blocks])
            F = np.vstack([b[2] for b in blocks])
            fixed = np.zeros((len(y), len(blocks)))
            start = 0
            for k, b in enumerate(blocks):
                fixed[start:start + len(b[1]), k] = 1.0
                start += len(b[1])
            coef_rows += _rows(dataset, 'pooled', fit(y, F, fixed, [m for b in blocks for m in b[3]]), len(y))
        write_csv_atomic(pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(), out_pairs)
        write_csv_atomic(pd.DataFrame(coef_rows), out_coef)
        append_status(status_path(cfg, 'controlled_reads'), f'E4 {dataset}: {sum((len(b[1]) for b in blocks))} pair rows over {len(blocks)} findings')

    def valid():
        return os.path.exists(out_pairs) and os.path.exists(out_coef)
    tag = f'controlled_reads_E4{panel}_{dataset}__regression'
    return (tag, lambda wait: run_build_unit(cfg, tag, out_coef, params, valid, build, wait=wait))

def _rows(dataset: str, finding: str, res: Dict, n_pairs: int) -> List[Dict]:
    out = []
    df = res['n_models'] - 1
    for j, name in enumerate(FACTORS):
        dropped = j not in res['kept']
        p = t_test_p(res['coef'][j], res['se'][j], df) if not dropped else float('nan')
        out.append({'experiment': 'E4', 'dataset': dataset, 'finding': finding, 'factor': name, 'measure': 'ols_coefficient', 'dropped': dropped, 'jackknife_se': float(res['se'][j]), 'df': int(df), 'n_models': int(res['n_models']), **stat_row(res['coef'][j], p, n_pairs)})
    return out

def main_cause(cfg_path: str, panel: str='') -> None:
    from readers_cxr.controlled import controlled_models
    if panel not in PANELS:
        raise ValueError(f'[E4] panel {panel!r} is not one of {PANELS}')
    cfg = read_config(cfg_path)[PROJECT]
    ccfg = cfg['cause']
    root = os.path.join(ccfg['dir'], panel) if panel else ccfg['dir']
    models = controlled_models
    skipped, done = ([], [])
    for dataset in ccfg['datasets']:
        try:
            refs = dataset_references(cfg, dataset)
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        registry = {m['id']: m for m in models(cfg)}
        ai, missing = ai_calls(cfg, dataset, list(registry.values()), cfg['dependence']['rule'])
        if missing:
            skipped.append(f'{dataset}: no operating points of {len(missing)} controlled model(s), the first {missing[0]}')
        if len(ai) < 3:
            continue
        for rid, d in ai.items():
            if not np.array_equal(d['case_ids'], refs['case_ids']) or d['findings'] != refs['findings']:
                raise ValueError(f'[E4] the operating points of {rid} on {dataset} are not on the references cases and findings; compute its operating points again')
        run_build_units([_pairs_unit(cfg, refs, f, registry, ai, root, panel) for f in refs['findings']], f'[E4 {panel} {dataset}]')
        run_build_units([_regression_unit(cfg, dataset, refs['findings'], root, panel)], f'[E4 {panel} {dataset} regression]')
        done.append(dataset)
    names = ('pairs', 'coefficients')
    tables = {}
    for name in names:
        parts = []
        for ds in done:
            path = os.path.join(root, ds, f'{name}.csv')
            if os.path.exists(path) and os.path.getsize(path) > 1:
                parts.append(pd.read_csv(path, float_precision='round_trip', low_memory=False))
        tables[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(tables['coefficients']):
        coef = tables['coefficients']
        tested = coef['p_raw'].notna()
        tables['coefficients'] = pd.concat([add_fdr(coef[tested], ['experiment', 'factor']), coef[~tested]], ignore_index=True)
    os.makedirs(ccfg['dir'], exist_ok=True)
    for name, t in tables.items():
        write_csv_if_changed(t, os.path.join(ccfg['dir'], f"{name}{('_' + panel if panel else '')}.csv"))
    if skipped:
        raise MissingInput(f'[E4 {panel}] {len(skipped)} input(s) missing: ' + '; '.join(skipped))
