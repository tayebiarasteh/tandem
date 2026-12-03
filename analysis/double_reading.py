"""
analysis/double_reading.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import warnings
from typing import Callable, Dict, List, Optional
import numpy as np
import pandas as pd
from analysis.operating_points import dataset_references
from analysis.pairs import HUMANS, SUBSETS, check_rule, finding_path, load_finding, primary_rule, table_suffix, unit_dir, variant_key, without
from readers.panel import overlaps
from config.serde import read_config
from data_loader.build_utils import file_signature
from Inference.report_utils import add_fdr, metric_from_replicates
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic, write_csv_if_changed
from Inference.stats_utils import shift_reflect_p
PROJECT = 'Tandem'
VERSION = 3
COMPARED = ('pair_sensitivity_or', 'pair_fpr_or')
MACRO = ('pair_sensitivity_or', 'pair_fpr_or', 'sensitivity_gain')
HH = f'{HUMANS}|{HUMANS}'
ORDERS = (('radiologist_after_radiologist', 'HH', 'catch_pooled'), ('ai_after_radiologist', 'HA', 'catch_by_first'), ('radiologist_after_ai', 'HA', 'catch_by_second'), ('ai_other_developer_after_ai', 'AA-cross', 'catch_pooled'), ('ai_same_developer_after_ai', 'AA-same', 'catch_pooled'))
CATCH_CONTRASTS = (('radiologist_after_ai', 'ai_other_developer_after_ai'), ('ai_after_radiologist', 'radiologist_after_radiologist'))

def contrast_name(first: str, second: str) -> str:
    return f'catch_rate_{first}_minus_{second}'

def _cases(z: Dict, i: int, metric: str) -> int:
    return int(z['n_neg'][i] if 'fpr' in metric else z['n_pos'][i])

def _index(z: Dict, pair: str) -> Optional[int]:
    hit = np.flatnonzero(z['pair'].astype(str) == pair)
    return int(hit[0]) if hit.size else None

def difference_rows(base: Dict, units: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for f, z in units.items():
        h = _index(z, HH)
        if h is None or not z['entered'][h]:
            continue
        for i, pair in enumerate(z['pair'].astype(str)):
            if i == h or not z['entered'][i] or str(z['type'][i]) == 'HH-named':
                continue
            for k in COMPARED:
                point = float(z[f'{k}_point'][i] - z[f'{k}_point'][h])
                boot = z[f'{k}_boot'][i].astype(np.float64) - z[f'{k}_boot'][h].astype(np.float64)
                rows.append({**base, 'finding': f, 'pair': pair, 'pair_type': str(z['type'][i]), 'radiologist_level': bool(z['level'][i]), 'subset': '', 'metric': f'{k}_minus_radiologists', **metric_from_replicates(boot, _cases(z, i, k), 'difference', f'{pair} {f} {k} difference'), 'p_raw': shift_reflect_p(boot, point)})
    return rows

def macro_rows(base: Dict, units: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for pair in sorted({str(p) for z in units.values() for p in z['pair']}):
        for subset in SUBSETS:
            sel = []
            for f, z in units.items():
                i = _index(z, pair)
                if i is not None and z['entered'][i] and (subset == 'all' or z['level'][i]):
                    sel.append((f, i))
            if not sel:
                continue
            kind = str(units[sel[0][0]]['type'][sel[0][1]])
            common = {**base, 'finding': 'mean_over_findings', 'pair': pair, 'pair_type': kind, 'radiologist_level': None, 'subset': subset, 'n_findings': len(sel)}
            for k in MACRO:
                boot = np.mean(np.stack([units[f][f'{k}_boot'][i].astype(np.float64) for f, i in sel]), axis=0)
                unit = 'difference' if k == 'sensitivity_gain' else 'proportion'
                rows.append({**common, 'metric': f'mean_{k}', **metric_from_replicates(boot, len(sel), unit, f'{pair} mean {k}')})
            both = [(f, i, _index(units[f], HH)) for f, i in sel]
            both = [(f, i, h) for f, i, h in both if h is not None and h != i and units[f]['entered'][h]]
            if kind in ('HH', 'HH-named') or not both:
                continue
            for k in COMPARED:
                point = float(np.mean([units[f][f'{k}_point'][i] - units[f][f'{k}_point'][h] for f, i, h in both]))
                boot = np.mean(np.stack([units[f][f'{k}_boot'][i].astype(np.float64) - units[f][f'{k}_boot'][h].astype(np.float64) for f, i, h in both]), axis=0)
                rows.append({**common, 'n_findings': len(both), 'metric': f'mean_{k}_minus_radiologists', **metric_from_replicates(boot, len(both), 'difference', f'{pair} mean {k} difference'), 'p_raw': shift_reflect_p(boot, point)})
    return rows

def _order_values(z: Dict, pair_type: str, metric: str, subset: str):
    idx = [i for i in range(len(z['pair'])) if str(z['type'][i]) == pair_type and z['entered'][i] and (subset == 'all' or z['level'][i]) and np.isfinite(z[f'{metric}_point'][i])]
    return (z[f'{metric}_point'][idx].astype(np.float64), z[f'{metric}_boot'][idx].astype(np.float64), int(np.max(z['n_pos'][idx])) if idx else 0)

def median_over_pairs(boot: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(boot, axis=0)

def catch_rows(base: Dict, units: Dict[str, Dict]) -> List[Dict]:
    rows, medians = ([], {})
    for name, pair_type, metric in ORDERS:
        for subset in SUBSETS:
            per = {}
            for f, z in units.items():
                point, boot, n_pos = _order_values(z, pair_type, metric, subset)
                if not point.size:
                    continue
                per[f] = (float(np.median(point)), median_over_pairs(boot), n_pos)
                rows.append({**base, 'finding': f, 'order': name, 'pair_type': pair_type, 'subset': subset, 'n_pairs': int(point.size), 'metric': 'median_catch_rate', **metric_from_replicates(per[f][1], n_pos, 'proportion', f'{dataset_of(base)} {f} {name} {subset}')})
            if per:
                reps = np.median(np.stack([v[1] for v in per.values()]), axis=0)
                rows.append({**base, 'finding': 'median_over_findings', 'order': name, 'pair_type': pair_type, 'subset': subset, 'n_findings': len(per), 'metric': 'median_catch_rate', **metric_from_replicates(reps, len(per), 'proportion', f'{dataset_of(base)} {name} {subset} over findings')})
            medians[name, subset] = per
    for first, second in CATCH_CONTRASTS:
        name = contrast_name(first, second)
        for subset in SUBSETS:
            a, b = (medians.get((first, subset), {}), medians.get((second, subset), {}))
            diffs = {f: (a[f][0] - b[f][0], a[f][1] - b[f][1], min(a[f][2], b[f][2])) for f in a if f in b}
            for f, (point, reps, n_pos) in diffs.items():
                rows.append({**base, 'finding': f, 'contrast': name, 'subset': subset, 'metric': name, **metric_from_replicates(reps, n_pos, 'difference', f'{dataset_of(base)} {f} {name} {subset}'), 'p_raw': shift_reflect_p(reps, point)})
            if diffs:
                point = float(np.median([d[0] for d in diffs.values()]))
                reps = np.median(np.stack([d[1] for d in diffs.values()]), axis=0)
                rows.append({**base, 'finding': 'summary', 'contrast': name, 'subset': subset, 'n_findings': len(diffs), 'metric': name, **metric_from_replicates(reps, len(diffs), 'difference', f'{dataset_of(base)} {name} {subset} summary'), 'p_raw': shift_reflect_p(reps, point)})
    return rows

def dataset_of(base: Dict) -> str:
    return str(base.get('dataset', ''))

def _summary_unit(cfg: Dict, dataset: str, rule: str, key: str, findings: List[str], exclude: List[str], no_overlap: bool=False):
    tail = '_no_overlap' if no_overlap else ''
    out = os.path.join(unit_dir(cfg, dataset, key), f'summary_double_reading{tail}.csv')
    params = {'stage': 'reader_scores', 'analysis': 'E5', 'version': VERSION, 'dataset': dataset, 'rule': rule, 'variant': key, 'exclude': sorted(exclude), 'findings': {f: file_signature(finding_path(cfg, dataset, key, f)) for f in findings}}

    def build():
        units = {f: without(load_finding(cfg, dataset, key, f), exclude) for f in findings}
        base = {'experiment': 'E5', 'dataset': dataset, 'rule': rule, 'variant': key + tail}
        per_pair = []
        for f in findings:
            path = finding_path(cfg, dataset, key, f)[:-len('.npz')] + '_metrics.csv'
            t = pd.read_csv(path, float_precision='round_trip', low_memory=False) if os.path.getsize(path) > 1 else pd.DataFrame()
            if len(t):
                t = t[(t['analysis'] == 'double_reading') & ~(t['first'].isin(exclude) | t['second'].isin(exclude))]
                per_pair.append(t.assign(experiment='E5', variant=key + tail))
        compared = pd.DataFrame(difference_rows(base, units) + macro_rows(base, units) + catch_rows(base, units))
        if len(compared) and 'p_raw' in compared:
            has_p = compared['p_raw'].notna()
            compared = pd.concat([add_fdr(compared[has_p], ['experiment', 'dataset', 'rule', 'metric', 'subset']), compared[~has_p]], ignore_index=True)
        table = pd.concat(per_pair + [compared], ignore_index=True)
        write_csv_atomic(table, out)
        append_status(status_path(cfg, 'reader_scores'), f'{dataset} {rule}: {len(table)} double-reading rows')

    def valid():
        return os.path.exists(out)
    tag = f'reader_scores_{dataset}__{key}__double_reading{tail}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def main_double_reading(cfg_path: str, modality: str, rule: Optional[str]=None, case_set: str='full', design: Optional[str]=None, reads_variant: Optional[str]=None, datasets: Optional[List[str]]=None, exclude_overlap: bool=False, readers: Optional[Callable[[Dict], List[Dict]]]=None, panel: Optional[str]=None, floor: bool=True, ai_only: bool=False) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    dcfg = cfg['dependence']
    rule = rule or primary_rule(cfg, modality)
    check_rule(rule, 'E5')
    if exclude_overlap and readers is None:
        raise ValueError('[E5] leaving out the overlapping readers needs the reader panel')
    key = variant_key(rule, case_set, design, reads_variant, panel, floor, ai_only)
    skipped, done = ([], [])
    sets = datasets or (dcfg['datasets'][modality] if case_set == 'full' or '=' in case_set else [d for d in dcfg['datasets'][modality] if case_set in dcfg['case_sets'].get(d, [])])
    for dataset in sets:
        try:
            findings = dataset_references(cfg, dataset)['findings']
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        absent = [f for f in findings if not os.path.exists(finding_path(cfg, dataset, key, f))]
        if absent:
            skipped.append(f"{dataset}: no reader_scores unit for {', '.join(absent)}; run main_dependence(cfg, {modality!r}) first")
            continue
        exclude = sorted((r['id'] for r in readers(cfg) if overlaps(r, dataset))) if exclude_overlap else []
        run_build_units([_summary_unit(cfg, dataset, rule, key, findings, exclude, exclude_overlap)], f'[E5 {dataset} {key}]')
        done.append(dataset)
    tail = '_no_overlap' if exclude_overlap else ''
    parts = []
    for ds in done:
        path = os.path.join(unit_dir(cfg, ds, key), f'summary_double_reading{tail}.csv')
        if os.path.getsize(path) > 1:
            parts.append(pd.read_csv(path, float_precision='round_trip', low_memory=False))
    out = os.path.join(dcfg['dir'], f'{modality}_double_reading{table_suffix(cfg, key, exclude_overlap, modality)}.csv')
    os.makedirs(dcfg['dir'], exist_ok=True)
    write_csv_if_changed(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), out)
    if skipped:
        raise MissingInput(f'[E5 {modality}] {len(skipped)} input(s) missing: ' + '; '.join(skipped))
