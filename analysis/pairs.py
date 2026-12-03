"""
analysis/pairs.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from analysis.dependence import METRICS, contrast, enough_cases, jackknife_over_readers, pair_statistics, permutation_control
from analysis.operating_points import FIXED_RULES, RULES, dataset_references, point_path
from analysis.pair_cells import aa_cells, ha_cells, hh_cells, named_pair_cells, symmetric_cells
from config.serde import read_config
from data_loader.build_utils import file_signature
from Inference.report_utils import add_fdr, metric_from_replicates, stat_row
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic, write_csv_if_changed, write_npz_atomic
from Inference.stats_utils import cluster_weights, positive_bootstrap_p, shift_reflect_p
from readers.panel import ai_pair_type, lineage_digest, overlaps, reads_dataset
PROJECT = 'Tandem'
VERSION = 5
EXPERIMENT = {'cxr': 'E1', 'ct': 'E2', 'path': 'E2', 'vlm38': 'E6'}
CONTRASTS = (('HH', 'HA'), ('HA', 'AA-cross'), ('AA-same', 'AA-cross'))
SUBSETS = ('all', 'radiologist_level')
HUMANS = 'radiologists'
KEPT = ('pair_sensitivity_or', 'pair_fpr_or', 'pair_sensitivity_and', 'pair_fpr_and', 'sensitivity_gain', 'catch_by_first', 'catch_by_second', 'catch_pooled')
DEPENDENCE_METRICS = ('excess_shared_miss', 'miss_rate_first', 'miss_rate_second', 'false_call_rate_first', 'false_call_rate_second', 'agreement')

def variant_key(rule: str, case_set: str='full', design: Optional[str]=None, reads_variant: Optional[str]=None, panel: Optional[str]=None, floor: bool=True, ai_only: bool=False) -> str:
    parts = [rule] + ([case_set.replace('=', '_')] if case_set != 'full' else []) + ([f'design_{design}'] if design else []) + ([reads_variant] if reads_variant else [])
    return '__'.join(parts + ([f'panel_{panel}'] if panel else []) + ([] if floor else ['no_floor']) + (['ai_only'] if ai_only else []))

def unit_dir(cfg: Dict, dataset: str, key: str) -> str:
    return os.path.join(cfg['dependence']['dir'], dataset, key)

def finding_path(cfg: Dict, dataset: str, key: str, finding: str) -> str:
    return os.path.join(unit_dir(cfg, dataset, key), f'{finding}.npz')

def primary_rule(cfg: Dict, modality: str) -> str:
    return cfg['dependence'].get('modality_rule', {}).get(modality, cfg['dependence']['rule'])

def check_rule(rule: str, owner: str) -> None:
    known = tuple(dict.fromkeys(RULES + FIXED_RULES))
    if rule not in known:
        raise ValueError(f'[{owner}] rule {rule!r} is not one of {known}')

def table_suffix(cfg: Dict, key: str, no_overlap: bool=False, modality: str='') -> str:
    parts = key.split('__')
    if parts[0] == primary_rule(cfg, modality):
        parts = parts[1:]
    return ('_' + '__'.join(parts) if parts else '') + ('_no_overlap' if no_overlap else '')

def restrict(refs: Dict, ai: Dict[str, Dict], case_set: str) -> Tuple[Dict, Dict[str, Dict]]:
    if case_set == 'full':
        return (refs, ai)
    if '=' in case_set:
        col, val = case_set.split('=', 1)
        mask = refs['cases'][col].astype(str).to_numpy() == val
    else:
        mask = refs['cases'][case_set].to_numpy() == 1
    if not mask.any():
        raise MissingInput(f"[reader_scores] {refs['dataset']} has no case in the case set {case_set}")
    per = {f: {k: v[mask] if isinstance(v, np.ndarray) else v for k, v in d.items()} for f, d in refs['per'].items()}
    sub = {**refs, 'cases': refs['cases'][mask].reset_index(drop=True), 'case_ids': refs['case_ids'][mask], 'fold': refs['fold'][mask], 'groups': [g for g, m in zip(refs['groups'], mask) if m], 'per': per, 'case_set': case_set}
    return (sub, {rid: {**d, 'calls': d['calls'][mask], 'case_ids': d['case_ids'][mask]} for rid, d in ai.items()})

def ai_calls(cfg: Dict, dataset: str, readers: List[Dict], rule: str) -> Tuple[Dict[str, Dict], List[str]]:
    out, missing = ({}, [])
    for r in readers:
        if not reads_dataset(r, dataset):
            continue
        path = point_path(cfg, dataset, r['id'])
        if not os.path.exists(path):
            missing.append(r['id'])
            continue
        with np.load(path, allow_pickle=True) as z:
            k = list(z['rules'].astype(str)).index(rule)
            if 'credible' not in z.files:
                raise ValueError(f"[reader_scores] the operating points of {r['id']} on {dataset} predate the credible floor; compute its operating points again")
            out[r['id']] = {'reader': r, 'calls': z['calls'][k].astype(np.float64), 'level': z['radiologist_level'], 'findings': list(z['findings'].astype(str)), 'case_ids': z['case_ids'].astype(str), 'signature': file_signature(path), 'credible': z['credible'], 'auroc': column_means(z['auroc_calibration']) if 'auroc_calibration' in z.files else z['calibration_sensitivity_fp1'] if 'calibration_sensitivity_fp1' in z.files else np.full(len(z['findings']), np.nan)}
    return (out, missing)

def column_means(x: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    return np.where(finite.any(axis=0), np.where(finite, x, 0.0).sum(axis=0) / np.maximum(finite.sum(axis=0), 1), np.nan)

def credible_readers(ai: Dict[str, Dict], finding: str, floor: bool=True) -> Dict[str, Tuple[np.ndarray, bool]]:
    out = {}
    for rid, d in ai.items():
        j = d['findings'].index(finding)
        c = d['calls'][:, j]
        if np.isfinite(c).any() and (not floor or bool(d['credible'][j] == 1)):
            out[rid] = (c, bool(d['level'][j] == 1))
    return out

def finding_pairs(refs: Dict, finding: str, ai: Dict[str, Dict], named: bool, floor: bool=True, ai_only: bool=False) -> List[Dict]:
    per = refs['per'][finding]
    H, label, design = (per['H'], per['label'], refs['design'])
    rows = per['pos'] + per['neg'] > 0
    pairs = []
    if H.shape[1] >= 2 and (not ai_only):
        slots = hh_cells(H, design, label)
        pairs.append({'pair': f'{HUMANS}|{HUMANS}', 'type': 'HH', 'first': HUMANS, 'second': HUMANS, 'cells': symmetric_cells(sum(slots.values())), 'level': True, 'excluded': 0})
        if named:
            for (a, b), cells in named_pair_cells(slots, per['names']).items():
                pairs.append({'pair': f'{a}|{b}', 'type': 'HH-named', 'first': a, 'second': b, 'cells': cells, 'level': True, 'excluded': 0})
    usable = {rid: (c, lvl, int((rows & ~np.isfinite(c)).sum())) for rid, (c, lvl) in credible_readers(ai, finding, floor).items()}
    if H.shape[1] >= 1 and (not ai_only):
        for rid, (c, lvl, ex) in usable.items():
            pairs.append({'pair': f'{rid}|{HUMANS}', 'type': 'HA', 'first': rid, 'second': HUMANS, 'cells': ha_cells(H, c, design, label), 'level': lvl, 'excluded': ex})
    ids = list(usable)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            kind = ai_pair_type(ai[a]['reader'], ai[b]['reader'])
            if kind is None:
                continue
            (ca, la, _), (cb, lb, _) = (usable[a], usable[b])
            ex = int((rows & ~(np.isfinite(ca) & np.isfinite(cb))).sum())
            pairs.append({'pair': f'{a}|{b}', 'type': kind, 'first': a, 'second': b, 'cells': aa_cells(H, ca, cb, design, label), 'level': la and lb, 'excluded': ex})
    return pairs

def expected_min(cells: np.ndarray) -> float:
    n11, n10, n01, n00 = (float(x) for x in cells)
    n = n11 + n10 + n01 + n00
    if n == 0:
        return 0.0
    a, b = (n11 + n10, n11 + n01)
    return min(a * b, a * (n - b), (n - a) * b, (n - a) * (n - b)) / n

def _lineage(ai: Dict[str, Dict], rid: str) -> str:
    return ai[rid]['reader']['lineage'] if rid in ai else 'human'

def pair_rows(base: Dict, p: Dict, st: Dict, ai: Dict[str, Dict]) -> Tuple[List[Dict], List[Dict]]:
    ident = {**base, 'pair': p['pair'], 'pair_type': p['type'], 'first': p['first'], 'second': p['second'], 'first_lineage': _lineage(ai, p['first']), 'second_lineage': _lineage(ai, p['second']), 'radiologist_level': bool(p['level']), 'excluded_cases': int(p['excluded']), 'n_ref_positive_cases': st['n_ref_positive_cases'], 'n_ref_negative_cases': st['n_ref_negative_cases']}
    c = st['point_cells']
    stats = []
    for name, sl, n in (('miss', slice(0, 4), st['n_ref_positive_cases']), ('false_call', slice(4, 8), st['n_ref_negative_cases'])):
        t = {'n11': float(c[sl][0]), 'n10': float(c[sl][1]), 'n01': float(c[sl][2]), 'n00': float(c[sl][3]), 'haldane': st[f'haldane_{name}']}
        lor, p_value = (st[f'log_or_{name}'], st[f'p_{name}'])
        stats.append({**ident, **t, 'measure': f'log_odds_ratio_{name}', **stat_row(lor, p_value, n)})
        stats.append({**ident, **t, 'measure': f'odds_ratio_{name}', **stat_row(np.exp(lor), p_value, n)})
    stats.append({**ident, 'measure': 'kappa', **stat_row(st['kappa'], st['p_kappa'], st['n_cases'])})
    metrics = []
    catch_n = {'catch_by_first': st['n_miss_second_cases'], 'catch_by_second': st['n_miss_first_cases'], 'catch_pooled': st['n_miss_any_cases']}
    for name, unit in METRICS.items():
        n = catch_n[name] if name in catch_n else st['n_cases'] if name == 'agreement' else st['n_ref_positive_cases'] if 'miss' in name or 'sensitivity' in name else st['n_ref_negative_cases']
        metrics.append({**ident, 'analysis': 'dependence' if name in DEPENDENCE_METRICS else 'double_reading', 'metric': name, **metric_from_replicates(st['boot_metrics'][name], n, unit, f"{p['pair']} {base['finding']} {name}")})
    return (stats, metrics)

def _finding_unit(cfg: Dict, modality: str, refs: Dict, finding: str, rule: str, key: str, ai: Dict[str, Dict], weights: Callable[[], np.ndarray], floor: bool=True, ai_only: bool=False):
    dcfg, scfg = (cfg['dependence'], cfg['stats'])
    dataset, case_set = (refs['dataset'], refs.get('case_set', 'full'))
    out = finding_path(cfg, dataset, key, finding)
    stats_csv, metrics_csv = (out[:-len('.npz')] + '_statistics.csv', out[:-len('.npz')] + '_metrics.csv')
    params = {'stage': 'reader_scores', 'version': VERSION, 'dataset': dataset, 'rule': rule, 'finding': finding, 'design': refs['design'], 'references': refs['identity'], 'min_positive_cases': int(dcfg['min_positive_cases']), 'named': dataset in dcfg['named_readers'], 'n_boot': int(scfg['n_boot']), 'n_perm': int(scfg['n_perm']), 'boot_seed': int(scfg['boot_seed']), 'points': {rid: d['signature'] for rid, d in sorted(ai.items())}}
    params.update(variant=key, lineages=lineage_digest([d['reader'] for d in ai.values()]), floor=bool(floor), ai_only=bool(ai_only), credible={rid: np.asarray(d['credible'], dtype=float).tolist() for rid, d in sorted(ai.items())})

    def build():
        from tqdm import tqdm
        pairs = finding_pairs(refs, finding, ai, dataset in dcfg['named_readers'], floor, ai_only)
        W = weights()
        base = {'experiment': EXPERIMENT[modality], 'dataset': dataset, 'rule': rule, 'variant': key, 'case_set': case_set, 'design': refs['design'], 'finding': finding}
        keep = {k: [] for k in ('pair', 'type', 'first', 'second', 'level', 'entered', 'excluded', 'n_pos', 'n_neg', 'log_or_miss', 'log_or_fc', 'table_miss', 'perm_median', 'perm_sd', 'expected_min', 'boot_miss', 'boot_fc')}
        kept = {k: ([], []) for k in KEPT}
        stats, metrics = ([], [])
        for p in tqdm(pairs, desc=f'{dataset}|{rule}|{finding}', unit='pair', leave=False):
            st = pair_statistics(p['cells'], W, int(scfg['n_perm']), int(scfg['boot_seed']), symmetric_pool=p['type'] == 'HH')
            entered = enough_cases(st, int(dcfg['min_positive_cases']))
            for k, v in (('pair', p['pair']), ('type', p['type']), ('first', p['first']), ('second', p['second']), ('level', p['level']), ('entered', entered), ('excluded', p['excluded']), ('n_pos', st['n_ref_positive_cases']), ('n_neg', st['n_ref_negative_cases']), ('log_or_miss', st['log_or_miss']), ('log_or_fc', st['log_or_false_call']), ('table_miss', st['point_cells'][:4]), ('perm_median', (st['perm_median_miss'], st['perm_median_false_call'])), ('perm_sd', (st['perm_sd_miss'], st['perm_sd_false_call'])), ('expected_min', (expected_min(st['point_cells'][:4]), expected_min(st['point_cells'][4:]))), ('boot_miss', st['boot_log_or_miss']), ('boot_fc', st['boot_log_or_false_call'])):
                keep[k].append(v)
            for k in KEPT:
                kept[k][0].append(st['point_metrics'][k])
                kept[k][1].append(st['boot_metrics'][k])
            if entered:
                s, m = pair_rows(base, p, st, ai)
                stats += s
                metrics += m
        write_csv_atomic(pd.DataFrame(stats), stats_csv)
        write_csv_atomic(pd.DataFrame(metrics), metrics_csv)
        arrays = {'pair': np.array(keep['pair'], dtype=object), 'type': np.array(keep['type'], dtype=object), 'first': np.array(keep['first'], dtype=object), 'second': np.array(keep['second'], dtype=object), 'level': np.array(keep['level'], dtype=bool), 'entered': np.array(keep['entered'], dtype=bool), 'excluded': np.array(keep['excluded'], dtype=np.int64), 'n_pos': np.array(keep['n_pos'], dtype=np.int64), 'n_neg': np.array(keep['n_neg'], dtype=np.int64), 'log_or_miss': np.array(keep['log_or_miss'], dtype=np.float64), 'log_or_fc': np.array(keep['log_or_fc'], dtype=np.float64), 'table_miss': np.array(keep['table_miss'], dtype=np.float64).reshape(-1, 4), 'perm_median': np.array(keep['perm_median'], dtype=np.float64).reshape(-1, 2), 'perm_sd': np.array(keep['perm_sd'], dtype=np.float64).reshape(-1, 2), 'expected_min': np.array(keep['expected_min'], dtype=np.float64).reshape(-1, 2), 'boot_miss': np.array(keep['boot_miss'], dtype=np.float32).reshape(len(pairs), W.shape[0]), 'boot_fc': np.array(keep['boot_fc'], dtype=np.float32).reshape(len(pairs), W.shape[0])}
        for k in KEPT:
            arrays[f'{k}_point'] = np.array(kept[k][0], dtype=np.float64)
            arrays[f'{k}_boot'] = np.array(kept[k][1], dtype=np.float32).reshape(len(pairs), W.shape[0])
        write_npz_atomic(out, **arrays)
        n_in = int(np.sum(keep['entered']))
        append_status(status_path(cfg, 'reader_scores'), f"{dataset} {rule} {finding}: {len(pairs)} pairs, {n_in} with at least {dcfg['min_positive_cases']} reference positives")

    def valid():
        return os.path.exists(stats_csv) and os.path.exists(metrics_csv) and os.path.exists(out)
    tag = f'reader_scores_{dataset}__{key}__{finding}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def load_finding(cfg: Dict, dataset: str, key: str, finding: str) -> Dict[str, np.ndarray]:
    with np.load(finding_path(cfg, dataset, key, finding), allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

def _in_subset(z: Dict, i: int, subset: str) -> bool:
    return bool(z['entered'][i]) and (subset == 'all' or bool(z['level'][i]))

def contrast_rows(base: Dict, units: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for first, second in CONTRASTS:
        for subset in SUBSETS:
            pf, ps, bf, bs, n1, n2 = ({}, {}, {}, {}, {}, {})
            for f, z in units.items():
                i1 = [i for i in range(len(z['pair'])) if z['type'][i] == first and _in_subset(z, i, subset)]
                i2 = [i for i in range(len(z['pair'])) if z['type'][i] == second and _in_subset(z, i, subset)]
                if not i1 or not i2:
                    continue
                pf[f], ps[f] = (z['log_or_miss'][i1], z['log_or_miss'][i2])
                bf[f], bs[f] = (z['boot_miss'][i1].T.astype(np.float64), z['boot_miss'][i2].T.astype(np.float64))
                n1[f], n2[f] = (len(i1), len(i2))
            out = contrast(pf, ps, bf, bs)
            name = f'{first}_minus_{second}'
            for f, (point, reps) in out['per_finding'].items():
                rows.append({**base, 'contrast': name, 'subset': subset, 'finding': f, 'n_first': n1[f], 'n_second': n2[f], 'measure': 'median_log_or_difference', **stat_row(point, shift_reflect_p(reps, point), n1[f] + n2[f])})
            if out['per_finding']:
                point, reps = out['summary']
                rows.append({**base, 'contrast': name, 'subset': subset, 'finding': 'summary', 'n_first': len(out['per_finding']), 'n_second': len(out['per_finding']), 'measure': 'median_log_or_difference', **stat_row(point, shift_reflect_p(reps, point), len(out['per_finding']))})
    return rows

def summaries_over_sets(table: pd.DataFrame) -> pd.DataFrame:
    if not len(table) or 'p_raw' not in table.columns:
        return table
    keys = [c for c in ('experiment', 'rule', 'panel', 'contrast', 'subset') if c in table.columns]
    summary = (table['finding'] == 'summary').to_numpy()
    return pd.concat([add_fdr(table[summary], keys), add_fdr(table[~summary], ['dataset'] + keys)]).sort_index()

def median_rows(base: Dict, units: Dict[str, Dict], n_perm: int, seed: int) -> List[Dict]:
    rows = []
    pairs = sorted({str(p) for z in units.values() for p in z['pair']})
    for pair in pairs:
        for subset in SUBSETS:
            tabs, lors, boots, kind = ([], [], [], '')
            for z in units.values():
                hit = [i for i in range(len(z['pair'])) if z['pair'][i] == pair and _in_subset(z, i, subset)]
                if hit:
                    tabs.append(z['table_miss'][hit[0]])
                    lors.append(z['log_or_miss'][hit[0]])
                    boots.append(z['boot_miss'][hit[0]].astype(np.float64))
                    kind = str(z['type'][hit[0]])
            if tabs:
                rows.append({**base, 'pair': pair, 'pair_type': kind, 'subset': subset, 'finding': 'median_over_findings', 'n_findings': len(tabs), 'measure': 'median_log_odds_ratio_miss', **stat_row(np.median(lors), positive_bootstrap_p(np.median(np.stack(boots), axis=0), np.median(lors)), len(tabs))})
    return rows

def over_pairs_rows(base: Dict, units: Dict[str, Dict], n_perm: int, seed: int) -> List[Dict]:
    rows = []
    for f, z in units.items():
        for kind in ('HA', 'AA-same', 'AA-cross'):
            for subset in SUBSETS:
                idx = [i for i in range(len(z['pair'])) if z['type'][i] == kind and _in_subset(z, i, subset)]
                if len(idx) < 2:
                    continue
                members = [(str(z['first'][i]),) if kind == 'HA' else (str(z['first'][i]), str(z['second'][i])) for i in idx]
                point, se = jackknife_over_readers(members, z['log_or_miss'][idx])
                sd = float(np.std(np.median(z['boot_miss'][idx].astype(np.float64), axis=0), ddof=1))
                common = {**base, 'pair_type': kind, 'subset': subset, 'finding': f, 'n_pairs': len(idx)}
                p_value = positive_bootstrap_p(np.median(z['boot_miss'][idx].astype(np.float64), axis=0), point)
                rows.append({**common, 'measure': 'median_log_odds_ratio_miss_over_pairs', **stat_row(point, p_value, len(idx))})
                rows.append({**common, 'measure': 'jackknife_se_over_readers', **stat_row(se, float('nan'), len(idx))})
                rows.append({**common, 'measure': 'bootstrap_sd_of_median', **stat_row(sd, float('nan'), len(idx))})
    return rows

def without(z: Dict[str, np.ndarray], exclude: Sequence[str]) -> Dict[str, np.ndarray]:
    keep = np.array([str(a) not in exclude and str(b) not in exclude for a, b in zip(z['first'], z['second'])], dtype=bool)
    n = len(keep)
    return {k: v[keep] if isinstance(v, np.ndarray) and v.ndim and (len(v) == n) else v for k, v in z.items()}

def _summary_unit(cfg: Dict, modality: str, dataset: str, rule: str, key: str, findings: List[str], design: str, exclude: Sequence[str]=(), no_overlap: bool=False, case_set: str='full'):
    scfg = cfg['stats']
    d = unit_dir(cfg, dataset, key)
    tail = '_no_overlap' if no_overlap else ''
    out_stats, out_metrics, out_contrasts = (os.path.join(d, f'summary_{k}{tail}.csv') for k in ('statistics', 'metrics', 'contrasts'))
    params = {'stage': 'reader_scores', 'version': VERSION, 'dataset': dataset, 'rule': rule, 'variant': key, 'n_perm': int(scfg['n_perm']), 'boot_seed': int(scfg['boot_seed']), 'control_min_expected': float(cfg['dependence']['control_min_expected']), 'exclude': sorted(exclude), 'findings': {f: file_signature(finding_path(cfg, dataset, key, f)) for f in findings}}

    def build():
        units = {f: without(load_finding(cfg, dataset, key, f), exclude) for f in findings}
        if not any((z['entered'].any() for z in units.values())):
            for path in (out_stats, out_metrics, out_contrasts):
                write_csv_atomic(pd.DataFrame(), path)
            append_status(status_path(cfg, 'reader_scores'), f"{dataset} {rule}: no pair has {cfg['dependence']['min_positive_cases']} reference positives in any finding")
            return
        ok = [z['entered'][:, None] & (z['expected_min'] >= float(cfg['dependence']['control_min_expected'])) for z in units.values()]
        med = np.concatenate([z['perm_median'][m] for z, m in zip(units.values(), ok)])
        sds = np.concatenate([z['perm_sd'][m] for z, m in zip(units.values(), ok)])
        if np.isfinite(med).any():
            centre, spread = permutation_control(med, sds)
            control = f'permutation control {centre:.4f} within {spread:.4f} over {int(np.isfinite(med).sum())} tests'
        else:
            control = 'no test with large enough expected cells for the permutation control'
        base = {'experiment': EXPERIMENT[modality], 'dataset': dataset, 'rule': rule, 'variant': key + tail, 'case_set': case_set, 'design': design}
        per_pair = [_read(finding_path(cfg, dataset, key, f)[:-len('.npz')] + '_statistics.csv') for f in findings]
        per_pair = [t[~(t['first'].isin(exclude) | t['second'].isin(exclude))].assign(variant=key + tail) for t in per_pair if len(t)]
        stats = pd.concat(per_pair, ignore_index=True) if per_pair else pd.DataFrame()
        if len(stats):
            stats = add_fdr(stats, ['experiment', 'dataset', 'rule', 'pair_type', 'measure'])
        medians = pd.DataFrame(median_rows(base, units, int(scfg['n_perm']), int(scfg['boot_seed'])))
        if len(medians):
            medians = add_fdr(medians, ['experiment', 'dataset', 'rule', 'pair_type', 'subset', 'measure'])
        over_pairs = pd.DataFrame(over_pairs_rows(base, units, int(scfg['n_perm']), int(scfg['boot_seed'])))
        if len(over_pairs):
            over_pairs = add_fdr(over_pairs, ['experiment', 'dataset', 'rule', 'pair_type', 'subset', 'measure'])
        table = pd.concat([stats, medians, over_pairs], ignore_index=True)
        contrasts = pd.DataFrame(contrast_rows(base, units))
        if len(contrasts):
            contrasts = add_fdr(contrasts, ['experiment', 'dataset', 'rule', 'contrast', 'subset'])
        metric_tables = [_read(finding_path(cfg, dataset, key, f)[:-len('.npz')] + '_metrics.csv') for f in findings]
        metric_tables = [t[~(t['first'].isin(exclude) | t['second'].isin(exclude))].assign(variant=key + tail) for t in metric_tables if len(t)]
        metrics = pd.concat(metric_tables, ignore_index=True) if metric_tables else pd.DataFrame()
        write_csv_atomic(table, out_stats)
        write_csv_atomic(metrics, out_metrics)
        write_csv_atomic(contrasts, out_contrasts)
        append_status(status_path(cfg, 'reader_scores'), f'{dataset} {rule}: {control}; {len(stats)} pair rows, {len(contrasts)} contrast rows')

    def valid():
        return all((os.path.exists(p) for p in (out_stats, out_metrics, out_contrasts)))
    tag = f'reader_scores_{dataset}__{key}__summary{tail}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out_contrasts, params, valid, build, wait=wait))

def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, float_precision='round_trip', low_memory=False) if os.path.getsize(path) > 1 else pd.DataFrame()

def pair_design(cfg: Dict, dataset: str, design: Optional[str]=None) -> Optional[str]:
    return design or cfg['dependence'].get('pair_designs', {}).get(dataset)

def main_dependence(cfg_path: str, modality: str, readers: Callable[[Dict], List[Dict]], rule: Optional[str]=None, case_set: str='full', design: Optional[str]=None, reads_variant: Optional[str]=None, datasets: Optional[List[str]]=None, exclude_overlap: bool=False, panel: Optional[str]=None, floor: bool=True, ai_only: bool=False) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    dcfg = cfg['dependence']
    rule = rule or primary_rule(cfg, modality)
    check_rule(rule, 'reader_scores')
    key = variant_key(rule, case_set, design, reads_variant, panel, floor, ai_only)
    skipped, done = ([], [])
    sets = datasets or (dcfg['datasets'][modality] if case_set in ('full',) or '=' in case_set else [d for d in dcfg['datasets'][modality] if case_set in dcfg['case_sets'].get(d, [])])
    for dataset in sets:
        try:
            refs = dataset_references(cfg, dataset, design=pair_design(cfg, dataset, design), reads_variant=reads_variant)
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        ai, missing = ai_calls(cfg, dataset, readers(cfg), rule)
        if missing:
            skipped.append(f"{dataset}: no operating points of {', '.join(missing)}")
        if not ai:
            continue
        for rid, d in ai.items():
            if not np.array_equal(d['case_ids'], refs['case_ids']) or d['findings'] != refs['findings']:
                raise ValueError(f'[reader_scores] the operating points of {rid} on {dataset} are not on the references cases and findings; compute its operating points again')
        refs, ai = restrict(refs, ai, case_set)
        state: Dict = {}

        def weights(refs=refs, state=state):
            if 'W' not in state:
                state['W'] = cluster_weights(refs['groups'], int(cfg['stats']['n_boot']), int(cfg['stats']['boot_seed']), dtype=np.float64)
            return state['W']
        only = ai_only or dataset in dcfg.get('ai_only', [])
        run_build_units([_finding_unit(cfg, modality, refs, f, rule, key, ai, weights, floor, only) for f in refs['findings']], f'[reader_scores {dataset} {key}]')
        exclude = sorted((rid for rid, d in ai.items() if overlaps(d['reader'], dataset))) if exclude_overlap else []
        run_build_units([_summary_unit(cfg, modality, dataset, rule, key, refs['findings'], refs['design'], exclude, exclude_overlap, case_set)], f'[reader_scores {dataset} summary]')
        done.append(dataset)
    tail = '_no_overlap' if exclude_overlap else ''
    tables = {'dependence': f'summary_statistics{tail}.csv', 'dependence_metrics': f'summary_metrics{tail}.csv', 'contrasts': f'summary_contrasts{tail}.csv'}
    over_sets = modality in dcfg.get('summaries_over_sets', [])
    for name, file in tables.items():
        parts = [_read(os.path.join(unit_dir(cfg, ds, key), file)) for ds in done]
        if name == 'dependence_metrics':
            parts = [t[t['analysis'] == 'dependence'] if len(t) else t for t in parts]
        table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if name == 'contrasts' and over_sets and len(table):
            table = summaries_over_sets(table)
            if skipped:
                table.loc[table['finding'] == 'summary', ['p_fdr', 'significant_fdr05']] = [np.nan, False]
        out = os.path.join(dcfg['dir'], f'{modality}_{name}{table_suffix(cfg, key, exclude_overlap, modality)}.csv')
        os.makedirs(dcfg['dir'], exist_ok=True)
        write_csv_if_changed(table, out)
    if skipped:
        raise MissingInput(f'[reader_scores {modality}] {len(skipped)} input(s) missing: ' + '; '.join(skipped))
