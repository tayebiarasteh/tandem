"""
analysis/groups.py
Created on November 3, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from analysis.operating_points import dataset_references
from analysis.pair_cells import member_cells
from analysis.pairs import ai_calls, check_rule, credible_readers, pair_design, primary_rule, restrict, table_suffix, unit_dir, variant_key
from config.serde import read_config
from data_loader.build_utils import file_signature
from Inference.report_utils import add_fdr, metric_from_replicates, stat_row
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic, write_csv_if_changed, write_npz_atomic
from Inference.stats_utils import cluster_weights, shift_reflect_p
from readers.panel import lineage_digest
PROJECT = 'Tandem'
VERSION = 3
SUMMARY_VERSION = 4
KINDS = ('human', 'ai')

def group_sizes(cfg: Dict, dataset: str, has_humans: bool) -> List[int]:
    return [2, 3] if has_humans and dataset in cfg['groups']['designs_k3'] else [2]

def group_rows(H: np.ndarray, calls: np.ndarray, exclude: Sequence[int], design: str, label: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    ones = np.ones(H.shape[0])
    c = member_cells(H, ones, ones, exclude, design, label)
    valid = np.isfinite(calls).all(axis=1)
    return (np.where(valid, c[:, 3], 0).astype(np.float64), np.where(valid[:, None], calls == 0, False))

def _log_ratio(P: np.ndarray, A: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    zero = (A == 0) | (M == 0).any(axis=-1)
    a, m, p = (np.where(zero, A + 0.5, A), np.where(zero[..., None], M + 0.5, M), np.where(zero, P + 1.0, P))
    with np.errstate(invalid='ignore', divide='ignore'):
        s = a / p
        ind = np.prod(m / p[..., None], axis=-1)
        return (np.where(P > 0, s, np.nan), np.where(P > 0, ind, np.nan), np.where(P > 0, np.log(s) - np.log(ind), np.nan))

def group_statistics(npos: np.ndarray, miss: np.ndarray, W: np.ndarray, n_perm: int, seed: int) -> Dict:
    allmiss = miss.all(axis=1)
    point = _log_ratio(np.array(npos.sum()), np.array((npos * allmiss).sum()), (npos[:, None] * miss).sum(axis=0))
    boot = _log_ratio(W @ npos, W @ (npos * allmiss), W @ (npos[:, None] * miss))
    perm = np.full(n_perm, np.nan)
    return {'share': float(point[0]), 'independence': float(point[1]), 'log_ratio': float(point[2]), 'p': np.nan, 'boot_share': boot[0], 'boot_independence': boot[1], 'boot_log_ratio': boot[2], 'perm_log_ratio': perm, 'n_pos_cases': int((npos > 0).sum()), 'haldane': bool((npos * allmiss).sum() == 0 or ((npos[:, None] * miss).sum(axis=0) == 0).any())}

def ai_representatives(ai: Dict[str, Dict], finding: str, floor: bool) -> Dict[str, str]:
    best: Dict[str, Tuple[float, str]] = {}
    for rid in credible_readers(ai, finding, floor):
        d = ai[rid]
        j = d['findings'].index(finding)
        score = float(d['auroc'][j]) if np.isfinite(d['auroc'][j]) else -np.inf
        lineage = d['reader']['lineage']
        if lineage not in best or score > best[lineage][0]:
            best[lineage] = (score, rid)
    return {lin: rid for lin, (_, rid) in sorted(best.items())}

def human_groups(H: np.ndarray, names: np.ndarray, k: int, design: str, label: Optional[np.ndarray]) -> List[Dict]:
    if names.shape != H.shape:
        raise ValueError('Human identities must align with calls')
    observed = np.isfinite(H)
    names = names.astype(str)
    if any((x.lower() in ('', 'nan', 'none') for x in names[observed])):
        return []
    people = sorted(set(names[observed]))
    aligned = np.full((len(H), len(people)), np.nan)
    index = {name: j for j, name in enumerate(people)}
    for i, valid in enumerate(observed):
        row = names[i, valid]
        if len(set(row)) != len(row):
            raise ValueError('One case assigns the same identity to multiple human readers')
        aligned[i, [index[name] for name in row]] = H[i, valid]
    out = []
    for slots in combinations(range(len(people)), k):
        npos, miss = group_rows(aligned, aligned[:, list(slots)], slots, design, label)
        if npos.sum() > 0:
            out.append({'kind': 'human', 'k': k, 'members': '|'.join((people[s] for s in slots)), 'lineages': '', 'design': design, 'npos': npos, 'miss': miss})
    return out

def finding_groups(cfg: Dict, refs: Dict, finding: str, ai: Dict[str, Dict], floor: bool, ai_only: bool) -> List[Dict]:
    per = refs['per'][finding]
    H, label = (per['H'], per['label'])
    has_humans = H.shape[1] >= 2 and (not ai_only)
    reps = ai_representatives(ai, finding, floor)
    out = []
    for k in group_sizes(cfg, refs['dataset'], has_humans):
        design = refs['design'] if k == 2 else cfg['groups']['designs_k3'][refs['dataset']]
        if has_humans:
            out.extend(human_groups(H, per['names'], k, design, label))
        for lineages in combinations(sorted(reps), k):
            members = [reps[lin] for lin in lineages]
            calls = np.stack([ai[m]['calls'][:, ai[m]['findings'].index(finding)] for m in members], axis=1)
            npos, miss = group_rows(H, calls, (), design, label)
            if npos.sum() > 0:
                out.append({'kind': 'ai', 'k': k, 'members': '|'.join(members), 'lineages': '|'.join(lineages), 'design': design, 'npos': npos, 'miss': miss})
    return out

def group_path(cfg: Dict, dataset: str, key: str, finding: str) -> str:
    return os.path.join(unit_dir(cfg, dataset, key), 'groups', f'{finding}.npz')

def _finding_unit(cfg: Dict, modality: str, refs: Dict, finding: str, rule: str, key: str, ai: Dict[str, Dict], weights: Callable[[], np.ndarray], floor: bool, ai_only: bool):
    scfg = cfg['stats']
    dataset = refs['dataset']
    out = group_path(cfg, dataset, key, finding)
    rows_csv = out[:-len('.npz')] + '_rows.csv'
    params = {'stage': 'reader_scores', 'analysis': 'E9', 'version': VERSION, 'dataset': dataset, 'rule': rule, 'finding': finding, 'design': refs['design'], 'designs_k3': cfg['groups']['designs_k3'].get(dataset), 'references': refs['identity'], 'n_boot': int(scfg['n_boot']), 'n_perm': int(scfg['n_perm']), 'boot_seed': int(scfg['boot_seed']), 'points': {rid: d['signature'] for rid, d in sorted(ai.items())}, 'variant': key, 'floor': bool(floor), 'ai_only': bool(ai_only), 'lineages': lineage_digest([d['reader'] for d in ai.values()])}

    def build():
        from tqdm import tqdm
        groups = finding_groups(cfg, refs, finding, ai, floor, ai_only)
        W = weights()
        base = {'experiment': 'E9', 'dataset': dataset, 'rule': rule, 'variant': key, 'case_set': refs.get('case_set', 'full'), 'design': refs['design'], 'finding': finding}
        metrics, stats = ([], [])
        keep = {k: [] for k in ('kind', 'k', 'members', 'lineages', 'share', 'independence', 'log_ratio', 'p', 'n_pos', 'boot_share', 'boot_independence', 'boot_log_ratio', 'perm_log_ratio')}
        for g in tqdm(groups, desc=f'{dataset}|{rule}|{finding} groups', unit='group', leave=False):
            st = group_statistics(g['npos'], g['miss'], W, int(scfg['n_perm']), int(scfg['boot_seed']))
            ident = {**base, 'group_kind': g['kind'], 'group_size': g['k'], 'members': g['members'], 'lineages': g['lineages'], 'group_design': g['design'], 'n_ref_positive_cases': st['n_pos_cases']}
            for name, boot in (('systemic_failure_share', st['boot_share']), ('independence_share', st['boot_independence'])):
                metrics.append({**ident, 'analysis': 'systemic_failure', 'metric': name, **metric_from_replicates(boot, st['n_pos_cases'], 'proportion', f"{dataset} {finding} {g['members']} {name}")})
            stats.append({**ident, 'measure': 'log_systemic_failure_ratio', 'haldane': st['haldane'], **stat_row(st['log_ratio'], st['p'], st['n_pos_cases'])})
            for k, v in (('kind', g['kind']), ('k', g['k']), ('members', g['members']), ('lineages', g['lineages']), ('share', st['share']), ('independence', st['independence']), ('log_ratio', st['log_ratio']), ('p', st['p']), ('n_pos', st['n_pos_cases']), ('boot_share', st['boot_share']), ('boot_independence', st['boot_independence']), ('boot_log_ratio', st['boot_log_ratio']), ('perm_log_ratio', st['perm_log_ratio'])):
                keep[k].append(v)
        write_csv_atomic(pd.DataFrame(metrics + stats), rows_csv)
        G, B = (len(groups), W.shape[0])
        arrays = {k: np.array(keep[k], dtype=object) for k in ('kind', 'members', 'lineages')}
        arrays.update(k=np.array(keep['k'], dtype=np.int64), share=np.array(keep['share'], dtype=np.float64), independence=np.array(keep['independence'], dtype=np.float64), log_ratio=np.array(keep['log_ratio'], dtype=np.float64), p=np.array(keep['p'], dtype=np.float64), n_pos=np.array(keep['n_pos'], dtype=np.int64), boot_share=np.array(keep['boot_share'], dtype=np.float32).reshape(G, B), boot_independence=np.array(keep['boot_independence'], dtype=np.float32).reshape(G, B), boot_log_ratio=np.array(keep['boot_log_ratio'], dtype=np.float32).reshape(G, B), perm_log_ratio=np.array(keep['perm_log_ratio'], dtype=np.float32).reshape(G, int(scfg['n_perm'])))
        write_npz_atomic(out, **arrays)
        append_status(status_path(cfg, 'reader_scores'), f"{dataset} {rule} {finding}: {G} groups ({sum((1 for g in groups if g['kind'] == 'human'))} human)")

    def valid():
        return os.path.exists(rows_csv) and os.path.exists(out)
    tag = f'reader_scores_{dataset}__{key}__groups__{finding}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def load_groups(cfg: Dict, dataset: str, key: str, finding: str) -> Dict[str, np.ndarray]:
    with np.load(group_path(cfg, dataset, key, finding), allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

def _select(z: Dict, kind: str, k: int, minimum: int) -> np.ndarray:
    return np.flatnonzero((z['kind'].astype(str) == kind) & (z['k'] == k) & np.isfinite(z['log_ratio']) & (z['n_pos'] >= minimum))

def summary_rows(base: Dict, units: Dict[str, Dict], minimum: int) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    metrics, stats, contrasts = ([], [], [])
    medians: Dict[Tuple[str, int], Dict[str, Tuple[float, np.ndarray]]] = {}
    sizes = sorted({int(k) for z in units.values() for k in z['k']})
    for kind in KINDS:
        for k in sizes:
            per = {}
            for f, z in units.items():
                idx = _select(z, kind, k, minimum)
                if not idx.size:
                    continue
                common = {**base, 'finding': f, 'group_kind': kind, 'group_size': k, 'n_groups': int(idx.size)}
                for name, col in (('median_systemic_failure_share', 'boot_share'), ('median_independence_share', 'boot_independence')):
                    metrics.append({**common, 'analysis': 'systemic_failure', 'metric': name, **metric_from_replicates(np.median(z[col][idx].astype(np.float64), axis=0), int(np.max(z['n_pos'][idx])), 'proportion', f"{base['dataset']} {f} {kind} {k} {name}")})
                point = float(np.median(z['log_ratio'][idx]))
                perm = np.median(z['perm_log_ratio'][idx].astype(np.float64), axis=0)
                stats.append({**common, 'measure': 'median_log_systemic_failure_ratio', **stat_row(point, np.nan, int(idx.size))})
                per[f] = (point, np.median(z['boot_log_ratio'][idx].astype(np.float64), axis=0), perm)
            if per:
                point = float(np.median([v[0] for v in per.values()]))
                perm = np.median(np.stack([v[2] for v in per.values()]), axis=0)
                stats.append({**base, 'finding': 'median_over_findings', 'group_kind': kind, 'group_size': k, 'n_findings': len(per), 'measure': 'median_log_systemic_failure_ratio', **stat_row(point, np.nan, len(per))})
            medians[kind, k] = per
    for k in sizes:
        ai_m, hu_m = (medians.get(('ai', k), {}), medians.get(('human', k), {}))
        diffs = {f: (ai_m[f][0] - hu_m[f][0], ai_m[f][1] - hu_m[f][1]) for f in ai_m if f in hu_m}
        for f, (point, reps) in diffs.items():
            contrasts.append({**base, 'finding': f, 'contrast': 'ai_minus_human', 'group_size': k, 'measure': 'median_log_systemic_failure_ratio_difference', **stat_row(point, shift_reflect_p(reps, point), 2)})
        if diffs:
            point = float(np.median([d[0] for d in diffs.values()]))
            reps = np.median(np.stack([d[1] for d in diffs.values()]), axis=0)
            contrasts.append({**base, 'finding': 'summary', 'contrast': 'ai_minus_human', 'group_size': k, 'n_findings': len(diffs), 'measure': 'median_log_systemic_failure_ratio_difference', **stat_row(point, shift_reflect_p(reps, point), len(diffs))})
    return (metrics, stats, contrasts)

def summary_params(dataset: str, rule: str, key: str, minimum: int, signatures: Dict) -> Dict:
    return {'stage': 'reader_scores', 'analysis': 'E9', 'version': SUMMARY_VERSION, 'dataset': dataset, 'rule': rule, 'variant': key, 'min_positive_cases': minimum, 'findings': signatures}

def _summary_unit(cfg: Dict, modality: str, dataset: str, rule: str, key: str, findings: List[str]):
    d = os.path.join(unit_dir(cfg, dataset, key), 'groups')
    out_metrics, out_stats, out_contrasts = (os.path.join(d, f'summary_{t}.csv') for t in ('metrics', 'statistics', 'contrasts'))
    minimum = int(cfg['dependence']['min_positive_cases'])
    params = summary_params(dataset, rule, key, minimum, {f: file_signature(group_path(cfg, dataset, key, f)) for f in findings})

    def build():
        units = {f: load_groups(cfg, dataset, key, f) for f in findings}
        base = {'experiment': 'E9', 'dataset': dataset, 'rule': rule, 'variant': key}
        rows = [_read(group_path(cfg, dataset, key, f)[:-len('.npz')] + '_rows.csv') for f in findings]
        rows = pd.concat([r for r in rows if len(r)], ignore_index=True) if any((len(r) for r in rows)) else pd.DataFrame()
        if len(rows):
            rows = rows[rows['n_ref_positive_cases'] >= minimum]
        m, s, c = summary_rows(base, units, minimum)
        metrics = pd.concat([rows[rows['metric'].notna()] if len(rows) and 'metric' in rows else pd.DataFrame(), pd.DataFrame(m)], ignore_index=True)
        stats = pd.concat([rows[rows['measure'].notna()] if len(rows) and 'measure' in rows else pd.DataFrame(), pd.DataFrame(s)], ignore_index=True)
        if len(stats):
            stats = add_fdr(stats, ['experiment', 'dataset', 'rule', 'group_kind', 'group_size', 'measure'])
        contrasts = pd.DataFrame(c)
        if len(contrasts):
            contrasts = add_fdr(contrasts, ['experiment', 'dataset', 'rule', 'contrast', 'group_size'])
        write_csv_atomic(metrics, out_metrics)
        write_csv_atomic(stats, out_stats)
        write_csv_atomic(contrasts, out_contrasts)
        append_status(status_path(cfg, 'reader_scores'), f'{dataset} {rule} E9: {len(stats)} statistic rows, {len(contrasts)} contrast rows')

    def valid():
        return all((os.path.exists(p) for p in (out_metrics, out_stats, out_contrasts)))
    tag = f'reader_scores_{dataset}__{key}__groups__summary'
    return (tag, lambda wait: run_build_unit(cfg, tag, out_contrasts, params, valid, build, wait=wait))

def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, float_precision='round_trip', low_memory=False) if os.path.getsize(path) > 1 else pd.DataFrame()

def main_groups(cfg_path: str, modality: str, readers: Callable[[Dict], List[Dict]], rule: Optional[str]=None, datasets: Optional[List[str]]=None, floor: bool=True, panel: Optional[str]=None) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    dcfg = cfg['dependence']
    rule = rule or primary_rule(cfg, modality)
    check_rule(rule, 'E9')
    key = variant_key(rule, panel=panel, floor=floor)
    skipped, done = ([], [])
    for dataset in datasets or dcfg['datasets'][modality]:
        try:
            refs = dataset_references(cfg, dataset, design=pair_design(cfg, dataset))
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        ai, missing = ai_calls(cfg, dataset, readers(cfg), rule)
        if missing:
            skipped.append(f"{dataset}: no operating points of {', '.join(missing)}")
        if not ai:
            continue
        refs, ai = restrict(refs, ai, 'full')
        state: Dict = {}

        def weights(refs=refs, state=state):
            if 'W' not in state:
                state['W'] = cluster_weights(refs['groups'], int(cfg['stats']['n_boot']), int(cfg['stats']['boot_seed']), dtype=np.float64)
            return state['W']
        ai_only = dataset in dcfg.get('ai_only', [])
        run_build_units([_finding_unit(cfg, modality, refs, f, rule, key, ai, weights, floor, ai_only) for f in refs['findings']], f'[E9 {dataset} {key}]')
        run_build_units([_summary_unit(cfg, modality, dataset, rule, key, refs['findings'])], f'[E9 {dataset} summary]')
        done.append(dataset)
    for name in ('metrics', 'statistics', 'contrasts'):
        parts = [_read(os.path.join(unit_dir(cfg, ds, key), 'groups', f'summary_{name}.csv')) for ds in done]
        out = os.path.join(dcfg['dir'], f'{modality}_groups_{name}{table_suffix(cfg, key, False, modality)}.csv')
        os.makedirs(dcfg['dir'], exist_ok=True)
        write_csv_if_changed(pd.concat([p for p in parts if len(p)], ignore_index=True) if any((len(p) for p in parts)) else pd.DataFrame(), out)
    if skipped:
        raise MissingInput(f'[E9 {modality}] {len(skipped)} input(s) missing: ' + '; '.join(skipped))
