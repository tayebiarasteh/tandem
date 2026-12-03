"""
analysis/robustness.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from itertools import combinations
from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
from analysis.double_reading import main_double_reading
from analysis.groups import main_groups
from analysis.operating_points import dataset_references
from analysis.pair_cells import member_cells, symmetric_cells
from analysis.pairs import HUMANS, ai_calls, contrast_rows, credible_readers, main_dependence, primary_rule
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.references import read_reference
from Inference.report_utils import add_fdr, stat_row
from Inference.resume_utils import ClaimedElsewhere, MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic, write_csv_if_changed, write_npz_atomic
from Inference.stats_utils import cluster_weights, log_odds_ratio, mantel_haenszel_log_or, positive_bootstrap_p
from readers.panel import READERS, ai_pair_type, lineage_digest
PROJECT = 'Tandem'
VERSION = 4
VARIANTS = ('sens', 'single_reference', 'view', 'hedge', 'resolution', 'no_overlap', 'no_floor', 'name_lineages', 'benchmark_readers')
GROUP_VARIANTS = ('sens', 'no_floor', 'name_lineages')
STRATIFIED = ('difficulty', 'box_size')
ANALYSES = VARIANTS + STRATIFIED
SIZES = ('small', 'large')

def pair_members(refs: Dict, finding: str, ai: Dict[str, Dict]) -> List[Tuple[str, str, bool, np.ndarray, np.ndarray, Tuple[int, ...]]]:
    H = refs['per'][finding]['H']
    out = [(f'{HUMANS}|{HUMANS}', 'HH', True, H[:, a], H[:, b], (a, b)) for a, b in combinations(range(H.shape[1]), 2)]
    usable = credible_readers(ai, finding)
    out += [(f'{rid}|{HUMANS}', 'HA', lvl, c, H[:, h], (h,)) for rid, (c, lvl) in usable.items() for h in range(H.shape[1])]
    ids = list(usable)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            kind = ai_pair_type(ai[a]['reader'], ai[b]['reader'])
            if kind:
                out.append((f'{a}|{b}', kind, usable[a][1] and usable[b][1], usable[a][0], usable[b][0], ()))
    return out

def _add(out: Dict, key: Tuple[str, str], kind: str, level: bool, cells: np.ndarray, strata: int) -> None:
    if kind == 'HH':
        cells = symmetric_cells(cells)
    if key in out:
        out[key]['cells'] += cells
    else:
        out[key] = {'type': kind, 'level': level, 'cells': cells, 'strata': strata}

def difficulty_cells(refs: Dict, finding: str, ai: Dict[str, Dict]) -> Dict[Tuple[str, str], Dict]:
    per = refs['per'][finding]
    H = per['H']
    S, rows = (H.shape[1] + 1, np.arange(len(H)))
    out: Dict = {}
    for pair, kind, level, a, b, held in pair_members(refs, finding, ai):
        stratum = np.nansum(H[:, [s for s in range(H.shape[1]) if s not in held]], axis=1).astype(np.int64)
        miss = member_cells(H, a, b, held, refs['design'], per['label'])[:, :4]
        cells = np.zeros((len(H), S * 4), dtype=np.int64)
        for k in range(4):
            cells[rows, stratum * 4 + k] = miss[:, k]
        _add(out, (pair, 'all'), kind, level, cells, S)
    return out

def box_areas(reads: pd.DataFrame, refs: Dict, finding: str) -> np.ndarray:
    r = reads[reads['finding'] == finding]
    pos = {c: i for i, c in enumerate(refs['case_ids'])}
    A = np.full(refs['per'][finding]['H'].shape, np.nan)
    A[r['case_id'].astype(str).map(pos).to_numpy(dtype=np.int64), r['slot'].to_numpy(dtype=np.int64)] = r['box_area'].to_numpy(dtype=float)
    return A

def box_cells(refs: Dict, finding: str, ai: Dict[str, Dict], area: np.ndarray, median: float) -> Dict[Tuple[str, str], Dict]:
    per = refs['per'][finding]
    H = per['H']
    out: Dict = {}
    for size, inside in (('small', area <= median), ('large', area > median)):
        Hs = np.where((H == 1) & ~inside, np.nan, H)
        for pair, kind, level, a, b, held in pair_members(refs, finding, ai):
            _add(out, (pair, size), kind, level, member_cells(Hs, a, b, held, refs['design'], per['label'])[:, :4], 1)
    return out

def stratified_statistic(cells: np.ndarray, strata: int, W: np.ndarray, n_perm: int, seed: int) -> Tuple[float, float, np.ndarray, float]:
    t = cells.sum(axis=0).reshape(strata, 4)
    boot = (W @ cells.astype(np.float64)).reshape(W.shape[0], strata, 4)
    point, reps = (float(mantel_haenszel_log_or(t)[0]), mantel_haenszel_log_or(boot)[0])
    return (point, positive_bootstrap_p(reps, point), reps, float(log_odds_ratio(*t.sum(axis=0))[0]))

def _unit_path(cfg: Dict, dataset: str, analysis: str, name: str) -> str:
    return os.path.join(cfg['robustness']['dir'], dataset, analysis, name)

def _finding_unit(cfg: Dict, analysis: str, refs: Dict, finding: str, ai: Dict[str, Dict], weights: Callable[[], np.ndarray], reads: pd.DataFrame):
    dataset = refs['dataset']
    out = _unit_path(cfg, dataset, analysis, f'{finding}.npz')
    stats_csv = out[:-len('.npz')] + '_statistics.csv'
    scfg, dcfg = (cfg['stats'], cfg['dependence'])
    params = {'stage': 'robustness', 'version': VERSION, 'analysis': analysis, 'dataset': dataset, 'finding': finding, 'design': refs['design'], 'references': refs['identity'], 'points': {rid: d['signature'] for rid, d in sorted(ai.items())}, 'lineages': lineage_digest([d['reader'] for d in ai.values()]), 'min_positive_cases': int(dcfg['min_positive_cases']), 'n_boot': int(scfg['n_boot']), 'n_perm': int(scfg['n_perm']), 'boot_seed': int(scfg['boot_seed']), 'floor': True}

    def build():
        n_perm, seed, minimum = (int(scfg['n_perm']), int(scfg['boot_seed']), int(dcfg['min_positive_cases']))
        median = float('nan')
        if analysis == 'difficulty':
            units = difficulty_cells(refs, finding, ai)
        else:
            area = box_areas(reads, refs, finding)
            positive = area[refs['per'][finding]['H'] == 1]
            median = float(np.nanmedian(positive)) if np.isfinite(positive).any() else float('nan')
            units = box_cells(refs, finding, ai, area, median)
        W = weights()
        keep = {k: [] for k in ('pair', 'type', 'level', 'cls', 'entered', 'n_pos', 'value', 'p', 'boot')}
        rows = []
        base = {'experiment': 'E8', 'analysis': analysis, 'dataset': dataset, 'rule': dcfg['rule'], 'design': refs['design'], 'finding': finding}
        for (pair, cls), u in units.items():
            n_pos = int((u['cells'].sum(axis=1) > 0).sum())
            entered = n_pos >= minimum
            point, p, reps, crude = stratified_statistic(u['cells'], u['strata'], W, n_perm, seed) if entered else (np.nan, np.nan, np.full(W.shape[0], np.nan), np.nan)
            for k, v in (('pair', pair), ('type', u['type']), ('level', u['level']), ('cls', cls), ('entered', entered), ('n_pos', n_pos), ('value', point), ('p', p), ('boot', reps)):
                keep[k].append(v)
            if not entered:
                continue
            first, second = pair.split('|')
            ident = {**base, 'pair': pair, 'pair_type': u['type'], 'first': first, 'second': second, 'radiologist_level': u['level'], 'n_ref_positive_cases': n_pos}
            if analysis == 'difficulty':
                strata = u['cells'].sum(axis=0).reshape(u['strata'], 4)
                rows.append({**ident, 'n_strata': int((strata.sum(axis=1) > 0).sum()), 'crude_log_odds_ratio_miss': crude, 'measure': 'mantel_haenszel_log_odds_ratio_miss', **stat_row(point, p, n_pos)})
            else:
                t = u['cells'].sum(axis=0)
                rows.append({**ident, 'box_size': cls, 'median_box_area': median, 'n11': float(t[0]), 'n10': float(t[1]), 'n01': float(t[2]), 'n00': float(t[3]), 'measure': 'log_odds_ratio_miss', **stat_row(point, p, n_pos)})
        write_csv_atomic(pd.DataFrame(rows), stats_csv)
        n = len(keep['pair'])
        write_npz_atomic(out, pair=np.array(keep['pair'], dtype=object), type=np.array(keep['type'], dtype=object), level=np.array(keep['level'], dtype=bool), cls=np.array(keep['cls'], dtype=object), entered=np.array(keep['entered'], dtype=bool), n_pos=np.array(keep['n_pos'], dtype=np.int64), value=np.array(keep['value'], dtype=np.float64), p=np.array(keep['p'], dtype=np.float64), boot=np.array(keep['boot'], dtype=np.float32).reshape(n, W.shape[0]))
        append_status(status_path(cfg, 'robustness'), f'E8 {analysis} {dataset} {finding}: {n} pair rows, {len(rows)} with {minimum} reference positives')

    def valid():
        return os.path.exists(stats_csv) and os.path.exists(out)
    tag = f'robustness_{analysis}__{dataset}__{finding}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def _class_view(z: Dict[str, np.ndarray], cls: str) -> Dict[str, np.ndarray]:
    i = np.flatnonzero(z['cls'].astype(str) == cls)
    return {'pair': z['pair'][i], 'type': z['type'][i], 'entered': z['entered'][i], 'level': z['level'][i], 'log_or_miss': z['value'][i], 'boot_miss': z['boot'][i]}

def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, float_precision='round_trip', low_memory=False) if os.path.getsize(path) > 1 else pd.DataFrame()

def _summary_unit(cfg: Dict, analysis: str, refs: Dict):
    dataset, findings = (refs['dataset'], refs['findings'])
    out_stats, out_contrasts = (_unit_path(cfg, dataset, analysis, f'summary_{k}.csv') for k in ('statistics', 'contrasts'))
    params = {'stage': 'robustness', 'version': VERSION, 'analysis': analysis, 'dataset': dataset, 'findings': {f: file_signature(_unit_path(cfg, dataset, analysis, f'{f}.npz')) for f in findings}}
    split = ['box_size'] if analysis == 'box_size' else []

    def build():
        parts = [t for t in (_read(_unit_path(cfg, dataset, analysis, f'{f}_statistics.csv')) for f in findings) if len(t)]
        stats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(stats):
            stats = add_fdr(stats, ['experiment', 'analysis', 'dataset', 'pair_type', 'measure'] + split)
        units = {}
        for f in findings:
            with np.load(_unit_path(cfg, dataset, analysis, f'{f}.npz'), allow_pickle=True) as z:
                units[f] = {k: z[k] for k in z.files}
        contrasts = []
        for cls in SIZES if split else ('all',):
            base = {'experiment': 'E8', 'analysis': analysis, 'dataset': dataset, 'rule': cfg['dependence']['rule'], 'design': refs['design'], **({'box_size': cls} if split else {})}
            contrasts += contrast_rows(base, {f: _class_view(z, cls) for f, z in units.items()})
        table = pd.DataFrame(contrasts)
        if len(table):
            table = add_fdr(table, ['experiment', 'analysis', 'dataset', 'contrast', 'subset'] + split)
        write_csv_atomic(stats, out_stats)
        write_csv_atomic(table, out_contrasts)
        append_status(status_path(cfg, 'robustness'), f'E8 {analysis} {dataset}: {len(stats)} pair rows, {len(table)} contrast rows')

    def valid():
        return os.path.exists(out_stats) and os.path.exists(out_contrasts)
    tag = f'robustness_{analysis}__{dataset}__summary'
    return (tag, lambda wait: run_build_unit(cfg, tag, out_contrasts, params, valid, build, wait=wait))

def _stratified(cfg: Dict, modality: str, analysis: str, readers: Callable[[Dict], List[Dict]]) -> None:
    rcfg, rule = (cfg['robustness'], primary_rule(cfg, modality))
    sets = cfg['dependence']['datasets'][modality]
    if analysis == 'box_size':
        sets = [d for d in sets if d in rcfg['box_size_datasets']]
    skipped, done = ([], [])
    for dataset in sets:
        try:
            refs = dataset_references(cfg, dataset)
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        slots = max((d['H'].shape[1] for d in refs['per'].values()), default=0)
        if analysis == 'difficulty' and slots < int(rcfg['difficulty_min_readers']):
            continue
        reads = read_reference(cfg, dataset, 'reads') if analysis == 'box_size' else None
        if analysis == 'box_size' and (refs['design'] != 'held_out_1' or 'box_area' not in reads):
            raise ValueError(f"[E8 box_size] {dataset} has design {refs['design']} and reads without a box area; the split needs a single held-out reader with boxes")
        ai, missing = ai_calls(cfg, dataset, readers(cfg), rule)
        if missing:
            skipped.append(f"{dataset}: no operating points of {', '.join(missing)}")
        for rid, d in ai.items():
            if not np.array_equal(d['case_ids'], refs['case_ids']) or d['findings'] != refs['findings']:
                raise ValueError(f'[E8] the operating points of {rid} on {dataset} are not on the references cases and findings; compute its operating points again')
        state: Dict = {}

        def weights(refs=refs, state=state):
            if 'W' not in state:
                state['W'] = cluster_weights(refs['groups'], int(cfg['stats']['n_boot']), int(cfg['stats']['boot_seed']), dtype=np.float64)
            return state['W']
        run_build_units([_finding_unit(cfg, analysis, refs, f, ai, weights, reads) for f in refs['findings']], f'[robustness {analysis} {dataset}]')
        run_build_units([_summary_unit(cfg, analysis, refs)], f'[robustness {analysis} {dataset} summary]')
        done.append(dataset)
    os.makedirs(rcfg['dir'], exist_ok=True)
    for name in ('statistics', 'contrasts'):
        parts = [t for t in (_read(_unit_path(cfg, d, analysis, f'summary_{name}.csv')) for d in done) if len(t)]
        write_csv_if_changed(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), os.path.join(rcfg['dir'], f'{modality}_{analysis}_{name}.csv'))
    if skipped:
        raise MissingInput(f'[E8 {analysis}] {len(skipped)} input(s) missing: ' + '; '.join(skipped))

def resolution_variants(cfg: Dict) -> List[Dict]:
    return [r for r in READERS if r['role'] == 'variant' and r['tag'] == 'cxr']

def resolution_panel(readers: Callable[[Dict], List[Dict]]) -> Callable[[Dict], List[Dict]]:

    def panel(cfg: Dict) -> List[Dict]:
        variants = {r['id'][:-len('_512')]: r for r in resolution_variants(cfg)}
        return [variants.get(r['id'], r) for r in readers(cfg)]
    return panel

def name_lineage_panel(readers: Callable[[Dict], List[Dict]]) -> Callable[[Dict], List[Dict]]:

    def panel(cfg: Dict) -> List[Dict]:
        return [{**r, 'lineage': r.get('name_lineage') or r['lineage']} for r in readers(cfg)]
    return panel

def _variant_runs(cfg: Dict, modality: str, analysis: str) -> List[Dict]:
    rcfg, sets = (cfg['robustness'], cfg['dependence']['datasets'][modality])
    if analysis == 'sens':
        return [{'rule': 'sens'}]
    if analysis == 'no_floor':
        return [{'floor': False}]
    if analysis == 'name_lineages':
        return [{'panel': 'name_lineages', 'datasets': [d for d in rcfg['name_lineage_datasets'] if d in sets]}]
    if analysis == 'benchmark_readers':
        return [{'reads_variant': 'benchmark', 'design': 'label', 'datasets': [d for d in rcfg['benchmark_readers'] if d in sets]}]
    if analysis == 'single_reference':
        return [{'design': rcfg['single_reference_design'], 'datasets': [d for d in rcfg['single_reference_datasets'] if d in sets]}]
    if analysis == 'view':
        return [{'case_set': f'view={v}', 'datasets': [d for d in rcfg['view_datasets'] if d in sets]} for v in rcfg['views']]
    if analysis == 'hedge':
        return [{'reads_variant': 'hedge_present', 'datasets': [d for d in rcfg['hedge_datasets'] if d in sets]}]
    if analysis == 'resolution':
        return [{'panel': 'res512'}]
    return [{'exclude_overlap': True}]

def main_robustness(cfg_path: str, modality: str, analysis: str, readers: Callable[[Dict], List[Dict]]) -> None:
    if analysis not in ANALYSES:
        raise ValueError(f'[E8] analysis {analysis!r} is not one of {ANALYSES}')
    cfg = read_config(cfg_path)[PROJECT]
    if analysis in STRATIFIED:
        _stratified(cfg, modality, analysis, readers)
        return
    panel = resolution_panel(readers) if analysis == 'resolution' else name_lineage_panel(readers) if analysis == 'name_lineages' else readers
    missing, held = ([], [])
    for kw in _variant_runs(cfg, modality, analysis):
        if 'datasets' in kw and (not kw['datasets']):
            continue
        runs = [lambda: main_dependence(cfg_path, modality, panel, **kw), lambda: main_double_reading(cfg_path, modality, readers=panel, **kw)]
        if analysis in GROUP_VARIANTS:
            runs.append(lambda: main_groups(cfg_path, modality, panel, **{k: v for k, v in kw.items() if k in ('rule', 'datasets', 'floor', 'panel')}))
        for run in runs:
            try:
                run()
            except ClaimedElsewhere as e:
                held.append(str(e))
            except MissingInput as e:
                missing.append(str(e))
    if held:
        raise ClaimedElsewhere(f'[E8 {analysis}] ' + ' | '.join(held))
    if missing:
        raise MissingInput(f'[E8 {analysis}] ' + ' | '.join(missing))

def main_resolution_points(cfg_path: str, dataset: str) -> None:
    from analysis.operating_points import main_operating_points
    from readers_cxr.public import finding_scores, score_cache_path
    main_operating_points(cfg_path, dataset, resolution_variants, finding_scores, score_cache_path, panel='res512')
