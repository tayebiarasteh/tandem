"""
analysis/matched_odds.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from analysis.anchored_partners import REDUCERS, load_readers, reference_weights, stable_human_ids
from analysis.case_resampling import pair_tensor
from analysis.local_validation import SETS, _save, _signature, listing, require_tables, stage_inputs
from analysis.operating_points import dataset_references
from config.serde import read_config
from Inference.report_utils import add_fdr
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, cluster_weights, log_odds_ratio, shift_reflect_p
VERSION = 1
MISS_FLOORS = (1, 5, 10)

def reference_components(per, design):
    H, names, label = (per['H'], per['names'], per['label'])
    ids = stable_human_ids(H, names)
    if ids is None:
        return None
    calls = {r: np.full(len(H), np.nan) for r in ids}
    one = {r: np.zeros(len(H)) for r in ids}
    two = {}
    for h in range(H.shape[1]):
        w = reference_weights(H, (h,), design, label)
        for reader in ids:
            own = (names[:, h] == reader) & np.isfinite(H[:, h])
            calls[reader][own] = H[own, h]
            one[reader] += w * own
    for a, b in combinations(range(H.shape[1]), 2):
        w = reference_weights(H, (a, b), design, label)
        observed = np.isfinite(H[:, a]) & np.isfinite(H[:, b])
        keys = [tuple(sorted((str(x), str(y)))) for x, y in zip(names[:, a], names[:, b])]
        for key in set((k for k, ok in zip(keys, observed) if ok)):
            mask = observed & np.array([k == key for k in keys])
            two.setdefault(key, np.zeros(len(H)))
            two[key] += w * mask
    return (calls, one, two)

def component(first, human, alternatives, exposure, W, minimum):
    valid = (exposure > 0) & np.isfinite(first) & np.isfinite(human) & np.isfinite(alternatives).all(axis=1)
    n_positive = int(valid.sum())
    n_misses = int((valid & (first == 0)).sum())
    if n_positive < minimum or n_misses < 1:
        return None
    comparators = np.column_stack([human[valid], alternatives[valid]])
    cells = pair_tensor(first[valid, None], comparators, exposure[valid])
    point = cells.sum(axis=0)
    totals = (W[:, valid] @ cells.reshape(n_positive, -1)).reshape(N_BOOT, len(point), 4)
    values = log_odds_ratio(*point.T)[0]
    boot = log_odds_ratio(*np.moveaxis(totals, -1, 0))[0]
    boot[totals.sum(axis=-1) == 0] = np.nan
    estimates = {name: (float(values[0] - reduce(values[1:])), boot[:, 0] - reduce(boot[:, 1:], axis=1)) for name, reduce in REDUCERS.items()}
    return dict(n_positive=n_positive, n_misses=n_misses, n_partners=alternatives.shape[1], n_zero_cell_tables=int((point == 0).any(axis=1).sum()), human_log_or=float(values[0]), values=estimates)

def finding_components(refs, finding, readers, panel, W, minimum):
    humans = reference_components(refs['per'][finding], refs['design'])
    if humans is None:
        return {'R1': [], 'R2': []}
    human_calls, one, two = humans
    eligible = {r: d['calls'][finding] for r, d in readers.items() if finding in d['calls'] and np.isfinite(d['calls'][finding]).any() and (panel == 'all_available' or (d['credible'][finding] and d['level'][finding]))}
    result = {'R1': [], 'R2': []}
    if not eligible:
        return result
    for first, a in eligible.items():
        partners = [r for r in eligible if readers[r]['lineage'] != readers[first]['lineage']]
        if not partners:
            continue
        alternatives = np.column_stack([eligible[r] for r in partners])
        for h, b in human_calls.items():
            unit = component(a, b, alternatives, one[h], W, minimum)
            if unit is not None:
                result['R1'].append(dict(first_reader=first, human_partner=h, **unit))
    alternatives = np.column_stack(list(eligible.values()))
    for first, a in human_calls.items():
        for h, b in human_calls.items():
            if first == h:
                continue
            exposure = two.get(tuple(sorted((first, h))))
            if exposure is None:
                continue
            unit = component(a, b, alternatives, exposure, W, minimum)
            if unit is not None:
                result['R2'].append(dict(first_reader=first, human_partner=h, **unit))
    return result

def summaries(dataset, panel, findings):
    rows = []
    for contrast, minimum in product(['R1', 'R2'], MISS_FLOORS):
        for ai_name, human_name, first_name, finding_name in product(REDUCERS, repeat=4):
            per = {}
            components = 0
            for finding, records in findings.items():
                units = [u for u in records[contrast] if u['n_misses'] >= minimum]
                if not units:
                    continue
                firsts = {}
                for first in sorted({u['first_reader'] for u in units}):
                    values = [u['values'][ai_name] for u in units if u['first_reader'] == first]
                    reduce = REDUCERS[human_name]
                    firsts[first] = (float(reduce([v[0] for v in values])), reduce(np.stack([v[1] for v in values]), axis=0))
                reduce = REDUCERS[first_name]
                per[finding] = (float(reduce([v[0] for v in firsts.values()])), reduce(np.stack([v[1] for v in firsts.values()]), axis=0), len(firsts), len(units))
                components += len(units)
            if not per:
                continue
            reduce = REDUCERS[finding_name]
            blocks = [(f, *v, 1) for f, v in per.items()]
            blocks.append(('summary', float(reduce([v[0] for v in per.values()])), reduce(np.stack([v[1] for v in per.values()]), axis=0), sum((v[2] for v in per.values())), components, len(per)))
            for finding, point, boot, n_first, n_components, n_findings in blocks:
                finite = boot[np.isfinite(boot)]
                p = shift_reflect_p(boot, point) if len(finite) > 1 and np.std(finite) > 1e-15 else np.nan
                rows.append(dict(dataset=dataset, panel=panel, contrast=contrast, minimum_misses=minimum, ai_aggregation=ai_name, human_aggregation=human_name, first_aggregation=first_name, finding_aggregation=finding_name, finding=finding, value=point, p_raw=p, n_replicates=len(finite), n_first_readers=n_first, n_components=n_components, n_findings=n_findings))
    return pd.DataFrame(rows)

@single_shot_line('matched_odds', lambda cfg: stage_inputs(cfg, ['context'], SETS))
def main_matched_odds(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    require_tables(cfg, ['context'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation' / 'matched_odds'
    out.mkdir(parents=True, exist_ok=True)
    context_path = root / 'final_tables/tandem_context.csv'
    context = pd.read_csv(context_path, usecols=['kind', 'reader', 'field', 'value'], low_memory=False)
    registry = context[context.kind.eq('reader')].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in ['analysis/matched_odds.py', 'analysis/anchored_partners.py', 'analysis/case_resampling.py', 'analysis/pair_cells.py', 'analysis/operating_points.py', 'analysis/designs.py', 'Inference/stats_utils.py']}
    results = []
    for dataset in SETS:
        path, coverage_path, meta = (out / f'{dataset}.csv', out / f'{dataset}_coverage.csv', out / f'{dataset}.json')
        inputs = listing(root / 'references' / dataset, '*.csv') + listing(root / 'operating_points' / dataset, '*.npz')
        parameters = dict(version=VERSION, n_boot=N_BOOT, seed=BOOT_SEED, dependencies=dependencies, context=_signature(context_path), inputs={str(p.relative_to(root)): _signature(p) for p in inputs}, designs=cfg['designs'], minimum_positive=cfg['dependence']['min_positive_cases'], min_reads=cfg['dependence']['min_reads'], miss_floors=MISS_FLOORS)
        parameters = json.loads(json.dumps(parameters))
        if all((p.exists() for p in [path, coverage_path, meta])):
            saved = json.loads(meta.read_text())
            if saved['parameters'] == parameters and saved['sha256'] == _signature(path) and (saved['coverage_sha256'] == _signature(coverage_path)):
                result = pd.read_csv(path, low_memory=False, float_precision='round_trip')
                if len(result):
                    results.append(result)
                continue
        refs = dataset_references(cfg, dataset)
        W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=float)
        readers = load_readers(root, dataset, registry, refs)
        tables, coverage = ([], [])
        for panel in ['radiologist_level', 'all_available']:
            findings = {}
            for finding in tqdm(refs['findings'], desc=f'Matched OR {dataset} {panel}'):
                per = refs['per'][finding]
                if stable_human_ids(per['H'], per['names']) is None:
                    coverage.append(dict(dataset=dataset, panel=panel, finding=finding, status='stable_reader_identities_unavailable'))
                    continue
                units = finding_components(refs, finding, readers, panel, W, int(cfg['dependence']['min_positive_cases']))
                findings[finding] = units
                for contrast, records in units.items():
                    coverage.extend((dict(dataset=dataset, panel=panel, finding=finding, contrast=contrast, status='complete', **{k: v for k, v in u.items() if k != 'values'}) for u in records))
            result = summaries(dataset, panel, findings)
            if len(result):
                tables.append(result)
        result = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=['dataset', 'panel', 'contrast', 'minimum_misses', 'finding', 'value', 'p_raw'])
        _save(result, path)
        _save(pd.DataFrame(coverage), coverage_path)
        write_json_atomic(str(meta), dict(parameters=parameters, sha256=_signature(path), coverage_sha256=_signature(coverage_path)))
        if len(result):
            results.append(result)
        append_status(status_path(cfg, 'matched_odds'), f'matched odds {dataset}: {len(result)} rows, {len(coverage)} components')
    combined = pd.concat(results, ignore_index=True)
    combined['scope'] = np.where(combined.finding.eq('summary'), 'all_sets', combined.dataset)
    family = ['panel', 'contrast', 'minimum_misses', 'ai_aggregation', 'human_aggregation', 'first_aggregation', 'finding_aggregation', 'scope']
    _save(add_fdr(combined, family), out / 'summary.csv')
