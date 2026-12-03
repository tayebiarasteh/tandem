"""
analysis/anchored_partners.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from analysis.local_validation import SETS, _save, _signature, listing, require_tables, stage_inputs
from analysis.operating_points import dataset_references
from analysis.pair_cells import member_cells
from config.serde import read_config
from Inference.report_utils import add_fdr, metric_from_replicates
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, cluster_weights, shift_reflect_p
VERSION = 2
REDUCERS = {'mean': np.mean, 'median': np.median}
MISS_FLOORS = (1, 5, 10, 20)

def stable_human_ids(H, names):
    observed = np.isfinite(H)
    known = np.array([str(x).lower() not in ('', 'nan', 'none') for x in names.ravel()]).reshape(names.shape)
    if not known[observed].all():
        return None
    for row, valid in zip(names, observed):
        if len(set(row[valid])) != int(valid.sum()):
            raise ValueError('One case assigns the same identity to multiple human readers')
    return sorted(set(names[observed]))

def reference_weights(H, exclude, design, label):
    ones = np.ones(len(H))
    return member_cells(H, ones, ones, exclude, design, label)[:, 3].astype(float)

def human_partner_weights(H, design, label):
    exposure, caught = (np.zeros(len(H)), np.zeros(len(H)))
    for h in range(H.shape[1]):
        weight = reference_weights(H, (h,), design, label) * np.isfinite(H[:, h])
        exposure += weight
        caught += weight * (H[:, h] == 1)
    return (exposure, caught)

def first_human_weights(H, names, reader, design, label):
    exposure, missed, caught = (np.zeros(len(H)), np.zeros(len(H)), np.zeros(len(H)))
    for h in range(H.shape[1]):
        own = (names[:, h] == reader) & np.isfinite(H[:, h])
        if not own.any():
            continue
        for j in range(H.shape[1]):
            if h == j:
                continue
            weight = reference_weights(H, (h, j), design, label) * own * np.isfinite(H[:, j])
            exposure += weight
            missed += weight * (H[:, h] == 0)
            caught += weight * (H[:, h] == 0) * (H[:, j] == 1)
    return (exposure, missed, caught)

def anchored_unit(denominator, human_hits, ai_hits, weights, direction):
    counts = np.column_stack([denominator, human_hits, ai_hits])
    point, boot = (counts.sum(axis=0), weights @ counts)
    if point[0] <= 0:
        return None
    with np.errstate(divide='ignore', invalid='ignore'):
        human, human_boot = (point[1] / point[0], boot[:, 1] / boot[:, 0])
        ai, ai_boot = (point[2:] / point[0], boot[:, 2:] / boot[:, [0]])
    result = {name: (direction * (human - reduce(ai)), direction * (human_boot - reduce(ai_boot, axis=1))) for name, reduce in REDUCERS.items()}
    result['rates'] = {name: {'human': (float(human), human_boot), 'ai': (float(reduce(ai)), reduce(ai_boot, axis=1))} for name, reduce in REDUCERS.items()}
    return result

def finding_units(refs, finding, readers, panel, weights, minimum):
    per = refs['per'][finding]
    H, names, label, design = (per['H'], per['names'], per['label'], refs['design'])
    eligible = {}
    for reader, data in readers.items():
        if finding not in data['calls']:
            continue
        calls = data['calls'][finding]
        qualifies = data['credible'][finding] and data['level'][finding]
        if np.isfinite(calls).any() and (panel == 'all_available' or qualifies):
            eligible[reader] = calls
    records = {'R1': [], 'R2': []}
    if not eligible:
        return records
    exposure, human_caught = human_partner_weights(H, design, label)
    for first, calls in eligible.items():
        partners = [r for r in eligible if readers[r]['lineage'] != readers[first]['lineage']]
        if not partners:
            continue
        alternatives = np.column_stack([eligible[r] for r in partners])
        complete = np.isfinite(calls) & np.isfinite(alternatives).all(axis=1)
        n_positive = int(((exposure > 0) & complete).sum())
        if n_positive < minimum:
            continue
        misses = complete * (calls == 0)
        denominator = exposure * misses
        unit = anchored_unit(denominator, human_caught * misses, denominator[:, None] * (alternatives == 1), weights, 1)
        if unit is not None:
            records['R1'].append(dict(first_reader=first, n_partners=len(partners), n_positive=n_positive, n_misses=int((denominator > 0).sum()), values=unit))
    alternatives = np.column_stack(list(eligible.values()))
    complete = np.isfinite(alternatives).all(axis=1)
    human_ids = stable_human_ids(H, names)
    if human_ids is None:
        return records
    for first in human_ids:
        exposure, denominator, human_caught = first_human_weights(H, names, first, design, label)
        n_positive = int(((exposure > 0) & complete).sum())
        if n_positive < minimum:
            continue
        denominator *= complete
        unit = anchored_unit(denominator, human_caught * complete, denominator[:, None] * (alternatives == 1), weights, -1)
        if unit is not None:
            records['R2'].append(dict(first_reader=first, n_partners=len(eligible), n_positive=n_positive, n_misses=int((denominator > 0).sum()), values=unit))
    return records

def summarize_units(dataset, panel, by_finding):
    rows = []
    for contrast in ('R1', 'R2'):
        for partner_reduce in REDUCERS:
            for first_reduce, reduce in REDUCERS.items():
                estimates = {}
                for finding, records in by_finding.items():
                    units = records[contrast]
                    if not units:
                        continue
                    point = float(reduce([u['values'][partner_reduce][0] for u in units]))
                    boot = reduce(np.stack([u['values'][partner_reduce][1] for u in units]), axis=0)
                    estimates[finding] = (point, boot, len(units))
                for finding_reduce, aggregate in REDUCERS.items():
                    common = dict(dataset=dataset, panel=panel, contrast=contrast, partner_aggregation=partner_reduce, first_aggregation=first_reduce, finding_aggregation=finding_reduce, metric='anchored_catch_rate_difference')
                    blocks = [(f, p, b, n, 1) for f, (p, b, n) in estimates.items()]
                    if estimates:
                        point = float(aggregate([v[0] for v in estimates.values()]))
                        boot = aggregate(np.stack([v[1] for v in estimates.values()]), axis=0)
                        blocks.append(('summary', point, boot, sum((v[2] for v in estimates.values())), len(estimates)))
                    for finding, point, boot, n, nf in blocks:
                        finite = boot[np.isfinite(boot)]
                        p = shift_reflect_p(boot, point) if finite.size > 1 and np.std(finite) > 1e-15 else np.nan
                        rows.append(dict(common, finding=finding, point_raw=point, n_first_readers=n, n_findings=nf, p_raw=p, **metric_from_replicates(boot, n, 'difference', f'Anchored {dataset} {contrast} {finding}')))
    if not rows:
        return pd.DataFrame()
    contrasts = pd.DataFrame(rows)
    for contrast in ('R1', 'R2'):
        for partner_reduce in REDUCERS:
            for first_reduce, reduce in REDUCERS.items():
                for partner in ('human', 'ai'):
                    estimates = {}
                    for finding, records in by_finding.items():
                        units = records[contrast]
                        if units:
                            rates = [u['values']['rates'][partner_reduce][partner] for u in units]
                            estimates[finding] = (float(reduce([v[0] for v in rates])), reduce(np.stack([v[1] for v in rates]), axis=0), len(units))
                    for finding_reduce, aggregate in REDUCERS.items():
                        if not estimates:
                            continue
                        point = float(aggregate([v[0] for v in estimates.values()]))
                        boot = aggregate(np.stack([v[1] for v in estimates.values()]), axis=0)
                        rows.append(dict(dataset=dataset, panel=panel, contrast=contrast, partner_aggregation=partner_reduce, first_aggregation=first_reduce, finding_aggregation=finding_reduce, metric=f'anchored_catch_rate_{partner}', finding='summary', point_raw=point, n_first_readers=sum((v[2] for v in estimates.values())), n_findings=len(estimates), p_raw=np.nan, **metric_from_replicates(boot, sum((v[2] for v in estimates.values())), 'proportion', f'Anchored directional summary {dataset} {contrast} {partner}')))
    result = pd.DataFrame(rows)
    assert len(result[result.metric == 'anchored_catch_rate_difference']) == len(contrasts)
    return result

def load_readers(root, dataset, registry, refs):
    tag = 'ct' if dataset == 'cq500' else 'path' if dataset == 'gleason2019' else 'cxr'
    selected = registry[(registry.tag == tag) & (registry.role == 'reader')]
    readers = {}
    for reader, info in selected.iterrows():
        path = root / 'operating_points' / dataset / f'{reader}.npz'
        if not path.exists():
            if reader.startswith('cxr__lb_') and dataset != 'chexpert_test':
                continue
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=True) as z:
            np.testing.assert_array_equal(z['case_ids'].astype(str), refs['case_ids'])
            k = list(z['rules'].astype(str)).index('spec')
            findings = list(z['findings'].astype(str))
            readers[reader] = dict(lineage=info.lineage, calls={f: z['calls'][k, :, j].astype(float) for j, f in enumerate(findings)}, level={f: bool(z['radiologist_level'][j] == 1) for j, f in enumerate(findings)}, credible={f: bool(z['credible'][j] == 1) for j, f in enumerate(findings)})
    return readers

@single_shot_line('anchored_partners', lambda cfg: stage_inputs(cfg, ['context'], SETS))
def main_anchored_partners(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    assert cfg['stats']['n_boot'] == N_BOOT and cfg['stats']['boot_seed'] == BOOT_SEED
    require_tables(cfg, ['context'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation' / 'anchored_partners'
    out.mkdir(parents=True, exist_ok=True)
    context_path = root / 'final_tables' / 'tandem_context.csv'
    context = pd.read_csv(context_path, usecols=['kind', 'reader', 'field', 'value'], low_memory=False, encoding='utf-8')
    registry = context[context.kind == 'reader'].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
    modules = ['analysis/anchored_partners.py', 'analysis/local_validation.py', 'analysis/pair_cells.py', 'analysis/designs.py', 'analysis/operating_points.py', 'Inference/stats_utils.py', 'Inference/report_utils.py']
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in modules}
    for dataset in SETS:
        inputs = listing(root / 'references' / dataset, '*.csv') + listing(root / 'operating_points' / dataset, '*.npz')
        parameters = dict(version=VERSION, dataset=dataset, seed=BOOT_SEED, n_boot=N_BOOT, designs=cfg['designs'], min_reads=cfg['dependence']['min_reads'], min_positive=cfg['dependence']['min_positive_cases'], dependencies=dependencies, context=_signature(context_path), inputs={str(p.relative_to(root)): _signature(p) for p in inputs})
        path, meta = (out / f'{dataset}.csv', out / f'{dataset}.json')
        coverage_path, rates_path = (out / f'{dataset}_coverage.csv', out / f'{dataset}_rates.csv')
        support_path = out / f'{dataset}_support.csv'
        if path.exists() and meta.exists():
            saved = json.loads(meta.read_text())
            if saved['parameters'] == parameters and saved['sha256'] == _signature(path) and coverage_path.exists() and (saved.get('coverage_sha256') == _signature(coverage_path)) and rates_path.exists() and (saved.get('rates_sha256') == _signature(rates_path)) and support_path.exists() and (saved.get('support_sha256') == _signature(support_path)):
                continue
        refs = dataset_references(cfg, dataset)
        weights = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=np.float64)
        readers = load_readers(root, dataset, registry, refs)
        results, coverage, rate_rows, support = ([], [], [], [])
        for panel in ('radiologist_level', 'all_available'):
            findings = {}
            for finding in tqdm(refs['findings'], desc=f'Anchored {dataset} {panel}'):
                records = finding_units(refs, finding, readers, panel, weights, int(cfg['dependence']['min_positive_cases']))
                findings[finding] = records
                per = refs['per'][finding]
                if stable_human_ids(per['H'], per['names']) is None:
                    coverage.append(dict(dataset=dataset, panel=panel, finding=finding, contrast='R2', status='stable_reader_identities_unavailable'))
                for contrast, units in records.items():
                    coverage += [dict(dataset=dataset, panel=panel, finding=finding, contrast=contrast, **{k: v for k, v in unit.items() if k != 'values'}) for unit in units]
                    for unit in units:
                        for aggregation, rates in unit['values']['rates'].items():
                            for partner, (point, boot) in rates.items():
                                rate_rows.append(dict(dataset=dataset, panel=panel, finding=finding, contrast=contrast, first_reader=unit['first_reader'], partner=partner, partner_aggregation=aggregation, point_raw=point, **metric_from_replicates(boot, unit['n_misses'], 'proportion', f'Anchored directional rate {dataset} {finding}')))
            results.append(summarize_units(dataset, panel, findings))
            for minimum_misses in MISS_FLOORS:
                filtered = {finding: {contrast: [u for u in units if u['n_misses'] >= minimum_misses] for contrast, units in records.items()} for finding, records in findings.items()}
                block = summarize_units(dataset, panel, filtered)
                if len(block):
                    support.append(block.assign(minimum_misses=minimum_misses))
        table = pd.concat(results, ignore_index=True)
        _save(table, path)
        _save(pd.DataFrame(coverage), coverage_path)
        _save(pd.DataFrame(rate_rows), rates_path)
        _save(pd.concat(support, ignore_index=True), support_path)
        write_json_atomic(str(meta), dict(parameters=parameters, rows=len(table), sha256=_signature(path), coverage_sha256=_signature(coverage_path), rates_sha256=_signature(rates_path), support_sha256=_signature(support_path)))
        append_status(status_path(cfg, 'anchored_partners'), f'anchored partners {dataset}: {len(table)} summaries, {len(coverage)} first-reader units')
    combined = pd.concat([pd.read_csv(out / f'{d}.csv', low_memory=False, float_precision='round_trip') for d in SETS], ignore_index=True)
    combined['scope'] = np.where(combined.finding == 'summary', 'all_sets', combined.dataset)
    family = ['panel', 'contrast', 'partner_aggregation', 'first_aggregation', 'finding_aggregation', 'scope']
    _save(add_fdr(combined, family), out / 'summary.csv')
    support = pd.concat([pd.read_csv(out / f'{d}_support.csv', low_memory=False, float_precision='round_trip') for d in SETS], ignore_index=True)
    support['scope'] = np.where(support.finding == 'summary', 'all_sets', support.dataset)
    _save(add_fdr(support, [*family, 'minimum_misses']), out / 'support_summary.csv')
