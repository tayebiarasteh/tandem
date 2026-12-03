"""
analysis/paired_thresholds.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from analysis.anchored_partners import REDUCERS, finding_units, load_readers
from analysis.local_validation import SETS, _save, _signature, listing, require_tables, stage_inputs
from analysis.operating_points import calls, dataset_references, sens_threshold
from analysis.threshold_candidates import all_score_threshold
from config.serde import read_config
from Inference.report_utils import add_fdr, metric_from_replicates, metric_row
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, bootstrap_summary, cluster_weights, shift_reflect_p
VERSION = 1

def threshold_summary(boot, point, n, state, what):
    mean, sd, lo, hi, n_rep = bootstrap_summary(boot)
    tolerance = 1e-09 * max(1.0, abs(mean), abs(lo), abs(hi))
    inside = not np.isfinite(mean) or lo - tolerance <= mean <= hi + tolerance
    if inside:
        row = metric_from_replicates(boot, n, 'difference', what)
    else:
        finite = boot[np.isfinite(boot)]
        if state != 'change' or lo != 0 or hi != 0 or (np.mean(finite == 0) < 0.95):
            raise ValueError(f'{what}: unexplained mean outside its percentile interval')
        row = dict(metric_row(mean, sd, np.nan, np.nan, n, 'difference', what), n_replicates=n_rep)
    return dict(row, mean_in_ci=inside, point_in_ci=bool(lo - tolerance <= point <= hi + tolerance), percentile_low=lo, percentile_high=hi, interval_status='percentile' if inside else 'sparse_change_interval_withheld')

def threshold_readers(root, refs, registry):
    before = load_readers(root, refs['dataset'], registry, refs)
    after = {}
    coverage = []
    for reader in list(before):
        if refs['dataset'] == 'vindr_cxr' and reader.startswith('cxr__head_'):
            del before[reader]
            coverage.append(dict(reader=reader, finding='all', status='nested_calibration_scores_unavailable'))
            continue
        old, new = ({}, {})
        with np.load(root / 'operating_points' / refs['dataset'] / f'{reader}.npz', allow_pickle=True) as z:
            k = list(z['rules'].astype(str)).index('sens')
            for j, finding in enumerate(z['findings'].astype(str)):
                if z['degenerate'][j] or np.isnan(z['thresholds'][k, :, j]).all():
                    coverage.append(dict(reader=reader, finding=finding, status='no_sensitivity_threshold'))
                    continue
                score, pos = (z['scores'][:, j].astype(float), refs['per'][finding]['pos'])
                prior, alternative = ([], [])
                for fold, aim in enumerate(z['target_sensitivity'][:, j]):
                    cal = refs['fold'] != fold
                    prior.append(sens_threshold(score[cal], pos[cal], aim))
                    alternative.append(all_score_threshold(score[cal], pos[cal], aim))
                prior, alternative = (np.asarray(prior), np.asarray(alternative))
                np.testing.assert_allclose(prior, z['thresholds'][k, :, j], rtol=0, atol=0, equal_nan=True)
                old[finding] = calls(score, prior[refs['fold']])
                new[finding] = calls(score, alternative[refs['fold']])
                np.testing.assert_array_equal(old[finding], z['calls'][k, :, j])
                np.testing.assert_array_equal(np.isfinite(old[finding]), np.isfinite(new[finding]))
                coverage.append(dict(reader=reader, finding=finding, status='reproduced', n_calls_changed=int(np.nansum(old[finding] != new[finding]) - np.isnan(old[finding]).sum())))
        before[reader] = {**before[reader], 'calls': old}
        after[reader] = {**before[reader], 'calls': new}
    return (before, after, coverage)

def paired_summaries(dataset, panel, old, new):
    rows, coverage = ([], [])
    common = {}
    for finding in old:
        common[finding] = {}
        for contrast in ['R1', 'R2']:
            a = {u['first_reader']: u for u in old[finding][contrast]}
            b = {u['first_reader']: u for u in new[finding][contrast]}
            ids = sorted(set(a) & set(b))
            common[finding][contrast] = [(a[r], b[r]) for r in ids]
            coverage.extend((dict(dataset=dataset, panel=panel, finding=finding, contrast=contrast, first_reader=r, status='common_first_reader', misses_before=a[r]['n_misses'], misses_after=b[r]['n_misses']) for r in ids))
    for contrast in ['R1', 'R2']:
        for partner, first, finding_reduce in product(REDUCERS, repeat=3):
            estimates = {}
            for finding, records in common.items():
                units = records[contrast]
                if not units:
                    continue
                sides = []
                for side in (0, 1):
                    values = [u[side]['values'][partner] for u in units]
                    reduce = REDUCERS[first]
                    sides.append((float(reduce([v[0] for v in values])), reduce(np.stack([v[1] for v in values]), axis=0)))
                estimates[finding] = (sides, len(units))
            if not estimates:
                continue
            reduce = REDUCERS[finding_reduce]
            pooled = [(float(reduce([v[0][side][0] for v in estimates.values()])), reduce(np.stack([v[0][side][1] for v in estimates.values()]), axis=0)) for side in (0, 1)]
            blocks = [(f, v[0], v[1], 1) for f, v in estimates.items()]
            blocks.append(('summary', pooled, sum((v[1] for v in estimates.values())), len(estimates)))
            for finding, values, n_first, n_findings in blocks:
                states = [('original', *values[0]), ('all_scores', *values[1]), ('change', values[1][0] - values[0][0], values[1][1] - values[0][1])]
                for state, point, boot in states:
                    finite = boot[np.isfinite(boot)]
                    p = shift_reflect_p(boot, point) if len(finite) > 1 and np.std(finite) > 1e-15 else np.nan
                    rows.append(dict(dataset=dataset, panel=panel, contrast=contrast, threshold_state=state, partner_aggregation=partner, first_aggregation=first, finding_aggregation=finding_reduce, finding=finding, point_raw=point, n_first_readers=n_first, n_findings=n_findings, p_raw=p, **threshold_summary(boot, point, n_first, state, f'Threshold pairs {dataset} {finding} {state}')))
    return (pd.DataFrame(rows), pd.DataFrame(coverage))

@single_shot_line('paired_thresholds', lambda cfg: stage_inputs(cfg, ['context'], SETS))
def main_paired_thresholds(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    require_tables(cfg, ['context'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation' / 'paired_thresholds'
    out.mkdir(parents=True, exist_ok=True)
    context_path = root / 'final_tables/tandem_context.csv'
    context = pd.read_csv(context_path, usecols=['kind', 'reader', 'field', 'value'], low_memory=False)
    registry = context[context.kind.eq('reader')].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in ['analysis/paired_thresholds.py', 'analysis/threshold_candidates.py', 'analysis/anchored_partners.py', 'analysis/pair_cells.py', 'analysis/operating_points.py', 'analysis/designs.py', 'Inference/stats_utils.py', 'Inference/report_utils.py']}
    results = []
    for dataset in SETS:
        path, cp, meta = (out / f'{dataset}.csv', out / f'{dataset}_coverage.csv', out / f'{dataset}.json')
        inputs = listing(root / 'references' / dataset, '*.csv') + listing(root / 'operating_points' / dataset, '*.npz')
        parameters = dict(version=VERSION, n_boot=N_BOOT, seed=BOOT_SEED, dependencies=dependencies, context=_signature(context_path), inputs={str(p.relative_to(root)): _signature(p) for p in inputs}, designs=cfg['designs'], minimum_positive=cfg['dependence']['min_positive_cases'], min_reads=cfg['dependence']['min_reads'])
        if all((p.exists() for p in [path, cp, meta])):
            saved = json.loads(meta.read_text())
            if saved['parameters'] == parameters and saved['sha256'] == _signature(path) and (saved['coverage_sha256'] == _signature(cp)):
                results.append(pd.read_csv(path, low_memory=False, float_precision='round_trip'))
                continue
        refs = dataset_references(cfg, dataset)
        W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=float)
        before, after, coverage = threshold_readers(root, refs, registry)
        tables = []
        for panel in ['radiologist_level', 'all_available']:
            old, new = ({}, {})
            for finding in tqdm(refs['findings'], desc=f'Threshold pairs {dataset} {panel}'):
                old[finding] = finding_units(refs, finding, before, panel, W, int(cfg['dependence']['min_positive_cases']))
                new[finding] = finding_units(refs, finding, after, panel, W, int(cfg['dependence']['min_positive_cases']))
            t, c = paired_summaries(dataset, panel, old, new)
            if len(t):
                tables.append(t)
            coverage += c.to_dict('records')
        result = pd.concat(tables, ignore_index=True)
        _save(result, path)
        _save(pd.DataFrame(coverage).assign(dataset=dataset), cp)
        write_json_atomic(str(meta), dict(parameters=parameters, sha256=_signature(path), coverage_sha256=_signature(cp)))
        results.append(result)
        append_status(status_path(cfg, 'paired_thresholds'), f'paired thresholds {dataset}: {len(result)} rows')
    combined = pd.concat(results, ignore_index=True)
    combined['scope'] = np.where(combined.finding.eq('summary'), 'all_sets', combined.dataset)
    family = ['panel', 'contrast', 'threshold_state', 'partner_aggregation', 'first_aggregation', 'finding_aggregation', 'scope']
    _save(add_fdr(combined, family), out / 'summary.csv')
