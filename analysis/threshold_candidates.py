"""
analysis/threshold_candidates.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.local_validation import SETS, _save, _signature, listing, require_tables, stage_inputs
from analysis.operating_points import _usable, _weighted_above, calls, dataset_references, sens_threshold, targets
from config.serde import read_config
from Inference.report_utils import metric_from_replicates
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, cluster_weights
VERSION = 1

def all_score_threshold(scores, weights, target):
    s, w = _usable(scores, weights)
    if not len(s) or not np.isfinite(target):
        return np.nan
    candidates = np.r_[-np.inf, np.unique(scores[np.isfinite(scores)])]
    valid = np.flatnonzero(_weighted_above(s, w, candidates) >= target * w.sum() * (1 - 1e-12))
    return float(candidates[valid[-1]]) if len(valid) else -np.inf

@single_shot_line('threshold_candidates', lambda cfg: stage_inputs(cfg, ['context'], SETS))
def main_threshold_candidates(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    assert cfg['stats']['n_boot'] == N_BOOT and cfg['stats']['boot_seed'] == BOOT_SEED
    require_tables(cfg, ['context'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation' / 'threshold_candidates'
    out.mkdir(parents=True, exist_ok=True)
    context_path = root / 'final_tables/tandem_context.csv'
    context = pd.read_csv(context_path, usecols=['kind', 'reader', 'field', 'value'], low_memory=False)
    registry = context[context.kind == 'reader'].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in ['analysis/threshold_candidates.py', 'analysis/operating_points.py', 'analysis/pair_cells.py', 'analysis/designs.py', 'Inference/stats_utils.py', 'Inference/report_utils.py']}
    for dataset in SETS:
        refs = dataset_references(cfg, dataset)
        target = targets(cfg, refs)
        weights = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=np.float64)
        tag = 'ct' if dataset == 'cq500' else 'path' if dataset == 'gleason2019' else 'cxr'
        readers = registry[(registry.tag == tag) & (registry.role == 'reader')]
        inputs = listing(root / 'references' / dataset, '*.csv') + listing(root / 'operating_points' / dataset, '*.npz')
        params = dict(version=VERSION, n_boot=N_BOOT, seed=BOOT_SEED, dependencies=dependencies, context=_signature(context_path), dataset=dataset, design=refs['design'], min_reads=cfg['dependence']['min_reads'], factor=cfg['operating_points']['level_factor'], inputs={str(p.relative_to(root)): _signature(p) for p in inputs})
        path, coverage_path, meta = (out / f'{dataset}.csv', out / f'{dataset}_coverage.csv', out / f'{dataset}.json')
        if path.exists() and meta.exists() and coverage_path.exists():
            saved = json.loads(meta.read_text())
            if saved['parameters'] == params and saved['sha256'] == _signature(path) and (saved['coverage_sha256'] == _signature(coverage_path)):
                continue
        rows, coverage = ([], [])
        for reader in readers.index:
            source = root / 'operating_points' / dataset / f'{reader}.npz'
            if not source.exists() and reader.startswith('cxr__lb_') and (dataset != 'chexpert_test'):
                continue
            if dataset == 'vindr_cxr' and reader.startswith('cxr__head_'):
                coverage.append(dict(dataset=dataset, reader=reader, finding='all', status='nested_calibration_scores_unavailable'))
                continue
            with np.load(source, allow_pickle=True) as z:
                np.testing.assert_array_equal(z['case_ids'].astype(str), refs['case_ids'])
                rule = list(z['rules'].astype(str)).index('sens')
                for j, finding in enumerate(z['findings'].astype(str)):
                    base = dict(dataset=dataset, reader=reader, finding=finding)
                    if z['degenerate'][j] or np.isnan(z['thresholds'][rule, :, j]).all():
                        coverage.append(dict(base, status='no_sensitivity_threshold'))
                        continue
                    score, pos, neg = (z['scores'][:, j].astype(float), refs['per'][finding]['pos'], refs['per'][finding]['neg'])
                    old, alternative = ([], [])
                    for fold, aim in enumerate(z['target_sensitivity'][:, j]):
                        cal = refs['fold'] != fold
                        old.append(sens_threshold(score[cal], pos[cal], aim))
                        alternative.append(all_score_threshold(score[cal], pos[cal], aim))
                        if np.isfinite(old[-1]) and np.isfinite(alternative[-1]):
                            assert alternative[-1] >= old[-1]
                            np.testing.assert_allclose((pos[cal] * (score[cal] > old[-1])).sum(), (pos[cal] * (score[cal] > alternative[-1])).sum(), rtol=0, atol=0)
                    old, alternative = (np.asarray(old), np.asarray(alternative))
                    np.testing.assert_allclose(old, z['thresholds'][rule, :, j], rtol=0, atol=0, equal_nan=True)
                    before, after = (calls(score, old[refs['fold']]), calls(score, alternative[refs['fold']]))
                    np.testing.assert_array_equal(before, z['calls'][rule, :, j])
                    valid = np.isfinite(before) & np.isfinite(after)
                    difference = np.where(valid, after - before, 0)
                    assert (difference <= 0).all()
                    point_fpr = float((neg[valid] * after[valid]).sum() / neg[valid].sum()) if neg[valid].sum() else np.nan
                    level = point_fpr <= float(cfg['operating_points']['level_factor']) * target['per'][finding]['fcr_all']
                    coverage.append(dict(base, status='reproduced', n_calls_changed=int((difference != 0).sum()), n_thresholds_changed=int((old != alternative).sum()), level_before=z['radiologist_level'][j], level_after=float(level), credible=z['credible'][j], n_positive=int(((pos > 0) & valid).sum()), n_negative=int(((neg > 0) & valid).sum())))
                    for metric, count in [('sensitivity_difference', pos), ('false_positive_rate_difference', neg)]:
                        with np.errstate(divide='ignore', invalid='ignore'):
                            boot = weights @ (count * difference) / (weights @ (count * valid))
                        rows.append(dict(base, metric=metric, **metric_from_replicates(boot, int(valid.sum()), 'difference', f'All-score candidates {dataset} {reader} {finding}')))
        table, checked = (pd.DataFrame(rows), pd.DataFrame(coverage))
        _save(table, path)
        _save(checked, coverage_path)
        write_json_atomic(str(meta), dict(parameters=params, sha256=_signature(path), coverage_sha256=_signature(coverage_path)))
        append_status(status_path(cfg, 'threshold_candidates'), f'threshold candidates {dataset}: {len(table)} metric rows')
    _save(pd.concat([pd.read_csv(out / f'{d}.csv', low_memory=False, float_precision='round_trip') for d in SETS], ignore_index=True), out / 'summary.csv')
    _save(pd.concat([pd.read_csv(out / f'{d}_coverage.csv', low_memory=False, float_precision='round_trip') for d in SETS], ignore_index=True), out / 'coverage.csv')
