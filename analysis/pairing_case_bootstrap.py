"""
analysis/pairing_case_bootstrap.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from analysis.local_validation import _save, _signature, listing, require_tables, stage_inputs
from analysis.operating_points import dataset_references
from analysis.pair_cells import aa_cells
from analysis.pairing_rule import predictor_order, rule_rows
from config.serde import read_config
from Inference.report_utils import add_fdr, metric_from_replicates
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, cluster_weights, log_odds_ratio, shift_reflect_p
VERSION = 1
PAIRING_SETS = ('vindr_cxr', 'nih_810', 'chexpert_test')
STAT_COLUMNS = ['experiment', 'analysis', 'variant', 'modality', 'dataset', 'rule', 'case_set', 'finding', 'first', 'second', 'pair_type', 'measure', 'value', 'predictor']
METRIC_COLUMNS = ['experiment', 'dataset', 'metric', 'first_reader', 'mean_raw', 'std_raw', 'ci_low_raw', 'ci_high_raw', 'p_fdr']

def gain_from_cells(cells, better=None):
    cells = np.asarray(cells, dtype=float)
    denominator = cells.sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        if better is None:
            return np.minimum(cells[..., 1], cells[..., 2]) / denominator
        return cells[..., 1 if better == 0 else 2] / denominator

def gain_summaries(dataset, units, differences, points, better_member):
    rows = []
    for reader, g in [('all', units)] + list(units.groupby('first_reader', sort=True)):
        indices = g.index.to_numpy()
        values = differences[indices]
        point = float(points[indices].mean())
        finding_indices = [x.index.to_numpy() for _, x in g.groupby('finding', sort=True)]
        sums = np.stack([differences[ix].sum(axis=0) for ix in finding_indices])
        counts = np.array([len(ix) for ix in finding_indices])
        rng = np.random.RandomState(BOOT_SEED)
        draws = rng.randint(0, len(counts), (N_BOOT, len(counts)))
        combined = sums[draws, np.arange(N_BOOT)[:, None]].sum(axis=1) / counts[draws].sum(axis=1)
        for mode, boot in [('case', values.mean(axis=0)), ('case_and_finding', combined)]:
            finite = boot[np.isfinite(boot)]
            p = shift_reflect_p(boot, point) if finite.size > 1 and np.std(finite) > 1e-15 else np.nan
            rows.append(dict(dataset=dataset, first_reader=reader, resampling=mode, better_member=better_member, metric='rule_gain_minus_random_partner', point_raw=point, n_findings=len(counts), p_raw=p, **metric_from_replicates(boot, len(g), 'difference', f'Pairing validation {dataset} {reader} {mode}')))
    return add_fdr(pd.DataFrame(rows), ['dataset', 'resampling', 'better_member'])

def pairing_gain_validation(cfg, root, dataset, stats, metrics):
    refs = dataset_references(cfg, dataset)
    W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=np.float64)
    correlations = stats[(stats.experiment == 'E7') & (stats.measure == 'spearman_rho')]
    predictor, sign = predictor_order(correlations, cfg['pairing_rule']['fit_dataset'])[0]
    selected = stats[(stats.experiment == 'E1') & (stats.analysis == 'dependence') & (stats.variant == 'primary') & (stats.dataset == dataset) & (stats.rule == 'spec') & (stats.case_set == 'full') & (stats.measure == 'log_odds_ratio_miss') & stats.pair_type.isin(['AA-cross', 'AA-same'])].copy()
    selected['key'] = ['|'.join(sorted((a, b))) for a, b in zip(selected['first'], selected['second'])]
    predictors = stats[(stats.experiment == 'E7') & (stats.modality == 'cxr') & (stats.measure == predictor)].copy()
    predictors['key'] = ['|'.join(sorted((a, b))) for a, b in zip(predictors['first'], predictors['second'])]
    assert not selected.duplicated(['key', 'finding']).any()
    assert not predictors.duplicated(['key', 'finding']).any()
    table = selected.merge(predictors[['key', 'finding', 'value']].rename(columns={'value': predictor}), on=['key', 'finding'], how='inner', validate='one_to_one')
    calls, levels = ({}, {})
    for reader in sorted(set(table['first']) | set(table['second'])):
        with np.load(root / 'operating_points' / dataset / f'{reader}.npz', allow_pickle=True) as z:
            np.testing.assert_array_equal(z['case_ids'].astype(str), refs['case_ids'])
            k = list(z['rules'].astype(str)).index('spec')
            calls[reader] = {f: z['calls'][k, :, j].astype(float) for j, f in enumerate(z['findings'].astype(str))}
            levels.update({(reader, f): bool(z['radiologist_level'][j] == 1) for j, f in enumerate(z['findings'].astype(str))})
    point, fixed, reselected = ([], [], [])
    for row in tqdm(table.itertuples(), total=len(table), desc=f'Pairing cases: {dataset}'):
        per = refs['per'][row.finding]
        c = aa_cells(per['H'], calls[row.first][row.finding], calls[row.second][row.finding], refs['design'], per['label'])[:, :4]
        full = c.sum(axis=0)
        np.testing.assert_allclose(float(log_odds_ratio(*full)[0]), row.value, rtol=1e-11, atol=1e-11)
        better = 0 if full[1] <= full[2] else 1
        positive = c.sum(axis=1) > 0
        boot = W[:, positive] @ c[positive].astype(float)
        point.append(float(gain_from_cells(full)))
        fixed.append(gain_from_cells(boot, better))
        reselected.append(gain_from_cells(boot))
    table['gain'] = point
    old = add_fdr(pd.DataFrame(rule_rows({'dataset': dataset}, table, predictor, sign, levels, N_BOOT, BOOT_SEED)), ['dataset'])
    expected = metrics[(metrics.dataset == dataset) & (metrics.experiment == 'E7') & (metrics.metric == 'rule_gain_minus_random_partner')].set_index('first_reader')
    old = old.set_index('first_reader').loc[expected.index]
    check_columns = ['mean_raw', 'std_raw', 'ci_low_raw', 'ci_high_raw', 'p_fdr']
    np.testing.assert_allclose(old[check_columns], expected[check_columns], rtol=1e-09, atol=1e-11, equal_nan=True)
    fixed, reselected = (np.stack(fixed), np.stack(reselected))
    units, differences, points = ([], {'fixed': [], 'reselected': []}, [])
    for reader in sorted(set(table['first']) | set(table['second'])):
        for finding, group in table[(table['first'] == reader) | (table['second'] == reader)].groupby('finding', sort=True):
            partners = np.where(group['first'] == reader, group['second'], group['first'])
            candidate = group[np.array([levels.get((p, finding), False) for p in partners]) & group[predictor].notna().to_numpy()]
            if len(candidate) < 2:
                continue
            chosen = (sign * candidate[predictor]).idxmin()
            indices = candidate.index.to_numpy()
            units.append(dict(first_reader=reader, finding=finding, chosen_pair=table.loc[chosen, 'key'], n_candidates=len(candidate)))
            points.append(float(table.loc[chosen, 'gain'] - candidate.gain.mean()))
            for name, boot in [('fixed', fixed), ('reselected', reselected)]:
                differences[name].append(boot[chosen] - boot[indices].mean(axis=0))
    units = pd.DataFrame(units)
    result = pd.concat([gain_summaries(dataset, units, np.stack(boot), np.asarray(points), name) for name, boot in differences.items()], ignore_index=True)
    result['predictor'], result['sign'] = (predictor, sign)
    result['n_cases'], result['n_clusters'] = (len(refs['case_ids']), len(set(refs['groups'])))
    return result

@single_shot_line('pairing_case_bootstrap', lambda cfg: stage_inputs(cfg, ['statistics', 'metrics'], PAIRING_SETS))
def main_pairing_case_bootstrap(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    assert cfg['stats']['n_boot'] == N_BOOT and cfg['stats']['boot_seed'] == BOOT_SEED
    require_tables(cfg, ['statistics', 'metrics'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation' / 'pairing_case_bootstrap'
    out.mkdir(parents=True, exist_ok=True)
    stat_path, metric_path = [root / 'final_tables' / f'tandem_{name}.csv' for name in ('statistics', 'metrics')]
    stats = pd.read_csv(stat_path, usecols=STAT_COLUMNS, low_memory=False, encoding='utf-8', float_precision='round_trip')
    metrics = pd.read_csv(metric_path, usecols=METRIC_COLUMNS, low_memory=False, encoding='utf-8', float_precision='round_trip')
    scientific = {'statistics': _signature(stat_path), 'metrics': _signature(metric_path)}
    modules = ['analysis/pairing_case_bootstrap.py', 'analysis/pair_cells.py', 'analysis/designs.py', 'analysis/pairing_rule.py', 'analysis/operating_points.py', 'Inference/stats_utils.py', 'Inference/report_utils.py']
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in modules}
    for dataset in PAIRING_SETS:
        inputs = listing(root / 'references' / dataset, '*.csv') + listing(root / 'operating_points' / dataset, '*.npz')
        parameters = dict(version=VERSION, n_boot=N_BOOT, seed=BOOT_SEED, dataset=dataset, designs=cfg['designs'], min_reads=cfg['dependence']['min_reads'], scientific=scientific, dependencies=dependencies, python=sys.version, packages={name: version(name) for name in ['numpy', 'pandas', 'scipy']}, inputs={str(p.relative_to(root)): _signature(p) for p in inputs})
        path, meta = (out / f'{dataset}.csv', out / f'{dataset}.json')
        if path.exists() and meta.exists():
            saved = json.loads(meta.read_text())
            if saved['parameters'] == parameters and saved['sha256'] == _signature(path):
                continue
        table = pairing_gain_validation(cfg, root, dataset, stats, metrics)
        _save(table, path)
        write_json_atomic(str(meta), dict(parameters=parameters, rows=len(table), sha256=_signature(path)))
        append_status(status_path(cfg, 'pairing_case_bootstrap'), f'pairing case bootstrap {dataset}: {len(table)} rows')
