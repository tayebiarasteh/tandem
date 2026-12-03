"""
analysis/local_validation.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.dependence import rates
from analysis.operating_points import dataset_references
from analysis.pair_cells import aa_cells, ha_cells, pooled_hh_cells
from analysis.pairing_rule import PREDICTORS, correlation_rows
from analysis.robustness import difficulty_cells
from config.serde import read_config
from Inference.report_utils import add_fdr, metric_from_replicates
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path, write_csv_atomic, write_json_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, cluster_weights, log_odds_ratio, mantel_haenszel_log_or, positive_bootstrap_p, spearman, t_test_p
SETS = ('vindr_cxr', 'nih_4findings', 'nih_810', 'reflacx', 'chexpert_test', 'cq500', 'gleason2019')
VERSION = 3
STAT_COLS = ['experiment', 'analysis', 'variant', 'modality', 'dataset', 'rule', 'case_set', 'finding', 'subset', 'pair', 'pair_type', 'first', 'second', 'measure', 'value', 'p_raw', 'p_fdr', 'n', 'n_readers', 'jackknife_se', 'predictor', 'fdr_family', 'source']

def _signature(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def _save(table, path):
    write_csv_atomic(table, str(path))
    actual = pd.read_csv(path, low_memory=False)
    if list(actual.columns) != list(table.columns) or len(actual) != len(table):
        raise ValueError(f'Output validation failed: {path}')

def listing(directory, pattern):
    return sorted((p for p in Path(directory).glob(pattern) if '.tmp' not in p.name))

def stage_inputs(cfg, tables, datasets):
    root = Path(cfg['outputs']['final_tables_dir']).parent
    paths = [root / 'final_tables' / f'tandem_{name}.csv' for name in tables]
    for dataset in datasets:
        paths += listing(root / 'references' / dataset, '*.csv') + listing(root / 'operating_points' / dataset, '*.npz')
    return [str(p) for p in paths]

def require_tables(cfg, tables):
    for name in tables:
        path = Path(cfg['outputs']['final_tables_dir']) / f'tandem_{name}.csv'
        if not path.exists():
            raise MissingInput(f'{path} does not exist yet')

def _point(cells):
    return float(log_odds_ratio(*cells.sum(axis=0)[:4])[0])

def independence(cfg, stats):
    rows = []
    for dataset in SETS:
        refs = dataset_references(cfg, dataset)
        W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=np.float64)
        selected = stats[(stats.dataset == dataset) & (stats.variant == 'primary') & (stats.rule == 'spec') & (stats.pair_type == 'HH') & (stats.measure == 'log_odds_ratio_miss')]
        points, replicates = ([], [])
        for old in selected.itertuples():
            per = refs['per'][old.finding]
            cells = pooled_hh_cells(per['H'], refs['design'], per['label'])
            point = _point(cells)
            np.testing.assert_allclose(point, old.value, rtol=1e-12, atol=1e-12)
            reps = log_odds_ratio(*(W @ cells[:, :4]).T)[0]
            points.append(point)
            replicates.append(reps)
            rows.append(dict(dataset=dataset, finding=old.finding, analysis='unstratified', value=point, p_raw=positive_bootstrap_p(reps, point), p_row_permutation=np.nan, n_cases=int((cells.sum(axis=1) > 0).sum()), n_positive=int((cells[:, :4].sum(axis=1) > 0).sum()), ci_low=float(np.percentile(reps, 2.5)), ci_high=float(np.percentile(reps, 97.5))))
        p = float(np.median(points))
        b = np.median(np.stack(replicates), axis=0)
        rows.append(dict(dataset=dataset, finding='summary', analysis='summary', value=p, p_raw=positive_bootstrap_p(b, p), ci_low=float(np.percentile(b, 2.5)), ci_high=float(np.percentile(b, 97.5)), n_findings=len(points)))
        if dataset in ('nih_810', 'reflacx', 'chexpert_test'):
            for f in selected.finding:
                block = difficulty_cells(refs, f, {})['radiologists|radiologists', 'all']
                c, strata = (block['cells'], block['strata'])
                p = float(mantel_haenszel_log_or(c.sum(axis=0).reshape(strata, 4))[0])
                b = mantel_haenszel_log_or((W @ c).reshape(N_BOOT, strata, 4))[0]
                old = stats[(stats.dataset == dataset) & (stats.finding == f) & (stats.variant == 'difficulty') & (stats.pair_type == 'HH') & (stats.measure == 'mantel_haenszel_log_odds_ratio_miss')]
                assert len(old) == 1
                np.testing.assert_allclose(p, old.iloc[0].value, rtol=1e-12)
                rows.append(dict(dataset=dataset, finding=f, analysis='difficulty', value=p, p_raw=positive_bootstrap_p(b, p), p_row_permutation=np.nan, n_positive=int((c.sum(axis=1) > 0).sum()), ci_low=float(np.percentile(b, 2.5)), ci_high=float(np.percentile(b, 97.5))))
    return add_fdr(pd.DataFrame(rows), ['dataset', 'analysis'])

def correlations(stats):
    pred = stats[(stats.experiment == 'E7') & stats.measure.isin(PREDICTORS)].copy()
    pred['key'] = ['|'.join(sorted((a, b))) for a, b in zip(pred['first'], pred['second'])]
    pred = pred.pivot(index=['modality', 'key', 'finding'], columns='measure', values='value').reset_index()
    old = stats[(stats.experiment == 'E7') & (stats.measure == 'spearman_rho')]
    rows = []
    for dataset in old.dataset.unique():
        measured = stats[(stats.dataset == dataset) & (stats.variant == 'primary') & (stats.rule == 'spec') & (stats.case_set == 'full') & (stats.analysis == 'dependence') & (stats.measure == 'log_odds_ratio_miss') & stats.pair_type.isin(['AA-cross', 'AA-same'])].copy()
        assert not measured.duplicated(['first', 'second', 'finding']).any()
        measured['key'] = ['|'.join(sorted((a, b))) for a, b in zip(measured['first'], measured['second'])]
        measured = measured.rename(columns={'value': 'log_or'})
        t = measured.merge(pred, on=['modality', 'key', 'finding'], how='inner', validate='one_to_one')
        result = correlation_rows({'experiment': 'E7', 'dataset': dataset}, t)
        for r in result:
            previous = old[(old.dataset == dataset) & (old.predictor == r['predictor'])]
            assert len(previous) == 1
            previous = previous.iloc[0]
            np.testing.assert_allclose([r['value'], r['jackknife_se'], r['n']], [previous.value, previous.jackknife_se, previous.n], rtol=1e-10, equal_nan=True)
            r['p_iid'] = spearman(t[r['predictor']].to_numpy(float), t['log_or'].to_numpy(float))[1]
            r['df'] = r['n_readers'] - 1
            r['p_raw'] = t_test_p(r['value'], r['jackknife_se'], r['df'])
            rows.append(r)
    return add_fdr(pd.DataFrame(rows), ['predictor'])

def matched_cohorts(cfg, root, stats):
    rows = []
    for dataset in ('cq500', 'gleason2019'):
        refs = dataset_references(cfg, dataset)
        W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=np.float64)
        selected = stats[(stats.dataset == dataset) & (stats.variant == 'primary') & (stats.rule == 'spec') & (stats.measure == 'log_odds_ratio_miss') & stats.pair_type.isin(['HA', 'AA-cross', 'AA-same'])]
        calls = {}
        readers = sorted((set(selected['first']) | set(selected['second'])) - {'radiologists'})
        for reader in readers:
            with np.load(root / 'operating_points' / dataset / f'{reader}.npz', allow_pickle=True) as z:
                np.testing.assert_array_equal(z['case_ids'].astype(str), refs['case_ids'])
                k = list(z['rules'].astype(str)).index('spec')
                calls[reader] = {f: z['calls'][k, :, j].astype(float) for j, f in enumerate(z['findings'].astype(str))}
        for finding, g in selected.groupby('finding', sort=False):
            per = refs['per'][finding]
            hh = pooled_hh_cells(per['H'], refs['design'], per['label'])
            for old in g.itertuples():
                a = calls[old.first][finding]
                c = ha_cells(per['H'], a, refs['design'], per['label']) if old.pair_type == 'HA' else aa_cells(per['H'], a, calls[old.second][finding], refs['design'], per['label'])
                np.testing.assert_allclose(_point(c), old.value, rtol=1e-12)
                common = (hh.sum(axis=1) > 0) & (c.sum(axis=1) > 0)
                for cohort in ('available', 'common'):
                    h, ai = (hh, c) if cohort == 'available' else (hh * common[:, None], c * common[:, None])
                    hb, ab = (W @ h, W @ ai)
                    hp, ap = (rates(h.sum(axis=0), 0), rates(ai.sum(axis=0), 0))
                    hr, ar = (rates(hb, 0), rates(ab, 0))
                    metrics = [('pair_sensitivity_or', 'pair_sensitivity_or'), ('pair_fpr_or', 'pair_fpr_or')]
                    if old.pair_type == 'HA':
                        metrics += [('catch_by_first', 'catch_pooled')]
                    for am, hm in metrics:
                        point = float(ap[am] - hp[hm])
                        b = ar[am] - hr[hm]
                        rows.append(dict(dataset=dataset, finding=finding, pair=old.pair, pair_type=old.pair_type, cohort=cohort, metric=f'{am}_minus_HH', point=point, n_common=int(common.sum()), n_HH=int((h.sum(axis=1) > 0).sum()), n_AI=int((ai.sum(axis=1) > 0).sum()), **metric_from_replicates(b, int(common.sum()), 'difference', f'{dataset} {finding} {old.pair} {am}')))
    return pd.DataFrame(rows)

def generalist_independence(cfg, root, stats):
    rows = []
    medians = stats[(stats.experiment == 'E6') & (stats.variant == 'primary') & (stats.subset == 'all') & stats.dataset.str.startswith('qs_', na=False) & (stats.measure == 'median_log_odds_ratio_miss_over_pairs')]
    for dataset, targets in medians.groupby('dataset', sort=True):
        refs = dataset_references(cfg, dataset)
        W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED)
        per_pair = stats[(stats.dataset == dataset) & (stats.variant == 'primary') & (stats.rule == 'spec') & (stats.measure == 'log_odds_ratio_miss') & stats.pair_type.isin(['AA-cross', 'AA-same'])]
        calls = {}
        for rid in sorted(set(per_pair['first']) | set(per_pair['second'])):
            with np.load(root / 'operating_points' / dataset / f'{rid}.npz', allow_pickle=True) as z:
                np.testing.assert_array_equal(z['case_ids'].astype(str), refs['case_ids'])
                k = list(z['rules'].astype(str)).index('spec')
                calls[rid] = {f: z['calls'][k, :, j].astype(float) for j, f in enumerate(z['findings'].astype(str))}
        for target in targets.itertuples():
            per = refs['per'][target.finding]
            pairs = per_pair[(per_pair.finding == target.finding) & (per_pair.pair_type == target.pair_type)]
            point, boot = ([], [])
            for pair in pairs.itertuples():
                c = aa_cells(per['H'], calls[pair.first][target.finding], calls[pair.second][target.finding], refs['design'], per['label'])[:, :4]
                p = float(log_odds_ratio(*c.sum(axis=0))[0])
                np.testing.assert_allclose(p, pair.value, atol=1e-12)
                point.append(p)
                boot.append(log_odds_ratio(*(W @ c.astype(np.float32)).T)[0])
            p = float(np.median(point))
            np.testing.assert_allclose(p, target.value, atol=1e-12)
            b = np.median(np.stack(boot), axis=0)
            rows.append(dict(dataset=dataset, finding=target.finding, pair_type=target.pair_type, value=p, n_pairs=len(point), p_raw=positive_bootstrap_p(b, p), ci_low=float(np.percentile(b, 2.5)), ci_high=float(np.percentile(b, 97.5))))
    return add_fdr(pd.DataFrame(rows), ['dataset', 'pair_type'])

def _inputs(cfg):
    root = Path(cfg['outputs']['final_tables_dir']).parent
    paths = [root / 'final_tables' / 'tandem_statistics.csv', *sorted((p for p in (root / 'references').rglob('*.csv') if '.tmp' not in p.name))]
    for directory in [root / 'operating_points' / 'cq500', root / 'operating_points' / 'gleason2019', *sorted((root / 'operating_points').glob('qs_*'))]:
        paths += listing(directory, '*.npz')
    return [str(p) for p in paths]

@single_shot_line('local_validation', _inputs)
def main_local_validation(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    assert cfg['stats']['n_boot'] == N_BOOT and cfg['stats']['boot_seed'] == BOOT_SEED
    require_tables(cfg, ['statistics'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation'
    out.mkdir(parents=True, exist_ok=True)
    input_paths = [Path(p) for p in _inputs(cfg)]
    stats = pd.read_csv(input_paths[0], usecols=STAT_COLS, low_memory=False, encoding='utf-8', float_precision='round_trip')
    scientific = stats.drop(columns=['p_raw', 'p_fdr'])
    inputs = {str(p.relative_to(root)): _signature(p) for p in input_paths[1:]}
    inputs['statistics_estimates'] = hashlib.sha256(pd.util.hash_pandas_object(scientific, index=False).values.tobytes()).hexdigest()
    parameters = dict(version=VERSION, n_boot=N_BOOT, seed=BOOT_SEED, inputs=inputs, python=sys.version, packages={name: version(name) for name in ['numpy', 'pandas', 'scipy']}, designs=cfg['designs'], min_reads=cfg['dependence']['min_reads'], module_hash=_signature(Path(__file__)), dependencies={name: _signature(Path(__file__).parents[1] / name) for name in ['analysis/pair_cells.py', 'analysis/designs.py', 'analysis/operating_points.py', 'analysis/dependence.py', 'analysis/robustness.py', 'analysis/pairing_rule.py', 'Inference/stats_utils.py', 'Inference/report_utils.py']})
    for name, build in [('case_cluster_independence', lambda: independence(cfg, stats)), ('reader_jackknife_correlations', lambda: correlations(stats)), ('matched_cohorts', lambda: matched_cohorts(cfg, root, stats)), ('generalist_case_cluster', lambda: generalist_independence(cfg, root, stats))]:
        path, meta = (out / f'{name}.csv', out / f'{name}.json')
        if path.exists() and meta.exists():
            saved = json.loads(meta.read_text())
            if saved['parameters'] == parameters and saved['output_sha256'] == _signature(path):
                continue
        table = build()
        _save(table, path)
        write_json_atomic(str(meta), dict(parameters=parameters, rows=len(table), output_sha256=_signature(path)))
        append_status(status_path(cfg, 'local_validation'), f'local validation {name}: {len(table)} rows')
