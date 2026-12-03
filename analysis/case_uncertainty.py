"""
analysis/case_uncertainty.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from analysis.case_resampling import bootstrapped_pairs
from analysis.cause import FACTORS, fit, pair_factors
from analysis.local_validation import SETS, _save, _signature, require_tables, stage_inputs
from analysis.pairing_rule import PREDICTORS
from analysis.training_sensitivity import pooled_fit
from config.serde import read_config
from Inference.report_utils import add_fdr
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import shift_reflect_p, t_test_p
from readers_cxr.controlled import controlled_models
REPORT_FACTORS = (*FACTORS[:4], 'both_no_report', 'mixed_report', 'same_report_among_text', *FACTORS[5:])

def summary_parameters(table, boot, resample_hash, models=None):
    modules = ['analysis/case_uncertainty.py', 'analysis/cause.py', 'analysis/training_sensitivity.py', 'Inference/stats_utils.py', 'Inference/report_utils.py']
    return dict(version=1, resample_hash=resample_hash, table=hashlib.sha256(pd.util.hash_pandas_object(table, index=False).values.tobytes()).hexdigest(), boot=hashlib.sha256(np.ascontiguousarray(boot).tobytes()).hexdigest(), models=json.loads(json.dumps(models, sort_keys=True, default=str)), dependencies={name: _signature(Path(__file__).parents[1] / name) for name in modules})

def cached_summary(path, parameters):
    meta = path.with_suffix('.json')
    if path.exists() and meta.exists():
        record = json.loads(meta.read_text())
        if record['parameters'] == parameters and record['sha256'] == _signature(path):
            return pd.read_csv(path, low_memory=False, float_precision='round_trip')
    return None

def save_summary(table, path, parameters):
    _save(table, path)
    write_json_atomic(str(path.with_suffix('.json')), dict(parameters=parameters, sha256=_signature(path)))

def report_factors(a, b):
    old = pair_factors(a, b)
    no_a, no_b = (a['report'] == 'none', b['report'] == 'none')
    return np.r_[old[:4], no_a and no_b, no_a != no_b, not no_a and (not no_b) and (a['report'] == b['report']), old[5:]].astype(float)

def regression_rows(dataset, subset, specification, table, models, boot, resample_hash):
    names = FACTORS if specification == 'original' else REPORT_FACTORS
    function = pair_factors if specification == 'original' else report_factors
    members = list(zip(table['first'], table['second']))
    factors = np.stack([function(models[a], models[b]) for a, b in members])
    fixed = pd.get_dummies(table.finding, dtype=float).to_numpy()
    fitted = fit(table.value.to_numpy(float), factors, fixed, members)
    X = np.hstack([fixed, factors[:, fitted['kept']]])
    for reader in sorted({r for pair in members for r in pair}):
        keep = np.array([reader not in pair for pair in members])
        if np.linalg.matrix_rank(X[keep]) != X.shape[1]:
            raise ValueError(f'Rank loss: {dataset} {subset} {specification} deleting {reader}')
    coefficients = np.linalg.pinv(X) @ boot
    valid = np.isfinite(boot).all(axis=0)
    rows = []
    for j, factor in enumerate(names):
        value, se = (fitted['coef'][j], fitted['se'][j])
        base = dict(dataset=dataset, subset=subset, specification=specification, factor=factor, value=value, n_models=fitted['n_models'], n_pair_findings=len(table), n_findings=table.finding.nunique(), estimable=j in fitted['kept'], resample_hash=resample_hash)
        rows.append(dict(base, inference='model_jackknife', p_raw=t_test_p(value, se, fitted['n_models'] - 1), jackknife_se=se, df=fitted['n_models'] - 1, n_replicates=fitted['n_models']))
        b = coefficients[fixed.shape[1] + fitted['kept'].index(j), valid] if j in fitted['kept'] else np.array([])
        p = shift_reflect_p(b, value) if len(b) > 1 and np.std(b) > 1e-15 else np.nan
        rows.append(dict(base, inference='case_bootstrap', p_raw=p, n_replicates=len(b)))
    return rows

def training(cfg, root, stats, out):
    models = {m['id']: m for m in controlled_models(cfg)}
    results, coverage = ([], [])
    for dataset, block in stats[stats.experiment.eq('E4')].groupby('dataset', sort=True):
        pairs = block[block.measure.eq('log_odds_ratio_miss')].reset_index(drop=True)
        expected = block[block.measure.eq('ols_coefficient') & block.finding.eq('pooled')].set_index('factor').loc[list(FACTORS)]
        original = pooled_fit(pairs, models)
        np.testing.assert_allclose(original['coef'], expected.value, rtol=1e-09, atol=1e-11, equal_nan=True)
        np.testing.assert_allclose(original['se'], expected.jackknife_se, rtol=1e-08, atol=1e-10, equal_nan=True)
        boot, resample_hash = bootstrapped_pairs(cfg, root, dataset, pairs, out / 'pairs' / dataset)
        for subset in ['all', 'pretrained', 'first_recipe_pretrained']:
            keep = {rid for rid, m in models.items() if subset == 'all' or (m['init'] != 'random' and (subset == 'pretrained' or m['recipe'] == 'first_recipe'))}
            selected = pairs['first'].isin(keep) & pairs['second'].isin(keep)
            table = pairs[selected]
            path = out / f'{dataset}_{subset}.csv'
            parameters = summary_parameters(table, boot[selected], resample_hash, models)
            result = cached_summary(path, parameters)
            if result is None:
                rows = []
                for specification in ['original', 'report_states']:
                    rows += regression_rows(dataset, subset, specification, table, models, boot[selected], resample_hash)
                result = pd.DataFrame(rows)
                save_summary(result, path, parameters)
            results.append(result)
            unique = table[['first', 'second']].drop_duplicates()
            categories = []
            for a, b in unique.itertuples(index=False, name=None):
                x, y = (models[a]['report'], models[b]['report'])
                categories.append('both_no_report' if x == y == 'none' else 'mixed_report' if (x == 'none') != (y == 'none') else 'same_report_among_text' if x == y else 'different_report_among_text')
            for label, count in pd.Series(categories).value_counts().items():
                coverage.append(dict(dataset=dataset, subset=subset, category=label, n_pairs=count))
            append_status(status_path(cfg, 'case_uncertainty'), f'training case uncertainty {dataset} {subset}: {len(result)} rows')
        del boot
    _save(add_fdr(pd.concat(results, ignore_index=True), ['specification', 'inference', 'factor']), out / 'summary.csv')
    _save(pd.DataFrame(coverage), out / 'coverage.csv')

def predictors(cfg, root, stats, out):
    pred = stats[stats.experiment.eq('E7') & stats.measure.isin(PREDICTORS)].copy()
    pred['key'] = ['|'.join(sorted((a, b))) for a, b in zip(pred['first'], pred['second'])]
    pred = pred.pivot(index=['modality', 'key', 'finding'], columns='measure', values='value').reset_index()
    old = stats[stats.experiment.eq('E7') & stats.measure.eq('spearman_rho')]
    results = []
    for dataset in sorted(old.dataset.unique()):
        measured = stats[stats.dataset.eq(dataset) & stats.variant.eq('primary') & stats.rule.eq('spec') & stats.case_set.eq('full') & stats.analysis.eq('dependence') & stats.measure.eq('log_odds_ratio_miss') & stats.pair_type.isin(['AA-cross', 'AA-same'])].copy()
        measured['key'] = ['|'.join(sorted((a, b))) for a, b in zip(measured['first'], measured['second'])]
        table = measured.merge(pred, on=['modality', 'key', 'finding'], how='inner', validate='one_to_one').reset_index(drop=True)
        boot, resample_hash = bootstrapped_pairs(cfg, root, dataset, table, out / 'pairs' / dataset)
        path = out / f'{dataset}.csv'
        parameters = summary_parameters(table, boot, resample_hash)
        result = cached_summary(path, parameters)
        if result is not None:
            results.append(result)
            del boot
            continue
        rows = []
        for predictor in PREDICTORS:
            valid = np.isfinite(table[predictor]) & np.isfinite(table.value)
            X = rankdata(table.loc[valid, predictor].to_numpy(float))
            X -= X.mean()
            y = rankdata(table.loc[valid, 'value'].to_numpy(float))
            y -= y.mean()
            defined = len(X) > 1 and X @ X > 0 and (y @ y > 0)
            value = float(X @ y / np.sqrt(X @ X * (y @ y))) if defined else np.nan
            previous = old[old.dataset.eq(dataset) & old.predictor.eq(predictor)]
            assert len(previous) == 1
            np.testing.assert_allclose(value, previous.iloc[0].value, rtol=1e-10, atol=1e-12)
            if defined:
                ranked = rankdata(boot[valid], axis=0)
                ranked -= ranked.mean(axis=0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    b = X @ ranked / np.sqrt(X @ X * (ranked * ranked).sum(axis=0))
                del ranked
            else:
                b = np.full(boot.shape[1], np.nan)
            rows.append(dict(dataset=dataset, predictor=predictor, value=value, p_raw=shift_reflect_p(b, value), n_pair_findings=int(valid.sum()), n_replicates=int(np.isfinite(b).sum()), resample_hash=resample_hash, status='estimated' if defined else 'constant_or_insufficient_predictor'))
        result = pd.DataFrame(rows)
        save_summary(result, path, parameters)
        results.append(result)
        del boot
        append_status(status_path(cfg, 'case_uncertainty'), f'predictor case uncertainty {dataset}: {len(result)} rows')
    _save(add_fdr(pd.concat(results, ignore_index=True), ['predictor']), out / 'summary.csv')

@single_shot_line('case_uncertainty', lambda cfg: stage_inputs(cfg, ['statistics'], SETS))
def main_case_uncertainty(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    require_tables(cfg, ['statistics'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    columns = ['experiment', 'analysis', 'variant', 'modality', 'dataset', 'rule', 'case_set', 'finding', 'pair_type', 'measure', 'first', 'second', 'value', 'factor', 'predictor', 'jackknife_se']
    stats = pd.read_csv(root / 'final_tables/tandem_statistics.csv', usecols=columns, low_memory=False, float_precision='round_trip')
    for analysis, run in [('training', training), ('predictors', predictors)]:
        out = root / 'analysis_validation' / f'{analysis}_case_uncertainty'
        out.mkdir(parents=True, exist_ok=True)
        run(cfg, root, stats, out)
