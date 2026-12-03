"""
analysis/training_sensitivity.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.cause import FACTORS, fit, pair_factors
from analysis.local_validation import _save, _signature, require_tables, stage_inputs
from config.serde import read_config
from Inference.report_utils import add_fdr
from Inference.resume_utils import append_status, single_shot_line, status_path, write_json_atomic
from Inference.stats_utils import t_test_p
from readers_cxr.controlled import controlled_models
VERSION = 1
SUBSETS = ('pretrained', 'first_recipe_pretrained')

def pooled_fit(table, models):
    members = list(zip(table['first'], table['second']))
    factors = np.stack([pair_factors(models[a], models[b]) for a, b in members])
    fixed = pd.get_dummies(table.finding, dtype=float).to_numpy()
    fitted = fit(table.value.to_numpy(float), factors, fixed, members)
    design = np.hstack([fixed, factors[:, fitted['kept']]])
    for reader in sorted({x for pair in members for x in pair}):
        keep = np.array([reader not in pair for pair in members])
        if np.linalg.matrix_rank(design[keep]) != design.shape[1]:
            raise ValueError(f'Rank loss after deleting {reader}')
    return fitted

@single_shot_line('training_sensitivity', lambda cfg: stage_inputs(cfg, ['statistics'], []))
def main_training_sensitivity(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    require_tables(cfg, ['statistics'])
    root = Path(cfg['outputs']['final_tables_dir']).parent
    out = root / 'analysis_validation' / 'training_sensitivity'
    out.mkdir(parents=True, exist_ok=True)
    path = root / 'final_tables' / 'tandem_statistics.csv'
    columns = ['experiment', 'dataset', 'finding', 'measure', 'first', 'second', 'value', 'factor', 'p_raw', 'jackknife_se']
    stats = pd.read_csv(path, usecols=columns, low_memory=False, encoding='utf-8', float_precision='round_trip')
    stats = stats[stats.experiment == 'E4']
    models = {m['id']: m for m in controlled_models(cfg)}
    metadata = json.loads(json.dumps({name: {k: v for k, v in m.items() if k not in ('checkpoint', 'encoder')} for name, m in models.items()}, sort_keys=True, default=str))
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in ['analysis/training_sensitivity.py', 'analysis/cause.py', 'readers_cxr/controlled.py', 'Inference/stats_utils.py']}
    results = []
    for dataset, block in stats.groupby('dataset', sort=True):
        pairs = block[block.measure == 'log_odds_ratio_miss']
        expected = block[(block.measure == 'ols_coefficient') & (block.finding == 'pooled')].set_index('factor').loc[list(FACTORS)]
        original = pooled_fit(pairs, models)
        np.testing.assert_allclose(original['coef'], expected.value, rtol=1e-09, atol=1e-11, equal_nan=True)
        np.testing.assert_allclose(original['se'], expected.jackknife_se, rtol=1e-08, atol=1e-10, equal_nan=True)
        for subset in SUBSETS:
            keep = {name for name, model in models.items() if model['init'] != 'random' and (subset == 'pretrained' or model['recipe'] == 'first_recipe')}
            selected = pairs[pairs['first'].isin(keep) & pairs['second'].isin(keep)]
            scientific = pd.util.hash_pandas_object(selected, index=False).values.tobytes()
            import hashlib
            parameters = dict(version=VERSION, dataset=dataset, subset=subset, dependencies=dependencies, models=metadata, inputs=hashlib.sha256(scientific).hexdigest())
            target, meta = (out / f'{dataset}_{subset}.csv', out / f'{dataset}_{subset}.json')
            if target.exists() and meta.exists():
                saved = json.loads(meta.read_text())
                if saved['parameters'] == parameters and saved['sha256'] == _signature(target):
                    results.append(pd.read_csv(target, low_memory=False, float_precision='round_trip'))
                    continue
            fitted = pooled_fit(selected, models)
            rows = []
            for j, factor in enumerate(FACTORS):
                value, se = (fitted['coef'][j], fitted['se'][j])
                rows.append(dict(dataset=dataset, subset=subset, factor=factor, value=value, jackknife_se=se, p_raw=t_test_p(value, se, fitted['n_models'] - 1), df=fitted['n_models'] - 1, n_models=fitted['n_models'], n_pair_findings=len(selected), n_findings=selected.finding.nunique(), estimable=j in fitted['kept']))
            table = pd.DataFrame(rows)
            _save(table, target)
            write_json_atomic(str(meta), dict(parameters=parameters, rows=len(table), sha256=_signature(target)))
            append_status(status_path(cfg, 'training_sensitivity'), f"training sensitivity {dataset} {subset}: {fitted['n_models']} models")
            results.append(table)
    combined = add_fdr(pd.concat(results, ignore_index=True), ['factor'])
    _save(combined, out / 'summary.csv')
