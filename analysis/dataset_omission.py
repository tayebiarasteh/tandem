"""
analysis/dataset_omission.py
Created on November 6, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.serde import read_config
from Inference.resume_utils import (MissingInput, append_status, single_shot_line,
                                    status_path, write_csv_atomic, write_json_atomic)
from Inference.stats_utils import bh_fdr

VERSION = 2
COLUMNS = ['rule', 'dataset', 'value', 'value_second', 'threshold', 'p_raw', 'p_fdr', 'passed']


def omission_tables(rules, omit_groups=()):
    selected = rules[rules.rule.isin(['R1', 'R2']) & rules.dataset.notna()]
    if selected.duplicated(['rule', 'dataset']).any():
        raise ValueError('Repeated dataset within a rule')
    r1 = selected[selected.rule.eq('R1')].set_index('dataset').sort_index()
    r2 = selected[selected.rule.eq('R2')].set_index('dataset').sort_index()
    if len(r1) < 2 or not r1.index.equals(r2.index):
        raise ValueError('R1 and R2 require the same complete dataset panel')
    for table, columns in ((r1, ['value', 'p_raw', 'p_fdr', 'threshold']),
                           (r2, ['value', 'value_second', 'threshold'])):
        if not np.isfinite(table[columns].to_numpy(float)).all():
            raise ValueError('A rule has missing or nonfinite inputs')
        if table.threshold.nunique() != 1:
            raise ValueError('The decision threshold differs between datasets')
    if not r1.p_raw.between(0, 1).all() or not 0 < float(r1.threshold.iloc[0]) < 1:
        raise ValueError('Invalid R1 probability or significance threshold')
    q_full = bh_fdr(r1.p_raw.to_numpy(float))
    if not np.allclose(q_full, r1.p_fdr, rtol=1e-12, atol=1e-14):
        raise ValueError('The full R1 family does not reproduce')
    for table, passed in ((r1, (r1.value > 0) & (q_full < r1.threshold)),
                          (r2, r2.value > r2.threshold)):
        if not np.array_equal(table.passed.astype(str).str.lower(), passed.astype(str).str.lower()):
            raise ValueError('The recorded rule decisions do not reproduce')
    groups = [tuple(group) for group in omit_groups]
    if len(groups) != len(set(groups)):
        raise ValueError('Repeated omission group')
    for group in groups:
        if len(group) < 2 or len(group) != len(set(group)) or not set(group) < set(r1.index):
            raise ValueError("An omission group must name distinct datasets and retain at least one dataset")
    summaries, details = [], []
    for omitted in [(), *((dataset,) for dataset in r1.index), *groups]:
        a = r1.drop(index=list(omitted))
        b = r2.loc[a.index]
        q = bh_fdr(a.p_raw.to_numpy(float))
        positive = a.value > 0
        significant = positive & (q < a.threshold)
        noninferior = b.value > b.threshold
        label = '|'.join(omitted) if omitted else 'none'
        summaries.append(dict(omitted_dataset=label, n_datasets=len(a),
                              r1_positive=int(positive.sum()), r1_significant=int(significant.sum()),
                              r2_noninferior=int(noninferior.sum()),
                              r1_significant_datasets='|'.join(a.index[significant]),
                              r2_noninferior_datasets='|'.join(b.index[noninferior])))
        for i, dataset in enumerate(a.index):
            details.append(dict(omitted_dataset=label, dataset=dataset,
                                r1_difference=float(a.loc[dataset, 'value']),
                                r1_p_raw=float(a.loc[dataset, 'p_raw']), r1_p_fdr=float(q[i]),
                                r1_alpha=float(a.loc[dataset, 'threshold']),
                                r1_positive=bool(positive.loc[dataset]),
                                r1_significant=bool(significant.loc[dataset]),
                                r2_difference=float(b.loc[dataset, 'value_second']),
                                r2_ci_low=float(b.loc[dataset, 'value']),
                                r2_margin=float(b.loc[dataset, 'threshold']),
                                r2_noninferior=bool(noninferior.loc[dataset])))
    return pd.DataFrame(summaries), pd.DataFrame(details)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inputs(cfg):
    path = Path(cfg['outputs']['final_tables_dir'])/'tandem_rules.csv'
    if not path.is_file():
        raise MissingInput(f'{path} does not exist yet')
    return [str(path)]


@single_shot_line('dataset_omission', _inputs, skip=False)
def main_dataset_omission(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    source = Path(_inputs(cfg)[0])
    out = source.parent.parent/'analysis_validation'/'dataset_omission'
    code = Path(__file__).parents[1]
    parameters = dict(version=VERSION, source_sha256=_digest(source),
                      code={p: _digest(code/p) for p in ('analysis/dataset_omission.py',
                            'Inference/stats_utils.py', 'Inference/resume_utils.py')})
    meta = out/'build.json'
    paths = {name: out/f'{name}.csv' for name in ('summary', 'details')}
    if meta.is_file():
        previous = json.loads(meta.read_text())
        if previous.get('parameters') == parameters and all(
                p.is_file() and previous.get('outputs', {}).get(name) == _digest(p)
                for name, p in paths.items()):
            return
    rules = pd.read_csv(source, usecols=COLUMNS, low_memory=False, float_precision='round_trip')
    summary, details = omission_tables(rules, omit_groups=[("nih_4findings", "nih_810")])
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (('summary', summary), ('details', details)):
        write_csv_atomic(table, str(paths[name]))
        actual = pd.read_csv(paths[name], low_memory=False, float_precision='round_trip')
        pd.testing.assert_frame_equal(actual, table, check_dtype=False)
    write_json_atomic(str(meta), dict(parameters=parameters,
                                     outputs={name: _digest(p) for name, p in paths.items()}))
    message = f'Dataset omissions: {len(summary)} panels and {len(details)} retained dataset rows'
    append_status(status_path(cfg, 'dataset_omission'), message)
