"""
analysis/reported_summaries.py
Created on November 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from config.serde import read_config
from Inference.resume_utils import MissingInput, append_status, single_shot_line, status_path, write_csv_atomic, write_json_atomic

SETS = ('vindr_cxr', 'nih_4findings', 'nih_810', 'reflacx', 'chexpert_test', 'cq500', 'gleason2019')
TABLES = ('statistics', 'metrics', 'context', 'coverage')
VERSION = 1


def reader_flags(statistics, context):
    per = statistics[(statistics.variant == 'primary') & (statistics.rule == 'spec') &
                     (statistics.measure == 'log_odds_ratio_miss') & (statistics.pair_type == 'HH') &
                     statistics.dataset.isin(SETS) & statistics.finding.notna() &
                     ~statistics.finding.isin(['summary', 'median_over_findings', 'pooled'])].copy()
    if per.duplicated(['dataset', 'finding']).any():
        raise ValueError('Repeated human-pair finding')
    keys = set(zip(per.dataset, per.finding))
    readers = context[context.kind == 'reader'].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
    panel = readers[(readers.role == 'reader') & readers.tag.isin(['cxr', 'ct', 'path'])].index
    points = context[(context.kind == 'operating_point') & context.reader.isin(panel) &
                     context.field.isin(['credible', 'radiologist_level', 'auroc_calibration_mean'])].copy()
    points['numeric'] = pd.to_numeric(points.value, errors='raise')
    flags = points.pivot_table(index=['dataset', 'reader', 'finding'], columns='field', values='numeric', aggfunc='first').reset_index()
    flags = flags[[key in keys for key in zip(flags.dataset, flags.finding)]].copy()
    flags['level'] = (flags.credible == 1) & (flags.radiologist_level == 1)
    return per, flags


def finding_summary(statistics, context):
    per, flags = reader_flags(statistics, context)
    result = per[['dataset', 'finding', 'n_ref_positive_cases']].set_index(['dataset', 'finding'])
    counts = context[(context.kind == 'dataset_finding') & context.dataset.isin(SETS)].pivot_table(index=['dataset', 'finding'], columns='field', values='value', aggfunc='first')
    agreement = statistics[(statistics.variant == 'primary') & (statistics.rule == 'spec') &
                           (statistics.measure == 'kappa') & (statistics.pair_type == 'HH') & statistics.dataset.isin(SETS)].set_index(['dataset', 'finding']).value
    result['majority_positive'] = pd.to_numeric(counts.cases_majority).reindex(result.index)
    result['scott_pi'] = agreement.reindex(result.index)
    groups = flags.groupby(['dataset', 'finding']).agg(readers=('reader', 'size'), above_auroc_floor=('credible', 'sum'), radiologist_level=('level', 'sum'))
    return result.join(groups).reset_index()


def reader_level_summary(statistics, context):
    _, flags = reader_flags(statistics, context)
    return flags.groupby(['reader', 'dataset']).agg(median_calibration_auroc=('auroc_calibration_mean', 'median'), above_auroc_floor=('credible', 'sum'), radiologist_level=('level', 'sum')).reset_index()


def human_dependence_summary(statistics, context):
    per, _ = reader_flags(statistics, context)
    per['above_one'] = per.value > 0
    per['significantly_above_one'] = per.above_one & (per.p_fdr < .05)
    return per.groupby('dataset').agg(findings=('finding', 'size'), above_one=('above_one', 'sum'), significantly_above_one=('significantly_above_one', 'sum'), median_log_or=('value', 'median')).reset_index()


def sensitivity_summary(statistics, context, metrics):
    per, flags = reader_flags(statistics, context)
    sensitivity = metrics[(metrics.variant == 'primary') & (metrics.rule == 'spec') & (metrics.metric == 'sensitivity')]
    points = flags.merge(sensitivity[['dataset', 'reader', 'finding', 'mean_raw']], on=['dataset', 'reader', 'finding'], how='left', validate='one_to_one')
    target = context[(context.kind == 'operating_target') & context.dataset.isin(SETS)].copy()
    target['numeric'] = pd.to_numeric(target.value, errors='raise')
    target['what'] = target.field.str.replace(r'_fold\d$', '', regex=True)
    targets = target.groupby(['dataset', 'finding', 'what']).numeric.mean().unstack()
    rows = []
    for label, keep in [('auroc_filtered', points.credible == 1), ('radiologist_level', points.level)]:
        for dataset, group in points[keep].groupby('dataset'):
            if group.mean_raw.isna().any():
                raise ValueError(f'Missing sensitivity for {dataset}')
            findings = sorted(group.finding.unique())
            reference = targets.loc[[(dataset, finding) for finding in findings]]
            rows.append(dict(dataset=dataset, subset=label, n_readers=group.reader.nunique(), n_reader_findings=len(group), n_findings=len(findings), median_reader_finding_sensitivity=group.mean_raw.median(), median_finding_sensitivity=group.groupby('finding').mean_raw.median().median(), median_annotator_sensitivity=reference.target_sensitivity.median()))
    return pd.DataFrame(rows)


def fixed_reader_support(metrics, coverage):
    counts = coverage[(coverage.analysis == 'anchored_partners') & coverage.n_misses.notna()]
    base = metrics[(metrics.analysis == 'anchored_support') & (metrics.finding == 'summary') &
                   (metrics.metric == 'anchored_catch_rate_difference') & (metrics.minimum_misses == 1)]
    base = base[(base[['partner_aggregation', 'first_aggregation', 'finding_aggregation']] == 'median').all(axis=1)]
    rows = []
    for (dataset, panel, contrast), group in counts.groupby(['dataset', 'panel', 'contrast']):
        record = base[(base.dataset == dataset) & (base.panel == panel) & (base.contrast == contrast)]
        if len(record) != 1 or len(group) != int(record.iloc[0].n_first_readers):
            raise ValueError(f'Inconsistent first-reader support for {dataset}, {panel}, {contrast}')
        row = record.iloc[0]
        rows.append(dict(dataset=dataset, panel=panel, contrast=contrast, units=len(group), findings=int(row.n_findings), misses_min=group.n_misses.min(), misses_median=group.n_misses.median(), misses_max=group.n_misses.max(), finite_resamples=int(row.n_replicates)))
    return pd.DataFrame(rows)


def threshold_changes(metrics, coverage):
    counts = coverage[(coverage.analysis == 'threshold_candidates') & (coverage.status == 'reproduced')]
    estimates = metrics[metrics.analysis == 'threshold_candidates']
    rows = []
    for restricted in (False, True):
        for dataset in SETS:
            block = counts[counts.dataset == dataset]
            if restricted:
                block = block[(block.credible == 1) & (block.n_positive >= 30)]
            selected = estimates[estimates.dataset == dataset].merge(block[['reader', 'finding']], on=['reader', 'finding'], validate='many_to_one')
            row = dict(dataset=dataset, subset='auroc_and_positive_floor' if restricted else 'all', tested=len(block), thresholds_changed=int(block.n_thresholds_changed.sum()), calls_changed=int(block.n_calls_changed.sum()), levels_changed=int((block.level_before != block.level_after).sum()))
            for metric, key in [('sensitivity_difference', 'sensitivity_decrease'), ('false_positive_rate_difference', 'fpr_decrease')]:
                values = selected.loc[selected.metric == metric, 'mean_raw'].dropna()
                row[key] = np.nan if values.empty else -values.min()
            rows.append(row)
    return pd.DataFrame(rows)


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _read_filtered(path, columns, select):
    return pd.concat([frame.loc[select(frame)].copy() for frame in pd.read_csv(path, usecols=columns, chunksize=100000, low_memory=False, float_precision='round_trip')], ignore_index=True)


def reported_summaries(table_directory, output_directory):
    source, out = Path(table_directory), Path(output_directory)
    inputs = {name: source / f'tandem_{name}.csv' for name in TABLES}
    parameters = dict(version=VERSION, code_sha256=_digest(__file__), inputs={name: _digest(path) for name, path in inputs.items()})
    names = ('findings', 'reader_levels', 'human_dependence', 'sensitivity', 'fixed_reader_support', 'threshold_changes')
    complete = {}
    for name in names:
        meta, path = out / f'{name}.json', out / f'{name}.csv'
        previous = json.loads(meta.read_text()) if meta.is_file() else {}
        complete[name] = previous.get('parameters') == parameters and path.is_file() and previous.get('sha256') == _digest(path)
    if all(complete.values()):
        return {'skipped': True, 'files': [str(out / f'{name}.csv') for name in names]}
    s = _read_filtered(inputs['statistics'], ['variant', 'rule', 'dataset', 'finding', 'pair_type', 'measure', 'value', 'p_fdr', 'n_ref_positive_cases'], lambda x: x.dataset.isin(SETS) & (x.pair_type == 'HH') & (x.variant == 'primary') & (x.rule == 'spec'))
    columns = ['experiment', 'analysis', 'variant', 'rule', 'dataset', 'finding', 'reader', 'metric', 'mean_raw', 'panel', 'contrast', 'partner_aggregation', 'first_aggregation', 'finding_aggregation', 'minimum_misses', 'n_first_readers', 'n_findings', 'n_replicates']
    m = _read_filtered(inputs['metrics'], columns, lambda x: x.dataset.isin(SETS) & ((x.metric == 'sensitivity') | (x.experiment.isin(['E10', 'E11']) & x.analysis.isin(['threshold_candidates', 'anchored_support']))))
    c = pd.read_csv(inputs['context'], low_memory=False)
    coverage = pd.read_csv(inputs['coverage'], low_memory=False, float_precision='round_trip')
    builders = {'findings': lambda: finding_summary(s, c), 'reader_levels': lambda: reader_level_summary(s, c), 'human_dependence': lambda: human_dependence_summary(s, c), 'sensitivity': lambda: sensitivity_summary(s, c, m), 'fixed_reader_support': lambda: fixed_reader_support(m, coverage), 'threshold_changes': lambda: threshold_changes(m, coverage)}
    for name in tqdm(names, desc='Reported summaries', unit='table'):
        if complete[name]:
            continue
        values = builders[name]()
        path = out / f'{name}.csv'
        write_csv_atomic(values, str(path))
        actual = pd.read_csv(path, low_memory=False, float_precision='round_trip')
        pd.testing.assert_frame_equal(actual, values, check_dtype=False)
        write_json_atomic(str(out / f'{name}.json'), dict(parameters=parameters, rows=len(values), sha256=_digest(path)))
    return {'skipped': False, 'files': [str(out / f'{name}.csv') for name in names]}


def _inputs(cfg):
    paths = [Path(cfg['outputs']['final_tables_dir']) / f'tandem_{name}.csv' for name in TABLES]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise MissingInput(f'{missing[0]} does not exist yet')
    return [str(p) for p in paths]


@single_shot_line('reported_summaries', _inputs)
def main_reported_summaries(cfg_path):
    cfg = read_config(cfg_path)['Tandem']
    source = Path(cfg['outputs']['final_tables_dir'])
    result = reported_summaries(source, source.parent / 'analysis_validation' / 'reported_summaries')
    append_status(status_path(cfg, 'reported_summaries'), f"Reported summaries: {len(result['files'])} tables; skipped={result['skipped']}")
    return result
