"""
reported/after_annotator.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import numpy as np
import pandas as pd
from reported.data import TableInput, export_values
fu = TableInput('.')
R2 = 'catch_rate_ai_after_radiologist_minus_radiologist_after_radiologist'
METRIC_COLS = ['experiment', 'variant', 'dataset', 'rule', 'finding', 'subset', 'pair', 'pair_type', 'first', 'second', 'radiologist_level', 'order', 'metric', 'mean', 'std', 'ci_low', 'ci_high', 'mean_raw', 'std_raw', 'ci_low_raw', 'ci_high_raw', 'n_findings', 'n_pairs', 'p_fdr']

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        self._load()

    def _load(self):
        m = pd.read_csv(fu.TABLES / 'tandem_metrics.csv', usecols=METRIC_COLS, low_memory=False)
        m = m[m.dataset.isin(fu.SETS)]
        rules = pd.read_csv(fu.TABLES / 'tandem_rules.csv', low_memory=False)
        r2 = rules[(rules.rule == 'R2') & rules.dataset.notna()].set_index('dataset')
        assert r2.threshold.nunique() == 1, r2.threshold.unique()
        self.margin = float(r2.threshold.iloc[0])
        e5 = m[(m.experiment == 'E5') & (m.variant == 'primary') & (m.rule == 'spec')]
        ha = e5[(e5.pair_type == 'HA') & (e5.metric == 'catch_by_first') & (e5.radiologist_level.astype(str) == 'True')].copy()
        assert (ha.second == 'radiologists').all() and (ha['first'] != 'radiologists').all()
        hh = e5[(e5.pair_type == 'HH') & (e5.metric == 'catch_pooled')]
        assert (hh.pair == 'radiologists|radiologists').all()
        hh = hh.set_index(['dataset', 'finding']).mean_raw
        ha['annotator'] = [hh[d, f] for d, f in zip(ha.dataset, ha.finding)]
        ha['difference'] = ha.mean_raw - ha.annotator
        self.single = ha
        assert len(ha) == 398, len(ha)
        cr = m[(m.metric == 'median_catch_rate') & (m.variant == 'primary') & (m.rule == 'spec') & (m.subset == 'radiologist_level') & (m.finding != 'median_over_findings')].set_index(['dataset', 'order', 'finding']).mean_raw
        per = m[(m.metric == R2) & (m.variant == 'primary') & (m.subset == 'radiologist_level') & (m.finding != 'summary')].copy()
        per['ai'] = [cr[d, 'ai_after_radiologist', f] for d, f in zip(per.dataset, per.finding)]
        per['annotator'] = [cr[d, 'radiologist_after_radiologist', f] for d, f in zip(per.dataset, per.finding)]
        assert np.allclose(per.mean_raw, per.ai - per.annotator, atol=1e-12)
        assert np.allclose(per.annotator, [hh[d, f] for d, f in zip(per.dataset, per.finding)], atol=1e-12)
        self.per = per
        assert len(per) == 32, len(per)
        assert set(zip(per.dataset, per.finding)) == set(zip(ha.dataset, ha.finding))
        summ = m[(m.metric == R2) & (m.finding == 'summary')]
        self.summary = {}
        for key, variant, subset in [('spec', 'primary', 'radiologist_level'), ('all', 'primary', 'all'), ('sens', 'sens', 'radiologist_level')]:
            t = summ[(summ.variant == variant) & (summ.subset == subset)].set_index('dataset')
            assert sorted(t.index) == sorted(fu.SETS), (key, sorted(t.index))
            self.summary[key] = t.loc[fu.SETS]
        passed = r2.passed.astype(str) == 'True'
        assert sorted(r2.index[passed]) == sorted(self.summary['spec'].index[self.summary['spec'].ci_low_raw > self.margin])
        e8 = m[(m.experiment == 'E8') & (m.variant == 'sens') & (m.rule == 'sens') & (m.pair_type == 'HA') & (m.radiologist_level.astype(str) == 'True') & m.metric.isin(['false_call_rate_first', 'false_call_rate_second'])]
        fc = e8.pivot_table(index=['dataset', 'finding', 'pair', 'first'], columns='metric', values='mean_raw', aggfunc='first').reset_index()
        assert (fc.false_call_rate_second > 0).all()
        fc['ratio'] = fc.false_call_rate_first / fc.false_call_rate_second
        assert set(zip(fc.dataset, fc.finding, fc.pair)) == set(zip(ha.dataset, ha.finding, ha.pair))
        self.false_calls = fc

def main_after_annotator(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
