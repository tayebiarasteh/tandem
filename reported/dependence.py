"""
reported/dependence.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import numpy as np
import pandas as pd
from reported.data import TableInput, export_values
fu = TableInput('.')
SUMMARY_ROWS = ('median_over_findings', 'summary', 'pooled')
TYPES = [('HH', fu.ANNOTATOR), ('HA', fu.HA), ('AA-cross', fu.AI), ('AA-same', fu.AI_SAME)]
STAT_COLS = ['experiment', 'variant', 'dataset', 'rule', 'finding', 'subset', 'pair', 'pair_type', 'group_size', 'contrast', 'measure', 'value', 'p_fdr', 'n_pairs']
METRIC_COLS = ['experiment', 'variant', 'dataset', 'rule', 'finding', 'group_kind', 'group_size', 'metric', 'mean_raw']

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        self._load()

    def _load(self):
        s = pd.read_csv(fu.TABLES / 'tandem_statistics.csv', usecols=STAT_COLS, low_memory=False)
        s = s[s.dataset.isin(fu.SETS) & (s.variant == 'primary') & (s.rule == 'spec')]
        rl = s.subset == 'radiologist_level'
        hh = s[(s.pair_type == 'HH') & (s.measure == 'log_odds_ratio_miss') & ~s.finding.isin(SUMMARY_ROWS) & s.finding.notna()]
        self.hh = hh.set_index(['dataset', 'finding'])[['value', 'p_fdr']]
        assert len(self.hh) == 49, len(self.hh)
        hh_med = s[(s.pair_type == 'HH') & (s.measure == 'median_log_odds_ratio_miss') & (s.finding == 'median_over_findings') & rl].set_index('dataset')
        op = s[(s.measure == 'median_log_odds_ratio_miss_over_pairs') & rl & s.pair.isna()]
        self.over = op.set_index(['dataset', 'pair_type', 'finding'])[['value', 'p_fdr', 'n_pairs']]
        assert (self.over.n_pairs >= 2).all()
        self.type_value, self.type_n = ({}, {})
        for d in fu.SETS:
            self.type_value[d, 'HH'] = float(hh_med.loc[d, 'value'])
            self.type_n[d, 'HH'] = int((self.hh.index.get_level_values(0) == d).sum())
            assert abs(np.median(self.hh.loc[d].value) - self.type_value[d, 'HH']) < 1e-09, d
            for t, _ in TYPES[1:]:
                g = op[(op.dataset == d) & (op.pair_type == t)]
                if len(g):
                    self.type_value[d, t] = float(np.median(g.value))
                    self.type_n[d, t] = len(g)
        con = s[(s.measure == 'median_log_or_difference') & rl]
        self.con = con.set_index(['contrast', 'dataset', 'finding'])[['value', 'p_fdr']].sort_index()
        gr = s[s.measure == 'median_log_systemic_failure_ratio_difference'].copy()
        gr['size'] = gr.group_size.astype(int)
        self.ratio_finding = gr[gr.finding != 'summary'].set_index(['dataset', 'size', 'finding'])[['value', 'p_fdr']].sort_index()
        self.ratio = gr[gr.finding == 'summary'].set_index(['dataset', 'size'])[['value', 'p_fdr']].sort_index()
        rules = pd.read_csv(fu.TABLES / 'tandem_rules.csv', low_memory=False)
        self.r3 = rules[(rules.rule == 'R3') & rules.dataset.notna()].set_index('dataset')
        self.r3 = self.r3[self.r3.value.notna()]
        for d in self.r3.index:
            assert abs(float(self.ratio.loc[(d, 3), 'value']) - float(self.r3.loc[d, 'value'])) < 1e-09, d
            self.ratio.loc[(d, 3), 'p_fdr'] = float(self.r3.loc[d, 'p_fdr'])
        m = pd.read_csv(fu.TABLES / 'tandem_metrics.csv', usecols=METRIC_COLS, low_memory=False)
        e9 = m[(m.experiment == 'E9') & (m.variant == 'primary') & (m.rule == 'spec') & m.dataset.isin(fu.SETS) & m.metric.isin(['median_systemic_failure_share', 'median_independence_share'])].copy()
        e9['size'] = e9.group_size.astype(int)
        w = e9.pivot_table(index=['dataset', 'size', 'finding'], columns=['metric', 'group_kind'], values='mean_raw', aggfunc='first')
        self.e9 = w.dropna().sort_index()
        assert sorted(self.e9.index) == sorted(self.ratio_finding.index), 'groups of both types and ratio contrasts cover different findings'
        self.sizes = {d: sorted(self.e9.loc[d].index.get_level_values(0).unique()) if d in self.e9.index.get_level_values(0) else [] for d in fu.SETS}

def main_dependence(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
