"""
reported/after_ai.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import pandas as pd
from reported.data import TableInput, export_values
fu = TableInput('.')
R1 = 'catch_rate_radiologist_after_ai_minus_ai_other_developer_after_ai'
ORDERS = [('radiologist_after_ai', fu.HA, 'Annotator'), ('ai_other_developer_after_ai', fu.AI, 'AI reader of another lineage'), ('ai_same_developer_after_ai', fu.AI_SAME, 'AI reader of the same lineage')]
FURTHER = ['no_floor', 'no_overlap', 'panel_res512', 'vlm_subset', 'design_held_out_1', 'design_label__benchmark', 'panel_name_lineages', 'hedge_present', 'view_AP', 'view_PA']
METRIC_COLS = ['variant', 'dataset', 'rule', 'finding', 'subset', 'order', 'metric', 'mean', 'ci_low', 'ci_high', 'mean_raw', 'std_raw', 'ci_low_raw', 'ci_high_raw', 'n_findings', 'n_pairs', 'p_fdr']
SUMMARY_ROWS = ('median_over_findings', 'summary', 'pooled')

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        self._load()

    def _load(self):
        m = pd.read_csv(fu.TABLES / 'tandem_metrics.csv', low_memory=False, usecols=METRIC_COLS)
        rules = fu.table('rules')
        prim = (m.variant == 'primary') & (m.rule == 'spec') & (m.subset == 'radiologist_level') & m.dataset.isin(fu.SETS)
        cr = m[prim & (m.metric == 'median_catch_rate') & m.order.isin([o for o, _, _ in ORDERS])]
        summ = cr[cr.finding == 'median_over_findings']
        assert not summ.duplicated(['dataset', 'order']).any()
        self.cr_sum = {(r.dataset, r.order): r for r in summ.itertuples()}
        self.cr_find = cr[~cr.finding.isin(SUMMARY_ROWS) & cr.finding.notna()].copy()
        assert not self.cr_find.duplicated(['dataset', 'finding', 'order']).any()
        for (d, o), r in self.cr_sum.items():
            assert int(r.n_findings) == ((self.cr_find.dataset == d) & (self.cr_find.order == o)).sum(), (d, o)
        r1 = m[(m.metric == R1) & (m.subset == 'radiologist_level') & m.dataset.isin(fu.SETS)]
        assert set(r1.finding.dropna()) >= {'summary'}, set(r1.finding.dropna())
        self.r1_sum = r1[r1.finding == 'summary'].copy()
        assert not self.r1_sum.duplicated(['variant', 'dataset']).any()
        self.r1_find = r1[(r1.variant == 'primary') & (r1.finding != 'summary')].copy()
        assert not self.r1_find.duplicated(['dataset', 'finding']).any()
        variants = set(self.r1_sum.variant)
        assert variants == {'primary', 'sens'} | set(FURTHER), variants
        rr = rules[(rules.rule == 'R1') & rules.dataset.isin(fu.SETS)].set_index('dataset')
        assert len(rr) == len(fu.SETS)
        self.q = {d: float(rr.loc[d, 'p_fdr']) for d in fu.SETS}
        prim_sum = self.r1_sum[self.r1_sum.variant == 'primary'].set_index('dataset')
        for d in fu.SETS:
            assert abs(float(rr.loc[d, 'value']) - float(prim_sum.loc[d, 'mean_raw'])) < 1e-09, d

def main_after_ai(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
