"""
reported/further_analyses.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import pandas as pd
from reported.data import TableInput, export_values
fu = TableInput('.')
TYPES = [('HH', fu.ANNOTATOR), ('HA', fu.HA), ('AA-cross', fu.AI), ('AA-same', fu.AI_SAME)]
FURTHER = [('sens', 'sens'), ('no_floor', 'spec'), ('no_overlap', 'spec'), ('panel_res512', 'spec'), ('vlm_subset', 'spec'), ('design_held_out_1', 'spec'), ('design_label__benchmark', 'spec'), ('panel_name_lineages', 'spec'), ('hedge_present', 'spec'), ('view_PA', 'spec'), ('view_AP', 'spec'), ('difficulty', 'spec'), ('box_size', 'spec')]
GROUP_FURTHER = [('sens', 'sens'), ('no_floor', 'spec'), ('panel_name_lineages', 'spec')]
STAT_COLS = ['experiment', 'variant', 'dataset', 'rule', 'finding', 'subset', 'pair', 'pair_type', 'radiologist_level', 'group_size', 'contrast', 'box_size', 'measure', 'value', 'p_fdr']
METRIC_COLS = ['experiment', 'variant', 'dataset', 'rule', 'finding', 'pair', 'pair_type', 'radiologist_level', 'metric', 'mean_raw']

def same_value(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-12

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        self._load()

    def _load(self):
        s = pd.read_csv(fu.TABLES / 'tandem_statistics.csv', usecols=STAT_COLS, low_memory=False)
        s = s[s.dataset.isin(fu.SETS)]
        con = s[(s.measure == 'median_log_or_difference') & (s.finding == 'summary') & (s.subset == 'radiologist_level')]
        self.con_primary = con[(con.variant == 'primary') & (con.rule == 'spec')].set_index(['contrast', 'dataset'])[['value', 'p_fdr']]
        keep = {k for k in FURTHER}
        fur = con[[(v, r) in keep for v, r in zip(con.variant, con.rule)]].copy()
        fur['repeat'] = [same_value(r.value, self.con_primary.loc[(r.contrast, r.dataset), 'value']) and same_value(r.p_fdr, self.con_primary.loc[(r.contrast, r.dataset), 'p_fdr']) for _, r in fur.iterrows()]
        self.repeats = {c: int(g.repeat.sum()) for c, g in fur.groupby('contrast')}
        self.con_further = fur[~fur.repeat]
        gr = s[(s.measure == 'median_log_systemic_failure_ratio_difference') & (s.finding == 'summary')].copy()
        gr['size'] = gr.group_size.astype(int)
        self.group_primary = gr[(gr.variant == 'primary') & (gr.rule == 'spec')].set_index(['dataset', 'size'])[['value', 'p_fdr']]
        gf = gr[[(v, r) in set(GROUP_FURTHER) for v, r in zip(gr.variant, gr.rule)]].copy()
        gf['repeat'] = [same_value(r.value, self.group_primary.loc[(r.dataset, r['size']), 'value']) for _, r in gf.iterrows()]
        self.group_repeats = int(gf.repeat.sum())
        self.group_further = gf[~gf.repeat]
        self.sizes = {d: sorted(self.group_primary.loc[d].index) if d in self.group_primary.index.get_level_values(0) else [] for d in fu.SETS}
        fc = s[(s.variant == 'primary') & (s.rule == 'spec') & (s.measure == 'log_odds_ratio_false_call') & s.pair_type.isin([t for t, _ in TYPES])]
        fc = fc[(fc.pair_type == 'HH') | (fc.radiologist_level.astype(str) == 'True')]
        self.false_calls = self._per_finding(fc, 'value')
        m = pd.read_csv(fu.TABLES / 'tandem_metrics.csv', usecols=METRIC_COLS, low_memory=False)
        m = m[(m.experiment == 'E5') & (m.variant == 'primary') & (m.rule == 'spec') & m.dataset.isin(fu.SETS) & (m.radiologist_level.astype(str) == 'True')]
        self.sens_diff = self._per_finding(m[m.metric == 'pair_sensitivity_or_minus_radiologists'], 'mean_raw')
        self.fpr_diff = self._per_finding(m[m.metric == 'pair_fpr_or_minus_radiologists'], 'mean_raw')

    @staticmethod
    def _per_finding(df, col):
        g = df.groupby(['dataset', 'pair_type', 'finding'])[col]
        out = pd.DataFrame({'value': g.median(), 'n': g.size()}).reset_index()
        return out[(out.n >= 2) | (out.pair_type == 'HH')]

def main_further_analyses(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
