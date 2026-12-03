"""
reported/human_pairs.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import numpy as np
import pandas as pd
from reported.data import TableInput, export_values
fu = TableInput('.')
SUMMARY_ROWS = ('median_over_findings', 'summary', 'pooled')

def group_of(reader: str, developer: str) -> str:
    if reader.startswith('cxr__txrv'):
        return 'TorchXRayVision'
    if reader.startswith('cxr__chexzero'):
        return 'CheXzero'
    if reader.startswith('cxr__lb_'):
        return 'Leaderboard'
    if reader.startswith('cxr__head_'):
        return developer
    if reader.startswith('ct__'):
        return 'Head CT'
    if reader.startswith('path__'):
        return 'Pathology'
    raise ValueError(f'reader {reader} belongs to no group of Table 2')

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        self._load()

    def _load(self):
        s, m, c = (fu.table('statistics'), fu.table('metrics'), fu.table('context'))
        prim = (s.variant == 'primary') & (s.rule == 'spec')
        hh = s[prim & (s.pair_type == 'HH') & s.dataset.isin(fu.SETS)]
        self.per = hh[(hh.measure == 'log_odds_ratio_miss') & ~hh.finding.isin(SUMMARY_ROWS) & hh.finding.notna()].copy()
        assert len(self.per) == 49, len(self.per)
        med = hh[(hh.measure == 'median_log_odds_ratio_miss') & (hh.finding == 'median_over_findings') & (hh.subset == 'radiologist_level')].set_index('dataset')
        self.median = {d: float(med.loc[d, 'value']) for d in fu.SETS}
        for d in fu.SETS:
            assert abs(np.median(self.per[self.per.dataset == d].value) - self.median[d]) < 1e-09, d
        self.analyzed = set(zip(self.per.dataset, self.per.finding))
        mh = s[(s.variant == 'difficulty') & (s.measure == 'mantel_haenszel_log_odds_ratio_miss') & (s.pair_type == 'HH')]
        self.mh = mh.merge(self.per[['dataset', 'finding', 'value', 'p_fdr']], on=['dataset', 'finding'], suffixes=('_mh', '_all'))
        assert len(self.mh) == len(mh) == 17, (len(self.mh), len(mh))
        t = c[(c.kind == 'operating_target') & c.dataset.isin(fu.SETS)].copy()
        t['v'] = pd.to_numeric(t.value, errors='coerce')
        t['what'] = t.field.str.replace('_fold\\d$', '', regex=True)
        t = t[[k in self.analyzed for k in zip(t.dataset, t.finding)]]
        assert t.groupby(['dataset', 'finding', 'what']).size().eq(5).all()
        self.target = t.groupby(['dataset', 'finding', 'what']).v.mean().unstack().reset_index()
        assert len(self.target) == 49
        rd = c[c.kind == 'reader'].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
        rd = rd[(rd.role == 'reader') & rd.tag.isin(['cxr', 'ct', 'path'])]
        op = c[(c.kind == 'operating_point') & c.dataset.isin(fu.SETS) & c.reader.isin(rd.index) & c.field.isin(['credible', 'radiologist_level', 'auroc_calibration_mean'])].copy()
        op['v'] = pd.to_numeric(op.value, errors='coerce')
        pts = op.pivot_table(index=['dataset', 'reader', 'finding'], columns='field', values='v', aggfunc='first').reset_index()
        pts = pts[[k in self.analyzed for k in zip(pts.dataset, pts.finding)]].copy()
        pts['group'] = [group_of(r, rd.loc[r, 'developer']) for r in pts.reader]
        pts['level'] = (pts.credible == 1) & (pts.radiologist_level == 1)
        sens = m[(m.variant == 'primary') & (m.rule == 'spec') & (m.metric == 'sensitivity') & m.reader.isin(rd.index)][['dataset', 'reader', 'finding', 'mean']]
        self.points = pts.merge(sens.rename(columns={'mean': 'sensitivity'}), on=['dataset', 'reader', 'finding'], how='left')
        assert self.points.loc[self.points.credible == 1, 'sensitivity'].notna().all()
        pc = c[(c.kind == 'panel_coverage') & (c.field == 'readers')].set_index('dataset').value.astype(int)
        self.readers_with_findings = {d: self.points[self.points.dataset == d].reader.nunique() for d in fu.SETS}
        assert all((self.readers_with_findings[d] <= pc[d] for d in fu.SETS)), self.readers_with_findings

def main_human_pairs(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
