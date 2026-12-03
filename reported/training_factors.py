"""
reported/training_factors.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import pandas as pd
from reported.data import TableInput, export_values
fu = TableInput('.')
FACTORS = [('same_data', 'Same training list'), ('overlapping_data', 'Overlapping lists'), ('disjoint_data', 'Patient-disjoint lists'), ('same_objective', 'Same objective'), ('same_report', 'Same use of reports'), ('same_init', 'Same initialization'), ('same_size', 'Same model size'), ('same_seed', 'Same seed'), ('same_recipe', 'Same training recipe')]
CHANGES = [('data', 'Different training list'), ('objective', 'Different objective'), ('report', 'Different report content'), ('size', 'Different model size'), ('seed', 'Different seed')]
ATTRIBUTES = ['data', 'init', 'backbone_impl', 'label_form', 'objective', 'recipe', 'report', 'size', 'seed']
E4_SETS = [('vindr_cxr', 'o', -0.19), ('nih_810', 's', 0.19)]
MODALITIES = [('cxr', 'Chest radiography'), ('mammo', 'Mammography'), ('fundus', 'Funduscopy'), ('derm', 'Dermoscopy'), ('histo', 'Histopathology'), ('ct', 'Computed tomography'), ('mri', 'Magnetic resonance imaging'), ('us', 'Ultrasound')]
EXTERNAL = {'aptos': 'fundus', 'breast': 'us', 'busi': 'us', 'camelyon17': 'histo', 'cbis_ddsm': 'mammo', 'chestxdet': 'cxr', 'cmmd': 'mammo', 'cq500': 'ct', 'ddi': 'derm', 'derm7pt': 'derm', 'fitzpatrick17k': 'derm', 'idrid': 'fundus', 'messidor2': 'fundus', 'padchest': 'cxr', 'padufes': 'derm', 'picai': 'mri', 'taix': 'cxr'}

def modality_of(dataset: str) -> str:
    if dataset.startswith('qs_ext_'):
        return EXTERNAL[dataset.split('__')[1]]
    return dataset[3:].split('__')[0]

def objective_group(attrs) -> str:
    if attrs['objective'] == 'supervised':
        return 'label_taix' if attrs['data'] == 'taix' else 'label'
    return attrs['objective']

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        self._load()

    def _load(self):
        s, c = (fu.table('statistics'), fu.table('context'))
        e4 = s[(s.experiment == 'E4') & (s.variant == 'primary')]
        coef = e4[e4.measure == 'ols_coefficient']
        self.pooled = coef[coef.finding == 'pooled'].set_index(['dataset', 'factor'])
        assert len(self.pooled) == 2 * len(FACTORS) and set(self.pooled.n_models.astype(int)) == {79}
        self.per_finding = coef[coef.finding != 'pooled'].copy()
        self.n_findings = {d: self.per_finding[self.per_finding.dataset == d].finding.nunique() for d, _, _ in E4_SETS}
        assert len(self.per_finding) == len(FACTORS) * sum(self.n_findings.values())
        pairs = e4[e4.measure == 'log_odds_ratio_miss']
        self.pair_median = pairs.groupby(['dataset', 'first', 'second']).value.median().reset_index(name='log_or')
        assert pairs.groupby(['dataset', 'first', 'second']).size().eq(pd.Series(self.n_findings).reindex(self.pair_median.dataset).to_numpy()).all()
        models = sorted(set(pairs['first']) | set(pairs['second']))
        rd = c[c.kind == 'reader'].pivot_table(index='reader', columns='field', values='value', aggfunc='first')
        self.attrs = rd.loc[models, ATTRIBUTES].astype(object).where(rd.loc[models, ATTRIBUTES].notna(), 'none')
        assert len(models) == 79 and len(self.pair_median) == 2 * 79 * 78 // 2
        differs = [[k for k in ATTRIBUTES if self.attrs.loc[a, k] != self.attrs.loc[b, k]] for a, b in zip(self.pair_median['first'], self.pair_median['second'])]
        self.pair_median['change'] = [d[0] if len(d) == 1 else None for d in differs]
        self.pair_median['group'] = [objective_group(self.attrs.loc[a]) for a in self.pair_median['first']]
        self.one_factor = self.pair_median[self.pair_median.change.isin([k for k, _ in CHANGES])].copy()
        self.seed_pairs = self.one_factor[self.one_factor.change == 'seed'].copy()
        assert all((objective_group(self.attrs.loc[a]) == objective_group(self.attrs.loc[b]) for a, b in zip(self.seed_pairs['first'], self.seed_pairs['second'])))
        qs = s.dataset.astype(str).str.startswith('qs_') & (s.variant == 'primary')
        con = s[qs & (s.measure == 'median_log_or_difference') & (s.contrast == 'AA-same_minus_AA-cross') & (s.finding == 'summary') & (s.subset == 'all')]
        self.contrast = con.set_index('dataset')[['value', 'p_fdr', 'n']].copy()
        self.contrast['modality'] = [modality_of(d) for d in self.contrast.index]
        assert self.contrast.index.is_unique and set(self.contrast.modality) == {k for k, _ in MODALITIES}
        lv = s[qs & (s.measure == 'median_log_odds_ratio_miss_over_pairs') & (s.subset == 'all') & s.dataset.isin(self.contrast.index)]
        self.level_rows = lv
        self.level = lv.groupby(['dataset', 'pair_type']).value.median().unstack()
        assert set(self.level.columns) == {'AA-same', 'AA-cross'} and self.level.notna().all().all() and (len(self.level) == len(self.contrast))
        self.n_question_sets = c[(c.kind == 'dataset') & c.dataset.astype(str).str.startswith('qs_')].dataset.nunique()

def main_training_factors(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
