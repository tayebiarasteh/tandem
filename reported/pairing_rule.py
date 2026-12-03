"""
reported/pairing_rule.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import pandas as pd
from scipy.stats import spearmanr
from reported.data import TableInput, export_values
fu = TableInput('.')
E7_SETS = ['vindr_cxr', 'nih_4findings', 'nih_810', 'chexpert_test', 'cq500']
RULE_SETS = ['vindr_cxr', 'nih_810', 'chexpert_test']
CHOSEN_SETS = ['vindr_cxr', 'cq500']
FIT_SET = 'vindr_cxr'
PREDICTORS = [('lineage_class', 'Shared properties', '^'), ('mknn', 'Nearest-neighbor overlap', 's'), ('score_spearman', 'Score correlation', 'D')]
HH_PAIR = 'radiologists|radiologists'
PAIR_METRICS = ['pair_sensitivity_or', 'pair_fpr_or', 'pair_sensitivity_or_minus_radiologists', 'pair_fpr_or_minus_radiologists']
STAT_COLS = ['experiment', 'analysis', 'variant', 'modality', 'dataset', 'rule', 'case_set', 'finding', 'pair', 'pair_type', 'first', 'second', 'predictor', 'role', 'measure', 'value', 'n', 'p_fdr', 'source']
METRIC_COLS = ['experiment', 'analysis', 'variant', 'modality', 'dataset', 'rule', 'finding', 'pair', 'pair_type', 'first_reader', 'predictor', 'role', 'metric', 'unit', 'mean', 'std', 'ci_low', 'ci_high', 'mean_raw', 'ci_low_raw', 'ci_high_raw', 'n', 'n_replicates', 'n_findings', 'p_fdr', 'fdr_family', 'source']
_CACHE = {}

def read_rows(name, usecols, keep):
    parts = [ch[keep(ch)] for ch in pd.read_csv(fu.TABLES / f'tandem_{name}.csv', usecols=usecols, chunksize=1000000, low_memory=False)]
    return pd.concat(parts, ignore_index=True)

def load_tables():
    if _CACHE:
        return _CACHE
    rules = pd.read_csv(fu.TABLES / 'tandem_rules.csv', low_memory=False)
    chosen = rules[(rules.rule == 'chosen_pair') & rules.finding.notna()].copy()
    chosen['pair'] = ['|'.join(sorted((a, b))) for a, b in zip(chosen.reader, chosen.partner)]
    pairs = set(chosen.pair) | {HH_PAIR}

    def stat_keep(ch):
        e7 = ch.experiment == 'E7'
        units = (ch.experiment == 'E1') & (ch.analysis == 'dependence') & (ch.variant == 'primary') & (ch.rule == 'spec') & (ch.case_set == 'full') & (ch.dataset == FIT_SET) & (ch.measure == 'log_odds_ratio_miss') & ch.pair_type.isin(['AA-cross', 'AA-same'])
        return e7 | units

    def metric_keep(ch):
        e7 = (ch.experiment == 'E7') & (ch.metric == 'rule_gain_minus_random_partner')
        macro = ch.metric.astype(str).str.startswith('chosen_')
        per = (ch.experiment == 'E5') & (ch.analysis == 'double_reading') & (ch.variant == 'primary') & (ch.rule == 'spec') & ch.dataset.isin(CHOSEN_SETS) & ch.metric.isin(PAIR_METRICS) & ch.pair.isin(pairs)
        return e7 | macro | per
    _CACHE.update(rules=rules, chosen=chosen, stats=read_rows('statistics', STAT_COLS, stat_keep), metrics=read_rows('metrics', METRIC_COLS, metric_keep))
    return _CACHE

class Statistics:

    def __init__(self, table_directory):
        global fu
        fu = TableInput(table_directory)
        _CACHE.clear()
        self._load()

    def _load(self):
        t = load_tables()
        s, m, self.chosen = (t['stats'], t['metrics'], t['chosen'])
        rho = s[(s.experiment == 'E7') & (s.measure == 'spearman_rho')]
        assert len(rho) == len(E7_SETS) * len(PREDICTORS), len(rho)
        self.rho = rho.set_index(['dataset', 'predictor'])
        assert pd.isna(self.rho.loc[('cq500', 'mknn'), 'value']) and self.rho.value.notna().sum() == 14
        fit = self.rho.loc[FIT_SET].value
        assert fit.abs().idxmax() == 'mknn', fit
        pred = s[(s.experiment == 'E7') & (s.measure == 'mknn') & (s.modality == 'cxr')].copy()
        pred['key'] = [tuple(sorted((a, b))) for a, b in zip(pred['first'], pred['second'])]
        assert not pred.duplicated(['key', 'finding']).any()
        units = s[(s.experiment == 'E1') & (s.measure == 'log_odds_ratio_miss')].copy()
        units['key'] = [tuple(sorted((a, b))) for a, b in zip(units['first'], units['second'])]
        assert not units.duplicated(['key', 'finding']).any()
        j = units.merge(pred[['key', 'finding', 'value']].rename(columns={'value': 'overlap'}), on=['key', 'finding'], how='inner')
        self.units = j[j.overlap.notna()].copy()
        r = spearmanr(self.units.overlap, self.units.value).correlation
        assert len(self.units) == int(self.rho.loc[(FIT_SET, 'mknn'), 'n']) and abs(r - self.rho.loc[(FIT_SET, 'mknn'), 'value']) < 1e-09, (len(self.units), r)
        g = m[(m.experiment == 'E7') & (m.metric == 'rule_gain_minus_random_partner')]
        assert set(g.dataset) == set(RULE_SETS) and (g.predictor == 'mknn').all()
        self.pooled = g[g.first_reader == 'all'].set_index('dataset')
        assert len(self.pooled) == len(RULE_SETS)
        self.per_reader = g[g.first_reader != 'all'].copy()
        assert not self.per_reader.duplicated(['dataset', 'first_reader']).any()
        per = m[m.experiment == 'E5']
        rows = []
        for _, c in self.chosen.iterrows():
            for metric in PAIR_METRICS:
                for who, pair in (('ai', c.pair), ('annotators', HH_PAIR)):
                    if who == 'annotators' and metric.endswith('_minus_radiologists'):
                        continue
                    x = per[(per.dataset == c.dataset) & (per.finding == c.finding) & (per.pair == pair) & (per.metric == metric)]
                    assert len(x) == 1, (c.dataset, c.finding, pair, metric, len(x))
                    rows.append({'dataset': c.dataset, 'finding': c.finding, 'who': who, 'metric': metric, **x.iloc[0][['mean', 'mean_raw', 'ci_low_raw', 'ci_high_raw', 'n', 'p_fdr', 'pair_type']].to_dict()})
        self.pairs = pd.DataFrame(rows)
        assert (self.pairs[self.pairs.who == 'ai'].pair_type == 'AA-cross').all()
        macro = m[m.metric.astype(str).str.startswith('chosen_')].set_index(['dataset', 'metric'])
        self.macro = macro
        for d in CHOSEN_SETS:
            got = self.pairs[(self.pairs.dataset == d) & (self.pairs.who == 'ai') & (self.pairs.metric == 'pair_sensitivity_or')].mean_raw.mean()
            assert abs(got - macro.loc[(d, 'chosen_pair_sensitivity_or'), 'mean_raw']) < 1e-09, (d, got)
        self.findings = {d: list(self.chosen[self.chosen.dataset == d].finding) for d in CHOSEN_SETS}

def main_pairing_rule(table_directory, output_directory):
    values = Statistics(table_directory)
    return export_values(vars(values), output_directory)
