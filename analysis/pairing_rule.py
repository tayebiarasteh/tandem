"""
analysis/pairing_rule.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from itertools import combinations
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from analysis.operating_points import dataset_references
from analysis.pairs import ai_calls, finding_path, load_finding, primary_rule
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.references import read_reference, table_path
from encoders.cache_utils import embedding_cache_path, load_embedding_cache
from Inference.report_utils import add_fdr, metric_from_replicates, stat_row
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_csv_atomic
from Inference.stats_utils import jackknife_se, shift_reflect_p, spearman, t_test_p
PROJECT = 'Tandem'
VERSION = 4
PREDICTORS = ('lineage_class', 'mknn', 'score_spearman')

def knn_graph(X: np.ndarray, k: int) -> np.ndarray:
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    sims = X @ X.T
    np.fill_diagonal(sims, -np.inf)
    return np.argpartition(-sims, kth=k, axis=1)[:, :k]

def mknn(nn_a: np.ndarray, nn_b: np.ndarray) -> float:
    k = nn_a.shape[1]
    return float(np.mean([len(set(a) & set(b)) for a, b in zip(nn_a, nn_b)]) / k)

def lineage_class(a: Dict, b: Dict) -> Tuple[float, str]:
    parts, value = (['lineage'], float(a['lineage'] == b['lineage']))
    if a.get('training_data') and b.get('training_data'):
        parts.append('training_data')
        value += float(bool(set(a['training_data']) & set(b['training_data'])))
    if a.get('objective') and b.get('objective'):
        parts.append('objective')
        value += float(a['objective'] == b['objective'])
    return (value, '+'.join(parts))

def reader_features(cfg: Dict, reader: Dict, dataset: str, case_ids: List[str], score_path: Callable[[Dict, str, str], str]) -> Optional[np.ndarray]:
    if reader['family'] == 'head' and reader.get('encoder'):
        try:
            emb, _, cases = load_embedding_cache(cfg, reader['encoder'], dataset)
        except MissingInput:
            return None
    else:
        path = score_path(cfg, reader['id'], dataset)
        if not os.path.exists(path):
            return None
        with np.load(path, allow_pickle=True) as z:
            if 'features' not in z.files:
                return None
            emb, cases = (z['features'], z['case_ids'].astype(str))
    pos = {c: i for i, c in enumerate(cases)}
    return np.asarray(emb[[pos[c] for c in case_ids]], dtype=np.float64)

def _pair_key(a: str, b: str) -> Tuple[str, str]:
    return tuple(sorted((a, b)))

def _ids(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=True) as z:
        return (z['case_ids'] if 'case_ids' in z.files else z['volume_ids']).astype(str)

def unlabeled_cases(cfg: Dict, spec: Dict, paths: List[str]) -> List[str]:
    if spec.get('column'):
        cases = read_reference(cfg, spec['dataset'], 'cases')
        return cases.loc[cases[spec['column']] == 1, 'case_id'].astype(str).tolist()
    if not paths:
        return []
    common = set(_ids(paths[0]))
    for p in paths[1:]:
        common &= set(_ids(p))
    return [c for c in _ids(paths[0]) if c in common]

def floor_undetected(s: np.ndarray) -> np.ndarray:
    s = np.array(s, dtype=np.float64)
    for j in range(s.shape[1]):
        col, finite = (s[:, j], np.isfinite(s[:, j]))
        if finite.any():
            col[np.isneginf(col)] = col[finite].min() - 1.0
    return s

def predictors(cfg: Dict, modality: str, readers: List[Dict], scores: Callable, score_path: Callable) -> Tuple[pd.DataFrame, Dict]:
    spec = cfg['pairing_rule']['unlabeled'][modality]
    dataset = spec['dataset']
    findings = list(spec['findings']) if spec.get('findings') else dataset_references(cfg, dataset)['findings']
    present = [r for r in readers if os.path.exists(score_path(cfg, r['id'], dataset))]
    ids = unlabeled_cases(cfg, spec, [score_path(cfg, r['id'], dataset) for r in present])
    k = int(cfg['pairing_rule']['k'])
    feats_of, score_tab, identity = ({}, {}, {'spec': dict(spec)})
    if spec.get('column'):
        identity['cases'] = file_signature(table_path(cfg, dataset, 'cases'))
    for r in present:
        s = scores(cfg, r['id'], dataset, findings)
        pos = {c: i for i, c in enumerate(s['case_ids'])}
        if not ids or any((c not in pos for c in ids)):
            raise MissingInput(f"[E7] the scores of {r['id']} on {dataset} miss cases of the unlabeled set; read its scores again")
        score_tab[r['id']] = floor_undetected(s['scores'][[pos[c] for c in ids]])
        identity[r['id']] = file_signature(score_path(cfg, r['id'], dataset))
        feats = reader_features(cfg, r, dataset, ids, score_path)
        if feats is not None:
            feats_of[r['id']] = feats
            if r['family'] == 'head' and r.get('encoder'):
                identity[r['id'] + ':features'] = file_signature(embedding_cache_path(cfg, r['encoder'], dataset))
    rows = np.all([np.isfinite(f).all(axis=1) for f in feats_of.values()], axis=0) if feats_of else None
    graphs = {rid: knn_graph(f[rows], k) for rid, f in feats_of.items()}
    by = {r['id']: r for r in readers}
    out = []
    for a, b in combinations(sorted(score_tab), 2):
        cls, parts = lineage_class(by[a], by[b])
        nn = mknn(graphs[a], graphs[b]) if a in graphs and b in graphs else np.nan
        for j, f in enumerate(findings):
            out.append({'modality': modality, 'first': a, 'second': b, 'finding': f, 'lineage_class': cls, 'lineage_parts': parts, 'mknn': nn, 'score_spearman': spearman(score_tab[a][:, j], score_tab[b][:, j])[0]})
    return (pd.DataFrame(out, columns=['modality', 'first', 'second', 'finding', 'lineage_class', 'lineage_parts', 'mknn', 'score_spearman']), identity)

def outcomes(cfg: Dict, dataset: str, rule: str) -> pd.DataFrame:
    refs = dataset_references(cfg, dataset)
    rows = []
    for f in refs['findings']:
        if not os.path.exists(finding_path(cfg, dataset, rule, f)):
            raise MissingInput(f'[E7] no reader_scores unit of {dataset} {f}; run main_dependence first')
        z = load_finding(cfg, dataset, rule, f)
        for i, t in enumerate(z['type'].astype(str)):
            if t.startswith('AA') and z['entered'][i]:
                a, b = (str(z['first'][i]), str(z['second'][i]))
                rows.append({'first': a, 'second': b, 'finding': f, 'type': t, 'log_or': float(z['log_or_miss'][i]), 'level': bool(z['level'][i]), 'gain': float(z['sensitivity_gain_point'][i])})
    return pd.DataFrame(rows)

def correlation_rows(base: Dict, table: pd.DataFrame) -> List[Dict]:
    out = []
    readers = sorted(set(table['first']) | set(table['second']))
    for name in PREDICTORS:
        rho, p, n = spearman(table[name].to_numpy(dtype=float), table['log_or'].to_numpy(dtype=float))
        loo = []
        for r in readers:
            keep = (table['first'] != r) & (table['second'] != r)
            loo.append(spearman(table.loc[keep, name].to_numpy(dtype=float), table.loc[keep, 'log_or'].to_numpy(dtype=float))[0] if keep.sum() > 2 else np.nan)
        se, df = (jackknife_se(np.array(loo)), len(readers) - 1)
        out.append({**base, 'predictor': name, 'measure': 'spearman_rho', 'jackknife_se': se, 'n_readers': len(readers), 'df': df, **stat_row(rho, t_test_p(rho, se, df), n)})
    return out

def rule_rows(base: Dict, table: pd.DataFrame, predictor: str, sign: float, levels: Dict[Tuple[str, str], bool], n_boot: int, seed: int) -> List[Dict]:
    units = []
    for r in sorted(set(table['first']) | set(table['second'])):
        for f, t in table[(table['first'] == r) | (table['second'] == r)].groupby('finding'):
            partner = np.where(t['first'] == r, t['second'], t['first'])
            cand = t[np.array([levels.get((s, f), False) for s in partner]) & t[predictor].notna().to_numpy()]
            if len(cand) < 2:
                continue
            chosen = cand.loc[(sign * cand[predictor]).idxmin()]
            units.append({'first_reader': r, 'finding': f, 'difference': float(chosen['gain'] - cand['gain'].mean())})
    out = []
    if not units:
        return out
    u = pd.DataFrame(units)
    for r, g in [('all', u)] + list(u.groupby('first_reader')):
        d = g['difference'].to_numpy()
        groups = g.groupby('finding', sort=True)['difference'].agg(['sum', 'count'])
        sums, counts = (groups['sum'].to_numpy(), groups['count'].to_numpy())
        rng = np.random.RandomState(seed)
        draws = rng.randint(0, len(groups), (n_boot, len(groups)))
        boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        p = shift_reflect_p(boot, float(d.mean())) if len(groups) >= 2 else float('nan')
        out.append({**base, 'first_reader': r, 'predictor': predictor, 'metric': 'rule_gain_minus_random_partner', 'n_findings': len(groups), **metric_from_replicates(boot, len(d), 'difference', f'E7 {r}'), 'p_raw': p})
    return out

def predictor_order(corr: pd.DataFrame, fit_dataset: str) -> List[Tuple[str, float]]:
    fit = corr[(corr['dataset'] == fit_dataset) & np.isfinite(corr['value'].to_numpy(dtype=float))]
    rows = sorted(((name, float(fit.loc[fit['predictor'] == name, 'value'].iloc[0])) for name in PREDICTORS if (fit['predictor'] == name).any()), key=lambda x: (-abs(x[1]), PREDICTORS.index(x[0])))
    return [(name, float(np.sign(v) or 1.0)) for name, v in rows]

def main_pairing_rule(cfg_path: str, panels: Dict[str, Callable[[Dict], List[Dict]]], scores: Callable, score_path: Callable) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    pcfg, scfg = (cfg['pairing_rule'], cfg['stats'])
    modality = {d: m for m, ds in cfg['dependence']['datasets'].items() for d in ds}
    datasets = [pcfg['fit_dataset']] + list(pcfg['test_datasets'])
    skipped, present = ([], [])
    for d in datasets:
        try:
            findings = dataset_references(cfg, d)['findings']
            if not all((os.path.exists(finding_path(cfg, d, primary_rule(cfg, modality[d]), f)) for f in findings)):
                raise MissingInput(f'no reader_scores units of {d}')
            present.append(d)
        except MissingInput as e:
            skipped.append(f'{d}: {e}')
    if pcfg['fit_dataset'] not in present:
        raise MissingInput(f"[E7] the fit set is missing: {'; '.join(skipped)}")
    out = os.path.join(pcfg['dir'], 'rule.csv')
    units = {d: {f: file_signature(finding_path(cfg, d, primary_rule(cfg, modality[d]), f)) for f in dataset_references(cfg, d)['findings']} for d in present}
    tables, identity, registry = ([], {}, {})
    for m in pcfg['unlabeled']:
        panel = panels[m](cfg)
        registry.update({r['id']: [r['lineage'], sorted(r.get('training_data', ())), r.get('objective', '')] for r in panel})
        try:
            t, identity[m] = predictors(cfg, m, panel, scores, score_path)
            tables.append(t)
        except MissingInput as e:
            skipped.append(f'predictors of {m}: {e}')
    fit_modality = modality[pcfg['fit_dataset']]
    if fit_modality not in identity:
        raise MissingInput(f"[E7] no predictors of the fit set's modality: {'; '.join(skipped)}")
    pred = pd.concat(tables, ignore_index=True)
    params = {'stage': 'pairing_predictors', 'version': VERSION, 'k': int(pcfg['k']), 'units': units, 'inputs': identity, 'n_boot': int(scfg['n_boot']), 'boot_seed': int(scfg['boot_seed']), 'registry': registry}

    def build():
        corr, rules = ([], [])
        joined, levels = ({}, {})
        for d in present:
            m, rule = (modality[d], primary_rule(cfg, modality[d]))
            ai, _ = ai_calls(cfg, d, panels[m](cfg), rule)
            levels[d] = {(rid, f): bool(v['level'][j] == 1) for rid, v in ai.items() for j, f in enumerate(v['findings'])}
            meas = outcomes(cfg, d, rule)
            mine = pred[pred['modality'] == m]
            keyed = mine.assign(key=[_pair_key(a, b) for a, b in zip(mine['first'], mine['second'])]).drop(columns=['first', 'second', 'modality'])
            t = meas.assign(key=[_pair_key(a, b) for a, b in zip(meas['first'], meas['second'])]).merge(keyed, on=['key', 'finding'], how='inner') if len(meas) else meas
            joined[d] = t
            if len(t):
                corr += correlation_rows({'experiment': 'E7', 'dataset': d, 'role': 'fit' if d == pcfg['fit_dataset'] else 'test'}, t)
        order = predictor_order(pd.DataFrame(corr), pcfg['fit_dataset']) if corr else []
        if not order:
            raise RuntimeError('[E7] no predictor has a finite correlation on the fit set')
        best, sign = order[0]
        top = [c for c in corr if c['dataset'] == pcfg['fit_dataset'] and c['predictor'] == best][0]
        for d, t in joined.items():
            if len(t):
                rules += rule_rows({'experiment': 'E7', 'dataset': d, 'role': 'fit' if d == pcfg['fit_dataset'] else 'test'}, t, best, sign, levels[d], int(scfg['n_boot']), int(scfg['boot_seed']))
        os.makedirs(pcfg['dir'], exist_ok=True)
        write_csv_atomic(pred, os.path.join(pcfg['dir'], 'predictors.csv'))
        write_csv_atomic(add_fdr(pd.DataFrame(corr), ['experiment', 'predictor']), os.path.join(pcfg['dir'], 'correlations.csv'))
        write_csv_atomic(add_fdr(pd.DataFrame(rules), ['experiment', 'dataset']) if rules else pd.DataFrame(), out)
        append_status(status_path(cfg, 'pairing_predictors'), f"E7: predictor {best} (Spearman {top['value']:.3f} on the fit set); {len(pred)} predictor rows, {len(rules)} rule rows over {len(present)} set(s)")

    def valid():
        return all((os.path.exists(os.path.join(pcfg['dir'], f)) for f in ('predictors.csv', 'correlations.csv', 'rule.csv')))
    run_build_units([('pairing_predictors_pairing_rule', lambda wait: run_build_unit(cfg, 'pairing_predictors_pairing_rule', out, params, valid, build, wait=wait))], '[pairing_predictors]')
    if skipped:
        raise MissingInput(f'[E7] {len(skipped)} input(s) missing: ' + '; '.join(skipped))
