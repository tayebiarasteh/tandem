"""
analysis/rules.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from analysis.double_reading import CATCH_CONTRASTS, contrast_name
from analysis.groups import group_path
from analysis.operating_points import dataset_references, load_points, point_path
from analysis.pairing_rule import PREDICTORS, predictor_order
from analysis.pairs import HUMANS, finding_path, primary_rule, unit_dir, variant_key
from data_loader.build_utils import file_signature, read_csv_defensively
from data_loader.references import table_path
from Inference.report_utils import metric_from_replicates
from Inference.resume_utils import MissingInput, read_build_params
from Inference.stats_utils import bh_fdr
from readers.panel import reads_dataset
HH = f'{HUMANS}|{HUMANS}'
RULE_COLUMNS = ['rule', 'modality', 'dataset', 'finding', 'condition', 'reader', 'partner', 'predictor', 'value', 'value_second', 'threshold', 'p_raw', 'p_fdr', 'n_findings', 'passed', 'decides', 'reason', 'verdict']
R1 = contrast_name(*CATCH_CONTRASTS[0])
R2 = contrast_name(*CATCH_CONTRASTS[1])
R3 = 'ai_minus_human'
CHOSEN_METRICS = (('pair_sensitivity_or', 'first', 'proportion'), ('pair_sensitivity_or', 'second', 'proportion'), ('pair_sensitivity_or', 'difference', 'difference'), ('pair_fpr_or', 'first', 'proportion'), ('pair_fpr_or', 'second', 'proportion'))

def status(rows: Sequence[Dict]) -> Optional[bool]:
    decided = [r['passed'] for r in rows if r.get('decides')]
    if not decided or any((p is None for p in decided)):
        return None
    return all((bool(p) for p in decided))

def sets_with_human_pairs(cfg: Dict) -> List[str]:
    out = []
    for sets in cfg['dependence']['datasets'].values():
        for d in sets:
            path = table_path(cfg, d, 'reads')
            if d in cfg['dependence'].get('ai_only', []) or not os.path.exists(path):
                continue
            if read_csv_defensively(path, usecols=['slot'])['slot'].nunique() >= 2:
                out.append(d)
    return out

def summary_paths(cfg: Dict, modality: str, dataset: str, what: str) -> Tuple[str, Callable[[str], str]]:
    key = variant_key(primary_rule(cfg, modality))
    if what == 'groups':
        return (os.path.join(unit_dir(cfg, dataset, key), 'groups', 'summary_contrasts.csv'), lambda f: group_path(cfg, dataset, key, f))
    name = 'summary_double_reading.csv' if what == 'double-reading' else 'summary_contrasts.csv'
    return (os.path.join(unit_dir(cfg, dataset, key), name), lambda f: finding_path(cfg, dataset, key, f))

def unit_coverage(cfg: Dict, dataset: str, readers: List[Dict], summary: str, unit_of: Callable[[str], str]) -> Dict:
    panel = [r for r in readers if reads_dataset(r, dataset)]
    have = {r['id']: file_signature(point_path(cfg, dataset, r['id'])) for r in panel if os.path.exists(point_path(cfg, dataset, r['id']))}
    stale, newer = (set(), [])
    for f, signature in (read_build_params(summary) or {}).get('findings', {}).items():
        unit = unit_of(f)
        if file_signature(unit) != signature:
            newer.append(f)
        read = (read_build_params(unit) or {}).get('points', {})
        stale |= {rid for rid, sig in have.items() if read.get(rid) != sig}
    return {'panel': [r['id'] for r in panel], 'with_points': sorted(have), 'stale': sorted(stale), 'summary': os.path.exists(summary), 'newer': newer}

def coverage_gaps(cov: Dict, dataset: str, what: str) -> List[str]:
    if not cov['summary']:
        return [f'no {what} summary of {dataset}']
    absent = [r for r in cov['panel'] if r not in cov['with_points']]
    gaps = [f"{len(absent)} of the {len(cov['panel'])} readers of the panel have no operating points on {dataset}, the first {absent[0]}"] if absent else []
    if cov['stale']:
        gaps.append(f"the {what} units of {dataset} predate the operating points of {len(cov['stale'])} reader(s), the first {cov['stale'][0]}; run it again")
    if cov['newer']:
        gaps.append(f"the {what} summary of {dataset} predates its unit of {cov['newer'][0]}; run it again")
    return gaps

def read_summary(path: str) -> pd.DataFrame:
    return read_csv_defensively(path, float_precision='round_trip') if os.path.getsize(path) > 1 else pd.DataFrame()

def summary_entry(cfg: Dict, modality: str, dataset: str, readers: List[Dict], what: str, select: Callable[[pd.DataFrame], pd.DataFrame], absent: str) -> Dict:
    summary, unit_of = summary_paths(cfg, modality, dataset, what)
    entry = {'modality': modality, 'gaps': coverage_gaps(unit_coverage(cfg, dataset, readers, summary, unit_of), dataset, what), 'row': None, 'absent': absent}
    if not entry['gaps']:
        t = read_summary(summary)
        hit = select(t) if len(t) else t
        if len(hit) > 1:
            raise ValueError(f'[decision_rules] {len(hit)} summary rows of one rule on {dataset}; the {what} summary repeats a row')
        entry['row'] = hit.iloc[0] if len(hit) else None
    return entry

def catch_select(contrast: str) -> Callable[[pd.DataFrame], pd.DataFrame]:

    def select(t: pd.DataFrame) -> pd.DataFrame:
        if 'contrast' not in t.columns:
            return t.iloc[0:0]
        return t[(t['contrast'] == contrast) & (t['subset'] == 'radiologist_level') & (t['finding'] == 'summary')]
    return select

def group_select(k: int) -> Callable[[pd.DataFrame], pd.DataFrame]:

    def select(t: pd.DataFrame) -> pd.DataFrame:
        return t[(t['contrast'] == R3) & (pd.to_numeric(t['group_size'], errors='coerce') == k) & (t['finding'] == 'summary')]
    return select

def fdr_rule_rows(rule: str, entries: Dict[str, Dict], value_col: str, alpha: float, condition: str) -> Tuple[List[Dict], Dict[str, Optional[bool]]]:
    open_ = [d for d, e in entries.items() if e['gaps']]
    tested = [d for d, e in entries.items() if not e['gaps'] and e['row'] is not None]
    q = dict(zip(tested, bh_fdr(np.array([float(entries[d]['row']['p_raw']) for d in tested])))) if tested and (not open_) else {}
    rows, verdicts = ([], {})
    for d, e in entries.items():
        base = {'rule': rule, 'modality': e['modality'], 'dataset': d, 'finding': 'summary', 'condition': condition, 'threshold': alpha, 'decides': True}
        if e['gaps']:
            rows.append({**base, 'condition': 'inputs present', 'threshold': None, 'passed': None, 'reason': '; '.join(e['gaps'])})
            verdicts[d] = None
            continue
        if e['row'] is None:
            rows.append({**base, 'passed': False, 'reason': e['absent']})
            verdicts[d] = False
            continue
        value, p, qd = (float(e['row'][value_col]), float(e['row']['p_raw']), q.get(d, np.nan))
        passed = None if open_ else bool(np.isfinite(value) and np.isfinite(qd) and (value > 0) and (qd < alpha))
        rows.append({**base, 'value': value, 'p_raw': p, 'p_fdr': qd, 'n_findings': int(e['row']['n_findings']), 'passed': passed, 'reason': f"the FDR family waits for {', '.join(open_)}" if open_ else ''})
        verdicts[d] = passed
    return (rows, verdicts)

def r2_rows(entries: Dict[str, Dict], margin: float) -> Tuple[List[Dict], Dict[str, Optional[bool]]]:
    rows, verdicts = ([], {})
    cond = 'lower bound of the 95% interval of the summary difference of the catch rates of an AI reader after a radiologist and of a radiologist after a radiologist, radiologist-level subset, above the margin'
    for d, e in entries.items():
        base = {'rule': 'R2', 'modality': e['modality'], 'dataset': d, 'finding': 'summary', 'condition': cond, 'threshold': margin, 'decides': True}
        if e['gaps']:
            rows.append({**base, 'condition': 'inputs present', 'threshold': None, 'passed': None, 'reason': '; '.join(e['gaps'])})
            verdicts[d] = None
        elif e['row'] is None:
            rows.append({**base, 'passed': False, 'reason': e['absent']})
            verdicts[d] = False
        else:
            low = float(e['row']['ci_low_raw'])
            verdicts[d] = bool(np.isfinite(low) and low > margin)
            rows.append({**base, 'value': low, 'value_second': float(e['row']['mean_raw']), 'n_findings': int(e['row']['n_findings']), 'passed': verdicts[d]})
    return (rows, verdicts)

def count_row(rule: str, verdicts: Dict[str, Optional[bool]], condition: str, passed: Optional[bool]=None) -> Dict:
    n_pass, n_open = (sum((v is True for v in verdicts.values())), sum((v is None for v in verdicts.values())))
    return {'rule': rule, 'condition': condition, 'value': n_pass, 'value_second': len(verdicts), 'passed': passed, 'decides': False, 'reason': f'passes in {n_pass} of {len(verdicts)} sets, {n_open} undecided'}

def calibration_performance(pts: Dict[str, np.ndarray], refs: Dict, rule: str) -> np.ndarray:
    if 'auroc_calibration' in pts:
        auc = pts['auroc_calibration'].astype(np.float64)
        with np.errstate(invalid='ignore'):
            return np.array([np.nanmean(auc[:, j]) if np.isfinite(auc[:, j]).any() else np.nan for j in range(auc.shape[1])])
    raise ValueError('Calibration AUROC is required for partner selection')

def choose_partner(candidates: List[Tuple[str, int, Optional[Dict]]], order: List[Tuple[str, float]]) -> Optional[Tuple[str, int, str, float]]:
    for k, (name, sign) in enumerate(order):
        have = [c for c in candidates if c[2] is not None and np.isfinite(c[2][name])]
        if not have:
            continue

        def rank(c):
            later = [sign_b * c[2][n] if np.isfinite(c[2][n]) else np.inf for n, sign_b in order[k + 1:]]
            return (sign * c[2][name], *later, c[0])
        best = min(have, key=rank)
        return (best[0], best[1], name, float(best[2][name]))
    return None

def unit_members(path: str, names: Sequence[str]) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in names}

def _pair_index(z: Dict[str, np.ndarray], a: str, b: str) -> Optional[int]:
    for i, (x, y) in enumerate(zip(z['first'].astype(str), z['second'].astype(str))):
        if {x, y} == {a, b} and str(z['type'][i]) == 'AA-cross' and bool(z['entered'][i]):
            return i
    return None

def chosen_pair(cfg: Dict, modality: str, dataset: str, readers: List[Dict], pred: pd.DataFrame, order: List[Tuple[str, float]]) -> Tuple[List[Dict], List[Dict]]:
    base = {'rule': 'chosen_pair', 'modality': modality, 'dataset': dataset, 'decides': False}
    refs = dataset_references(cfg, dataset)
    key = primary_rule(cfg, modality)
    absent = [f for f in refs['findings'] if not os.path.exists(finding_path(cfg, dataset, key, f))]
    if absent:
        raise MissingInput(f'no reader_scores unit of {dataset} {absent[0]}')
    info = {}
    for r in readers:
        if not reads_dataset(r, dataset):
            continue
        try:
            pts = load_points(cfg, dataset, r['id'])
        except MissingInput:
            continue
        info[r['id']] = {'lineage': r['lineage'], 'findings': list(pts['findings'].astype(str)), 'level': pts['radiologist_level'].astype(np.float64), 'credible': pts['credible'].astype(np.float64), 'perf': calibration_performance(pts, refs, key)}
    mine = pred[pred['modality'] == modality] if len(pred) else pred
    if not len(mine):
        raise MissingInput(f'no E7 predictors of {modality}; run main_pairing_rule after the reads of {modality}')
    lookup = {(tuple(sorted((str(a), str(b)))), str(f)): {n: float(v) for n, v in zip(PREDICTORS, vals)} for a, b, f, *vals in mine[['first', 'second', 'finding', *PREDICTORS]].itertuples(index=False)}
    rows, chosen = ([], [])
    for f in refs['findings']:
        z = unit_members(finding_path(cfg, dataset, key, f), ('pair', 'type', 'first', 'second', 'entered', 'excluded'))
        hit = np.flatnonzero(z['pair'].astype(str) == HH)
        if not hit.size or not z['entered'][hit[0]]:
            continue
        level = sorted((rid for rid, d in info.items() if f in d['findings'] and d['level'][d['findings'].index(f)] == 1 and (d['credible'][d['findings'].index(f)] == 1)))
        if not level:
            continue
        perf = {rid: info[rid]['perf'][info[rid]['findings'].index(f)] for rid in level}
        first = min(level, key=lambda rid: (-perf[rid] if np.isfinite(perf[rid]) else np.inf, rid))
        cands = []
        for b in level:
            if b == first or info[b]['lineage'] == info[first]['lineage']:
                continue
            i = _pair_index(z, first, b)
            if i is not None:
                cands.append((b, i, lookup.get((tuple(sorted((first, b))), f))))
        pick = choose_partner(cands, order)
        if pick is None:
            continue
        partner, i, name, value = pick
        h = int(hit[0])
        boot = unit_members(finding_path(cfg, dataset, key, f), ('pair_sensitivity_or_boot', 'pair_fpr_or_boot'))
        chosen.append({m: (boot[f'{m}_boot'][i].astype(np.float64), boot[f'{m}_boot'][h].astype(np.float64)) for m in ('pair_sensitivity_or', 'pair_fpr_or')})
        rows.append({**base, 'finding': f, 'condition': 'pair chosen by the rule: the first reader by calibration-fold performance, the partner by the predicted dependence', 'reader': first, 'partner': partner, 'predictor': name, 'value': float(perf[first]), 'value_second': value, 'reason': f"{int(z['excluded'][i])} reference cases excluded where a member abstains"})
    if not chosen:
        rows.append({**base, 'condition': 'a finding with a radiologist-level AA-cross pair chosen by the rule', 'passed': None, 'reason': 'no finding has 2 credible radiologist-level readers of different lineage with an entered pair'})
        return (rows, [])
    pick_of = {'first': lambda a, b: a, 'second': lambda a, b: b, 'difference': lambda a, b: a - b}
    metrics = []
    for metric, who, unit in CHOSEN_METRICS:
        reps = np.mean([pick_of[who](*c[metric]) for c in chosen], axis=0)
        label = {'first': f'chosen_{metric}', 'second': f'chosen_radiologists_{metric}', 'difference': f'chosen_{metric}_minus_radiologists'}[who]
        metrics.append({'experiment': 'E5', 'analysis': 'double_reading', 'modality': modality, 'dataset': dataset, 'rule': key, 'finding': 'mean_over_findings', 'pair': 'chosen_pair', 'pair_type': 'AA-cross', 'n_findings': len(chosen), 'metric': label, **metric_from_replicates(reps, len(chosen), unit, f'chosen pair {dataset} {label}')})
    by = {m['metric']: m for m in metrics}
    rows.append({**base, 'condition': 'bootstrap mean of the macro pair sensitivity of the chosen AA pair minus the radiologist pair', 'value': by['chosen_pair_sensitivity_or_minus_radiologists']['mean_raw'], 'n_findings': len(chosen)})
    rows.append({**base, 'condition': 'bootstrap means of the macro pair false positive rates of the chosen AA pair and of the radiologist pair', 'value': by['chosen_pair_fpr_or']['mean_raw'], 'value_second': by['chosen_radiologists_pair_fpr_or']['mean_raw'], 'n_findings': len(chosen)})
    return (rows, metrics)

def rule_tables(cfg: Dict, tables: Callable[[str], Optional[pd.DataFrame]], panels: Dict[str, Callable[[Dict], List[Dict]]]) -> Tuple[pd.DataFrame, List[Dict]]:
    rc = cfg['rules']
    alpha = float(rc['alpha'])
    modality_of = {d: m for m, ds in cfg['dependence']['datasets'].items() for d in ds}
    rows, metrics = ([], [])
    k = int(rc['r3_group_size'])
    unlisted = sorted(set(sets_with_human_pairs(cfg)) - set(rc['human_pair_sets']))
    if unlisted:
        raise ValueError(f'[decision_rules] {unlisted} have human pairs and are not in rules.human_pair_sets, so R1 and R2 would leave them out')

    def entries(sets, what, select, absent):
        return {d: summary_entry(cfg, modality_of[d], d, panels[modality_of[d]](cfg), what, select, absent) for d in sets}
    r1_in = entries(rc['human_pair_sets'], 'double-reading', catch_select(R1), 'no finding has radiologist-level HA pairs and AA-cross pairs that entered')
    r2_in = entries(rc['human_pair_sets'], 'double-reading', catch_select(R2), 'no finding has radiologist-level HA pairs and an entered radiologist pair')
    r3_in = entries(cfg['groups']['designs_k3'], 'groups', group_select(k), f'no finding has AI groups and human groups of {k} readers')
    got, r1 = fdr_rule_rows('R1', r1_in, 'mean_raw', alpha, 'summary difference of the catch rates of a radiologist after an AI reader and of an AI reader of another developer after an AI reader, radiologist-level subset, above 0 with an FDR p below the threshold')
    rows += got + [count_row('R1', r1, 'sets in which R1 passes')]
    got, r2 = r2_rows(r2_in, float(rc['r2_margin']))
    rows += got + [count_row('R2', r2, 'sets in which R2 passes')]
    got, r3 = fdr_rule_rows('R3', r3_in, 'value', alpha, f'summary difference of the log systemic failure ratios of AI groups and human groups of {k} readers above 0 with an FDR p below the threshold')
    rows += got + [count_row('R3', r3, 'sets in which R3 passes')]
    pred, corr = (tables('pairing_predictors'), tables('pairing_correlations'))
    order = predictor_order(corr, cfg['pairing_rule']['fit_dataset']) if corr is not None else []
    for m, dataset in rc['chosen_pair_datasets'].items():
        readers = panels[m](cfg)
        summary, unit_of = summary_paths(cfg, m, dataset, 'pairs')
        gaps = coverage_gaps(unit_coverage(cfg, dataset, readers, summary, unit_of), dataset, 'pair')
        base = {'rule': 'chosen_pair', 'modality': m, 'dataset': dataset, 'condition': 'inputs present', 'passed': None, 'decides': False}
        if not order:
            rows.append({**base, 'reason': 'no E7 correlations on the fit set'})
        elif gaps:
            rows.append({**base, 'reason': '; '.join(gaps)})
        else:
            try:
                got, mets = chosen_pair(cfg, m, dataset, readers, pred if pred is not None else pd.DataFrame(), order)
                rows += got
                metrics += mets
            except MissingInput as e:
                rows.append({**base, 'reason': str(e)})
    return (pd.DataFrame(rows, columns=RULE_COLUMNS), metrics)
