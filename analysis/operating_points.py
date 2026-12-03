"""
analysis/operating_points.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from analysis.designs import CASE_LABELS, DESIGNS, check_design, human_matrix, label_vector
from analysis.pair_cells import human_single_cells, single_cells
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.references import read_reference, table_path
from Inference.report_utils import metric_from_replicates
from Inference.resume_utils import MissingInput, append_status, read_build_params, run_build_unit, run_build_units, status_path, write_csv_atomic, write_csv_if_changed, write_npz_atomic
from Inference.stats_utils import cluster_weights, weighted_auroc
from readers.panel import reads_dataset
PROJECT = 'Tandem'
VERSION = 2
RULES = ('spec', 'sens', 'released')
FIXED_RULES = ('spec',)
HUMAN_RULES = (('spec', 'fpr'), ('sens', 'sens'), ('released', 'released'))
RADIOLOGISTS = 'radiologists'

def row_weights(H: np.ndarray, design: str, label: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    cells = single_cells(H, np.ones(H.shape[0]), design, label)
    return (cells[:, 3].astype(np.float64), cells[:, 4].astype(np.float64))

def human_rates(cells: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    c = cells[mask].sum(axis=0).astype(np.float64)
    pos, neg = (c[0] + c[3], c[4] + c[7])
    return (float(c[4] / neg) if neg else float('nan'), float(c[0] / pos) if pos else float('nan'))

def _weighted_above(s: np.ndarray, w: np.ndarray, cand: np.ndarray) -> np.ndarray:
    order = np.argsort(s, kind='stable')
    cum = np.concatenate([[0.0], np.cumsum(w[order])])
    return cum[-1] - cum[np.searchsorted(s[order], cand, side='right')]

def _usable(scores: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    keep = np.isfinite(scores) & (weights > 0)
    return (scores[keep], weights[keep])

def fpr_threshold(scores: np.ndarray, weights: np.ndarray, target: float) -> float:
    s, w = _usable(scores, weights)
    if not s.size or not np.isfinite(target):
        return float('nan')
    cand = np.concatenate([[-np.inf], np.unique(s)])
    ok = _weighted_above(s, w, cand) <= target * w.sum() * (1.0 + 1e-12)
    return float(cand[np.argmax(ok)])

def sens_threshold(scores: np.ndarray, weights: np.ndarray, target: float) -> float:
    s, w = _usable(scores, weights)
    if not s.size or not np.isfinite(target):
        return float('nan')
    cand = np.concatenate([[-np.inf], np.unique(s)])
    ok = np.flatnonzero(_weighted_above(s, w, cand) >= target * w.sum() * (1.0 - 1e-12))
    return float(cand[ok[-1]]) if ok.size else float('-inf')

def calls(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    out = (scores > thresholds).astype(np.float64)
    return np.where(np.isfinite(scores) & ~np.isnan(thresholds), out, np.nan)

def rows_auroc(scores: np.ndarray, pos: np.ndarray, neg: np.ndarray, weights: Optional[np.ndarray]=None) -> np.ndarray:
    keep = np.isfinite(scores) & ((pos > 0) | (neg > 0))
    w = np.ones((1, len(scores))) if weights is None else np.asarray(weights, dtype=np.float64)
    s = scores[keep]
    if not s.size:
        return np.full(w.shape[0], np.nan)
    rw = np.concatenate([w[:, keep] * pos[keep], w[:, keep] * neg[keep]], axis=1)
    return weighted_auroc(np.concatenate([np.ones(s.size), np.zeros(s.size)]), np.concatenate([s, s]), rw)

def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)

def is_label_design(design: str) -> bool:
    return bool(DESIGNS[design][4])

def dataset_references(cfg: Dict, dataset: str, design: Optional[str]=None, reads_variant: Optional[str]=None) -> Dict:
    if not os.path.exists(table_path(cfg, dataset, 'cases')):
        raise MissingInput(f'[embeddings] no references for {dataset}; run main_build_references(cfg, {dataset!r}) first')
    design = design or cfg['designs'][dataset]
    check_design(design)
    cases = read_reference(cfg, dataset, 'cases')
    case_ids = cases['case_id'].astype(str).tolist()
    tables = {t: read_reference(cfg, dataset, t) for t in ('reads', 'labels') if os.path.exists(table_path(cfg, dataset, t))}
    if reads_variant == 'hedge_present':
        if 'reads' not in tables or 'hedge' not in tables['reads']:
            raise ValueError(f'[E8] {dataset} has no HEDGE flag in its reads')
        tables['reads'] = tables['reads'].assign(call=np.where(tables['reads']['hedge'] == 1, 1, tables['reads']['call']))
    elif reads_variant == 'benchmark':
        keep = list(cfg['robustness']['benchmark_readers'].get(dataset, []))
        if 'reads' not in tables or not keep or (not set(keep) <= set(tables['reads']['reader'].astype(str))):
            raise ValueError(f'[E8] the reads of {dataset} do not name its benchmark readers {keep}')
        r = tables['reads'][tables['reads']['reader'].astype(str).isin(keep)]
        tables['reads'] = r.assign(slot=r['reader'].astype(str).map({x: i for i, x in enumerate(keep)}).astype(np.int64))
    elif reads_variant:
        raise ValueError(f'[E8] unknown reads variant {reads_variant!r}')
    named = {t: list(dict.fromkeys(tables[t]['finding'].astype(str))) for t in tables}
    findings = list(dict.fromkeys([f for t in ('reads', 'labels') for f in named.get(t, [])]))
    per = {}
    min_reads = int(cfg['dependence'].get('min_reads', {}).get(dataset, 0)) if not is_label_design(design) else 0
    for f in findings:
        if f in named.get('reads', []):
            H, R = human_matrix(tables['reads'], f, case_ids)
            if min_reads:
                H[np.isfinite(H).sum(axis=1) < min_reads] = np.nan
        else:
            H, R = (np.zeros((len(case_ids), 0)), np.zeros((len(case_ids), 0), dtype=object))
        if design in CASE_LABELS:
            col, low = CASE_LABELS[design]
            label = np.where(cases[col].to_numpy(dtype=float) >= low, 1.0, np.nan)
        else:
            label = label_vector(tables['labels'], f, case_ids) if f in named.get('labels', []) else None
        pos, neg = row_weights(H, design, label)
        per[f] = {'H': H, 'names': R, 'label': label, 'pos': pos, 'neg': neg, 'human': human_single_cells(H, design, label)}
    identity = {t: file_signature(table_path(cfg, dataset, t)) for t in ('cases', 'reads', 'labels') if os.path.exists(table_path(cfg, dataset, t))}
    return {'dataset': dataset, 'design': design, 'cases': cases, 'case_ids': np.asarray(case_ids, dtype=str), 'fold': cases['fold'].to_numpy(dtype=np.int64), 'groups': cases['group_id'].astype(str).tolist(), 'findings': findings, 'per': per, 'identity': identity}

def targets(cfg: Dict, refs: Dict) -> Dict:
    source = cfg['operating_points'].get('target_from', {}).get(refs['dataset'])
    K = int(refs['fold'].max()) + 1
    if refs['dataset'] in cfg['operating_points'].get('fixed_fpr_datasets', []):
        rates = {r: float(cfg['operating_points']['fixed_fpr'][r]) for r in FIXED_RULES}
        per = {f: {'fpr': np.full(K, rates['spec']), 'sens': np.full(K, np.nan), 'fcr_all': float('nan'), 'targets': {r: np.full(K, v) for r, v in rates.items()}} for f in refs['findings']}
        return {'source': None, 'source_identity': None, 'per': per, 'rules': [(r, 'fpr') for r in FIXED_RULES], 'fixed_fpr': rates}
    out, src = ({}, dataset_references(cfg, source) if source else None)
    for f in refs['findings']:
        if src is not None:
            if f not in src['per']:
                raise ValueError(f"[embeddings] {refs['dataset']}: its target source {source} has no reads of {f}")
            cells = src['per'][f]['human']
            fcr, miss = human_rates(cells, np.ones(len(cells), dtype=bool))
            out[f] = {'fpr': np.full(K, fcr), 'sens': np.full(K, 1.0 - miss), 'fcr_all': fcr}
            continue
        cells = refs['per'][f]['human']
        per_fold = [human_rates(cells, refs['fold'] != k) for k in range(K)]
        out[f] = {'fpr': np.array([r[0] for r in per_fold]), 'sens': 1.0 - np.array([r[1] for r in per_fold]), 'fcr_all': human_rates(cells, np.ones(len(cells), dtype=bool))[0]}
    return {'source': source, 'source_identity': src['identity'] if src else None, 'per': out, 'rules': list(HUMAN_RULES)}

def _rule_target(tgt: Dict, finding: str, rule: str, kind: str) -> np.ndarray:
    per = tgt['per'][finding]
    return per['targets'][rule] if rule in per.get('targets', {}) else per[kind]

def degenerate_findings(scores: np.ndarray, flagged: Optional[np.ndarray], min_values: int) -> Tuple[np.ndarray, np.ndarray]:
    distinct = np.array([np.unique(scores[np.isfinite(scores[:, j]), j]).size for j in range(scores.shape[1])], dtype=np.int64)
    flag = np.zeros(scores.shape[1], dtype=bool) if flagged is None else np.asarray(flagged, dtype=bool)
    return (flag | (distinct > 0) & (distinct < int(min_values)), distinct)

def reader_points(refs: Dict, tgt: Dict, sc: Dict, factor: float, floor: float=0.75, min_values: int=20) -> Dict[str, np.ndarray]:
    fold, findings = (refs['fold'], refs['findings'])
    K, n, F = (int(fold.max()) + 1, len(fold), len(findings))
    S, C = (sc['scores'], sc['calib'])
    rules = [tuple(r) for r in tgt.get('rules', HUMAN_RULES)]
    thr = np.full((len(rules), K, F), np.nan)
    out_calls = np.full((len(rules), n, F), np.nan)
    auc_cal = np.full((K, F), np.nan)
    fpr_at_sens, level, credible = (np.full(F, np.nan), np.full(F, np.nan), np.full(F, np.nan))
    degenerate, distinct = degenerate_findings(S, sc.get('degenerate'), min_values)
    sens_rule = next((r for r, (_, kind) in enumerate(rules) if kind == 'sens'), None)
    for j, f in enumerate(findings):
        if degenerate[j]:
            credible[j] = 0.0
            continue
        pos, neg = (refs['per'][f]['pos'], refs['per'][f]['neg'])
        for k in range(K):
            cal = fold != k
            if C is not None and np.isfinite(C[k, ~cal, j]).any():
                raise ValueError(f'[embeddings] the calibration scores of fold {k} cover its own cases; the head saw its evaluation fold')
            cs = (C[k, :, j] if C is not None else S[:, j])[cal]
            for r, (name, kind) in enumerate(rules):
                if kind == 'fpr':
                    thr[r, k, j] = fpr_threshold(cs, neg[cal], _rule_target(tgt, f, name, 'fpr')[k])
                elif kind == 'sens':
                    thr[r, k, j] = sens_threshold(cs, pos[cal], _rule_target(tgt, f, name, 'sens')[k])
                else:
                    thr[r, k, j] = sc['released'][j]
            auc_cal[k, j] = rows_auroc(cs, pos[cal], neg[cal])[0]
        if np.isfinite(auc_cal[:, j]).any():
            credible[j] = float(np.nanmean(auc_cal[:, j]) >= float(floor))
        for r in range(len(rules)):
            out_calls[r, :, j] = calls(S[:, j], thr[r, fold, j])
        if sens_rule is None:
            continue
        hit = out_calls[sens_rule, :, j]
        ok = np.isfinite(hit)
        if ok.any() and neg[ok].sum() > 0:
            fpr_at_sens[j] = float((neg[ok] * hit[ok]).sum() / neg[ok].sum())
            fcr = tgt['per'][f]['fcr_all']
            level[j] = float(fpr_at_sens[j] <= factor * fcr) if np.isfinite(fcr) else np.nan
    return {'thresholds': thr, 'calls': out_calls.astype(np.float32), 'auroc_calibration': auc_cal, 'fpr_at_radiologist_sensitivity': fpr_at_sens, 'radiologist_level': level, 'credible': credible, 'degenerate': degenerate, 'distinct_values': distinct, 'target_fpr': np.stack([tgt['per'][f]['fpr'] for f in findings], axis=1), 'target_sensitivity': np.stack([tgt['per'][f]['sens'] for f in findings], axis=1), 'rules': np.array([r for r, _ in rules], dtype=object)}

def reader_metrics(refs: Dict, reader: Dict, scores: np.ndarray, pts: Dict, W: np.ndarray) -> List[Dict]:
    rows = []
    base = {'dataset': refs['dataset'], 'reader': reader['id'], 'lineage': reader['lineage'], 'family': reader['family'], 'design': refs['design']}
    for j, f in enumerate(refs['findings']):
        pos, neg = (refs['per'][f]['pos'], refs['per'][f]['neg'])
        s = scores[:, j]
        n = int((np.isfinite(s) & ((pos > 0) | (neg > 0))).sum())
        if n == 0:
            continue
        lvl = pts['radiologist_level'][j]
        extra = {'finding': f, 'radiologist_level': bool(lvl) if np.isfinite(lvl) else None}
        rows.append({**base, **extra, 'rule': 'score', 'metric': 'auroc', **metric_from_replicates(rows_auroc(s, pos, neg, W), n, 'proportion', f"{reader['id']} {f} auroc")})
        for r, rule in enumerate(pts['rules'].astype(str)):
            c = pts['calls'][r, :, j].astype(np.float64)
            ok = np.isfinite(c)
            if not ok.any():
                continue
            hit = np.where(ok, c, 0.0)
            for metric, wt in (('sensitivity', pos), ('false_positive_rate', neg)):
                boot = _ratio(W @ (wt * hit), W @ (wt * ok))
                rows.append({**base, **extra, 'rule': rule, 'metric': metric, **metric_from_replicates(boot, int(ok.sum()), 'proportion', f"{reader['id']} {f} {rule} {metric}")})
    return rows

def radiologist_metrics(refs: Dict, W: np.ndarray) -> List[Dict]:
    rows = []
    for f in refs['findings']:
        c = refs['per'][f]['human'].astype(np.float64)
        if not c.any():
            continue
        for metric, num, den in (('sensitivity', c[:, 3], c[:, 0] + c[:, 3]), ('false_positive_rate', c[:, 4], c[:, 4] + c[:, 7])):
            n = int((den > 0).sum())
            if n:
                rows.append({'dataset': refs['dataset'], 'reader': RADIOLOGISTS, 'lineage': '', 'family': 'human', 'design': refs['design'], 'finding': f, 'radiologist_level': None, 'rule': 'as_read', 'metric': metric, **metric_from_replicates(_ratio(W @ num, W @ den), n, 'proportion', f'radiologists {f} {metric}')})
    return rows

def point_path(cfg: Dict, dataset: str, reader: str) -> str:
    return os.path.join(cfg['operating_points']['dir'], dataset, f'{reader}.npz')

def load_points(cfg: Dict, dataset: str, reader: str) -> Dict[str, np.ndarray]:
    path = point_path(cfg, dataset, reader)
    if not os.path.exists(path):
        raise MissingInput(f'no operating points of {reader} on {dataset} at {path}; run main_operating_points(cfg, {dataset!r}) first')
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

def _unit(cfg: Dict, refs: Dict, tgt: Dict, reader: Dict, sc_path: str, load_scores: Callable[[], Dict], weights: Callable[[], np.ndarray]):
    out = point_path(cfg, refs['dataset'], reader['id'])
    metrics_csv = out[:-len('.npz')] + '_metrics.csv'
    ocfg = cfg['operating_points']
    params = {'stage': 'embeddings', 'version': VERSION, 'dataset': refs['dataset'], 'reader': reader['id'], 'design': refs['design'], 'references': refs['identity'], 'target_source': tgt['source'], 'target_source_references': tgt['source_identity'], 'level_factor': float(ocfg['level_factor']), 'scores': file_signature(sc_path), 'scores_params': read_build_params(sc_path), 'n_boot': int(cfg['stats']['n_boot']), 'boot_seed': int(cfg['stats']['boot_seed']), 'rules': [list(r) for r in tgt['rules']], 'fixed_fpr': tgt.get('fixed_fpr'), 'credible_auroc': float(ocfg['credible_auroc']), 'degenerate_min_values': int(ocfg['degenerate_min_values'])}

    def build():
        sc = load_scores()
        if not np.array_equal(sc['case_ids'], refs['case_ids']):
            raise ValueError(f"[embeddings] the scores of {reader['id']} on {refs['dataset']} are not in the order of the references cases")
        pts = reader_points(refs, tgt, sc, float(ocfg['level_factor']), float(ocfg['credible_auroc']), int(ocfg['degenerate_min_values']))
        write_csv_atomic(pd.DataFrame(reader_metrics(refs, reader, sc['scores'], pts, weights())), metrics_csv)
        write_npz_atomic(out, **pts, scores=sc['scores'].astype(np.float32), findings=np.array(refs['findings'], dtype=object), case_ids=np.asarray(refs['case_ids'], dtype=object))
        lvl = pts['radiologist_level']
        append_status(status_path(cfg, 'embeddings'), f"{refs['dataset']} {reader['id']}: radiologist level in {int(np.nansum(lvl))} of {int(np.isfinite(lvl).sum())} findings, credible in {int(np.nansum(pts['credible']))}, degenerate in {int(pts['degenerate'].sum())}")

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                ok = np.array_equal(z['case_ids'].astype(str), refs['case_ids']) and list(z['findings'].astype(str)) == refs['findings']
            return ok and os.path.exists(metrics_csv)
        except (OSError, KeyError, ValueError):
            return False
    tag = f"embeddings_points__{refs['dataset']}__{reader['id']}"
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait), metrics_csv)

def _radiologist_unit(cfg: Dict, refs: Dict, weights: Callable[[], np.ndarray]):
    out = os.path.join(cfg['operating_points']['dir'], refs['dataset'], f'{RADIOLOGISTS}_metrics.csv')
    params = {'stage': 'embeddings', 'version': VERSION, 'dataset': refs['dataset'], 'design': refs['design'], 'references': refs['identity'], 'n_boot': int(cfg['stats']['n_boot']), 'boot_seed': int(cfg['stats']['boot_seed'])}

    def build():
        write_csv_atomic(pd.DataFrame(radiologist_metrics(refs, weights())), out)

    def valid():
        return os.path.exists(out)
    tag = f"embeddings_points__{refs['dataset']}__{RADIOLOGISTS}"
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait), out)

def main_operating_points(cfg_path: str, dataset: str, readers: Callable[[Dict], List[Dict]], scores: Callable[[Dict, str, str, List[str]], Dict], score_path: Callable[[Dict, str, str], str], panel: str='') -> None:
    cfg = read_config(cfg_path)[PROJECT]
    refs = dataset_references(cfg, dataset)
    tgt = targets(cfg, refs)
    state: Dict = {}

    def weights():
        if 'W' not in state:
            state['W'] = cluster_weights(refs['groups'], int(cfg['stats']['n_boot']), int(cfg['stats']['boot_seed']), dtype=np.float64)
        return state['W']
    attempts, tables, missing = ([], [], [])
    tag, attempt, table = _radiologist_unit(cfg, refs, weights)
    if any((refs['per'][f]['human'].any() for f in refs['findings'])):
        attempts.append((tag, attempt))
        tables.append(table)
    for reader in readers(cfg):
        if not reads_dataset(reader, dataset):
            continue
        path = score_path(cfg, reader['id'], dataset)
        if not os.path.exists(path):
            missing.append(reader['id'])
            continue
        tag, attempt, table = _unit(cfg, refs, tgt, reader, path, lambda r=reader: scores(cfg, r['id'], dataset, refs['findings']), weights)
        attempts.append((tag, attempt))
        tables.append(table)
    if not attempts:
        raise MissingInput(f"[embeddings points {dataset}] no reader has scores on {dataset} and the set has no radiologists' reads")
    run_build_units(attempts, f'[embeddings points {dataset}]')
    frames = [pd.read_csv(t, float_precision='round_trip', low_memory=False) for t in tables if os.path.getsize(t) > 1]
    single = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = os.path.join(cfg['operating_points']['single_dir'], f"{dataset}_single{('_' + panel if panel else '')}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_csv_if_changed(single, out)
    if missing:
        raise MissingInput(f"[embeddings points {dataset}] {len(missing)} reader(s) without scores: {', '.join(missing)}")
