"""
readers_other/heads.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.references import read_reference, table_path
from encoders.cache_utils import embedding_cache_path, load_embedding_cache
from Inference.resume_utils import MissingInput, append_status, read_build_params, run_build_unit, run_build_units, status_path, write_npz_atomic
from Inference.stats_utils import auroc
from readers.panel import READERS
from readers_cxr.heads import assemble, fit_path, subsets
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1
MODALITIES = ('path',)

def head_reader(modality: str, encoder: str) -> Dict:
    hit = [r for r in READERS if r['tag'] == modality and r['family'] == 'head' and (r['encoder'] == encoder) and (r['role'] == 'reader')]
    if len(hit) != 1:
        raise KeyError(f"[heads] no head reader of {modality} on {encoder}; the registry has {[r['id'] for r in READERS if r['tag'] == modality]}")
    return hit[0]

def case_labels(cfg: Dict, dataset: str) -> Tuple[pd.DataFrame, np.ndarray, str]:
    if not os.path.exists(table_path(cfg, dataset, 'cases')):
        raise MissingInput(f'[heads] no references for {dataset}; run main_build_references(cfg, {dataset!r}) first')
    cases = read_reference(cfg, dataset, 'cases')
    labels = read_reference(cfg, dataset, 'labels')
    findings = list(dict.fromkeys(labels['finding'].astype(str)))
    if len(findings) != 1:
        raise ValueError(f'[heads] {dataset} has {len(findings)} labeled findings; a head set has one')
    lab = labels.set_index('case_id')['label'].reindex(cases['case_id'])
    if lab.isna().any():
        raise ValueError(f'[heads] {int(lab.isna().sum())} cases of {dataset} have no label')
    return (cases, lab.to_numpy(dtype=np.int64), findings[0])

def dataset_finding(cfg: Dict, dataset: str) -> str:
    table = 'labels' if os.path.exists(table_path(cfg, dataset, 'labels')) else 'reads'
    names = list(dict.fromkeys(read_reference(cfg, dataset, table)['finding'].astype(str)))
    if len(names) != 1:
        raise ValueError(f'[heads] {dataset} has {len(names)} findings; a head reads one')
    return names[0]

def _features(cfg: Dict, encoder: str, dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    emb, image_ids, case_ids = load_embedding_cache(cfg, encoder, dataset)
    return (np.asarray(emb, dtype=np.float64), np.asarray(image_ids, dtype=str), np.asarray(case_ids, dtype=str))

def _identity(cfg: Dict, encoder: str, dataset: str) -> Dict:
    path = embedding_cache_path(cfg, encoder, dataset)
    return {'params': read_build_params(path), 'file': file_signature(path)}

def training_rows(cfg: Dict, encoder: str, sets: List[str], crossfit: Optional[str]) -> Dict[str, np.ndarray]:
    X, y, fold, case, origin = ([], [], [], [], [])
    for d in sets + ([crossfit] if crossfit else []):
        cases, labels, _ = case_labels(cfg, d)
        emb, _, emb_cases = _features(cfg, encoder, d)
        pos = pd.Series(np.arange(len(cases)), index=cases['case_id'].astype(str))
        idx = pos.reindex(emb_cases).to_numpy()
        if np.isnan(idx.astype(float)).any():
            raise ValueError(f'[heads] the {encoder} cache of {d} has images of cases that references does not list')
        keep = np.isfinite(emb).all(axis=1)
        idx = idx.astype(int)[keep]
        X.append(emb[keep])
        y.append(labels[idx])
        fold.append(cases['fold'].to_numpy(dtype=np.int64)[idx] if d == crossfit else np.full(len(idx), -1))
        case.append(emb_cases[keep])
        origin.append(np.full(len(idx), d, dtype=object))
    return {'X': np.concatenate(X), 'y': np.concatenate(y), 'fold': np.concatenate(fold), 'case': np.concatenate(case), 'origin': np.concatenate(origin)}

def case_max(values: np.ndarray, image_cases: np.ndarray, case_ids: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape[:-1] + (len(case_ids),), np.nan)
    pos = {c: i for i, c in enumerate(case_ids)}
    rows = np.array([pos.get(c, -1) for c in image_cases])
    for i in np.unique(rows[rows >= 0]):
        block = values[..., rows == i]
        with np.errstate(all='ignore'):
            finite = np.isfinite(block).any(axis=-1)
            out[..., i] = np.where(finite, np.nanmax(np.where(np.isfinite(block), block, -np.inf), axis=-1), np.nan)
    return out

def _head_unit(cfg: Dict, modality: str, encoder: str, reader: Dict):
    mcfg, hcfg = (cfg['modality_heads'][modality], cfg['heads'])
    train, crossfit = (list(mcfg['train']), mcfg.get('crossfit'))
    sets = train + ([crossfit] if crossfit else [])
    finding = case_labels(cfg, sets[0])[2]
    out = os.path.join(hcfg['dir'], reader['id'], f'{finding}.npz')
    lambdas = [float(v) for v in hcfg['lambdas']]
    params = {'stage': 'groups', 'version': VERSION, 'reader': reader['id'], 'encoder': encoder, 'finding': finding, 'train': train, 'crossfit': crossfit, 'lambdas': lambdas, 'solver': str(hcfg['solver']), 'max_iter': int(hcfg['max_iter']), 'tol': float(hcfg['tol']), 'embeddings': {d: _identity(cfg, encoder, d) for d in sets}, 'references': {d: {t: file_signature(table_path(cfg, d, t)) for t in ('cases', 'labels')} for d in sets}}

    def build():
        from joblib import Parallel, delayed
        rows = training_rows(cfg, encoder, train, crossfit)
        X, y, fold = (rows['X'], rows['y'], rows['fold'])
        extra = {}
        if crossfit:
            held = subsets(int(fold.max()) + 1)
            paths = Parallel(n_jobs=int(hcfg['n_jobs']))((delayed(fit_path)(X, y, np.flatnonzero(~np.isin(fold, h)), lambdas, hcfg['max_iter'], hcfg['tol'], hcfg['solver']) for h in held))
            res = assemble(X, y, fold, dict(zip(held, paths)), lambdas)
            ev = fold >= 0
            coef, intercept, lam = (res['coef_full'], res['intercept_full'], res['lambda_full'])
            extra = {'oof': res['oof'][ev], 'calib': res['calib'][:, ev], 'lambda_outer': res['lambda_outer'], 'deviance_outer': res['deviance_outer'], 'deviance_inner': res['deviance_inner'], 'eval_cases': rows['case'][ev]}
            line = f"out-of-fold AUROC on {crossfit} {auroc(y[ev], res['oof'][ev]):.4f}, penalties {list(res['lambda_outer'])} and full {lam}"
        else:
            from readers_ct.ct_frozen import choose_head
            tf = _training_folds(cfg, rows)
            h = choose_head(X, y, hcfg, len(os.sched_getaffinity(0)), fold=tf)
            coef, intercept, lam = (h['coef'], h['intercept'], h['lambda'])
            extra = {'deviance': h['deviance']}
            line = f"penalty {lam} chosen on {int(tf.max()) + 1} folds of {', '.join(train)}"
        write_npz_atomic(out, coef_full=coef, intercept_full=float(intercept), lambda_full=float(lam), lambdas=np.asarray(lambdas), n_rows=len(y), n_positive=int(y.sum()), **extra)
        append_status(status_path(cfg, 'groups'), f"{reader['id']} {finding}: {len(y)} rows, {int(y.sum())} positive, {line}")

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                return bool(np.isfinite(z['coef_full']).all()) and (not crossfit or bool(np.isfinite(z['oof']).all()))
        except (OSError, KeyError, ValueError):
            return False
    tag = f"groups_{reader['id']}__{finding}"
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait), out, finding)

def _training_folds(cfg: Dict, rows: Dict[str, np.ndarray]) -> np.ndarray:
    out = np.zeros(len(rows['y']), dtype=np.int64)
    for d in np.unique(rows['origin']):
        cases = read_reference(cfg, str(d), 'cases')
        fold_of = dict(zip(cases['case_id'].astype(str), cases['fold'].astype(int)))
        m = rows['origin'] == d
        out[m] = [fold_of[c] for c in rows['case'][m]]
    return out

def _score_unit(cfg: Dict, modality: str, encoder: str, reader: Dict, dataset: str, head: str):
    out = score_cache_path(cfg, reader['id'], dataset)
    crossfit = dataset == cfg['modality_heads'][modality].get('crossfit')
    params = {'stage': 'groups', 'version': VERSION, 'reader': reader['id'], 'dataset': dataset, 'head': read_build_params(head), 'embeddings': _identity(cfg, encoder, dataset), 'cases': file_signature(table_path(cfg, dataset, 'cases'))}

    def build():
        cases = read_reference(cfg, dataset, 'cases')
        case_ids = cases['case_id'].astype(str).to_numpy()
        finding = dataset_finding(cfg, dataset)
        with np.load(head, allow_pickle=True) as z:
            if crossfit:
                img_cases = z['eval_cases'].astype(str)
                scores = case_max(z['oof'], img_cases, case_ids)
                calib = case_max(z['calib'], img_cases, case_ids)
                extra = {'calib_scores': calib[..., None].astype(np.float32)}
            else:
                X, _, img_cases = _features(cfg, encoder, dataset)
                scores = case_max(X @ z['coef_full'] + float(z['intercept_full']), img_cases, case_ids)
                extra = {}
        write_npz_atomic(out, scores=scores[:, None].astype(np.float32), findings=np.array([finding], dtype=object), case_ids=np.asarray(case_ids, dtype=object), **extra)
        append_status(status_path(cfg, 'groups'), f"{reader['id']} {dataset}: {int(np.isfinite(scores).sum())} of {len(case_ids)} cases scored")

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                return np.array_equal(z['case_ids'].astype(str), read_reference(cfg, dataset, 'cases')['case_id'].astype(str).to_numpy())
        except (OSError, KeyError, ValueError):
            return False
    tag = f"groups_{reader['id']}__{dataset}"
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def main_modality_heads(cfg_path: str, modality: str, encoder: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    if modality not in MODALITIES:
        raise KeyError(f'[groups] {modality} is not one of {MODALITIES}')
    reader = head_reader(modality, encoder)
    mcfg = cfg['modality_heads'][modality]
    tag, attempt, head, _ = _head_unit(cfg, modality, encoder, reader)
    run_build_units([(tag, attempt)], f"[groups {reader['id']} head]")
    skipped, scoring = ([], [])
    for dataset in ([mcfg['crossfit']] if mcfg.get('crossfit') else []) + list(mcfg['read']):
        if dataset != mcfg.get('crossfit') and (not os.path.exists(embedding_cache_path(cfg, encoder, dataset))):
            skipped.append(f'{dataset}: no {encoder} features; run main_extract(cfg, {encoder!r}) first')
            continue
        if not os.path.exists(table_path(cfg, dataset, 'cases')):
            skipped.append(f'{dataset}: no references')
            continue
        scoring.append(_score_unit(cfg, modality, encoder, reader, dataset, head))
    run_build_units(scoring, f"[groups {reader['id']} scores]")
    if skipped:
        raise MissingInput(f"[groups {reader['id']}] {len(skipped)} set(s) skipped: " + '; '.join(skipped))
