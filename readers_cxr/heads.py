"""
readers_cxr/heads.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.findings import CXR_E1, CXR_HEADS_ONLY
from data_loader.references import read_reference, table_path
from encoders.cache_utils import embedding_cache_path, load_embedding_cache
from encoders.panel import encoder_spec
from Inference.resume_utils import MissingInput, append_status, read_build_params, run_build_unit, run_build_units, status_path, write_npz_atomic
from Inference.stats_utils import auroc
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 2
HEAD_FINDINGS = CXR_E1 + CXR_HEADS_ONLY + ('airspace_opacity',)
DERIVED = {'airspace_opacity': ('lung_opacity', 'consolidation')}
ALIASES = {'fracture': 'rib_fracture'}
SCORE_FINDINGS = HEAD_FINDINGS + tuple(ALIASES)

def head_reader(encoder: str) -> str:
    return f'cxr__head_{encoder}'

def head_path(cfg: Dict, reader: str, finding: str) -> str:
    return os.path.join(cfg['heads']['dir'], reader, f'{finding}.npz')

def vindr_labels(cfg: Dict) -> Tuple[pd.DataFrame, np.ndarray]:
    cases = read_reference(cfg, 'vindr_cxr', 'cases')
    reads = read_reference(cfg, 'vindr_cxr', 'reads')
    calls = reads.pivot_table(index=['case_id', 'slot'], columns='finding', values='call', aggfunc='max')
    for f, parts in DERIVED.items():
        calls[f] = calls[list(parts)].max(axis=1)
    calls = calls[list(HEAD_FINDINGS)]
    total = calls.groupby(level='case_id').sum().reindex(cases['case_id'])
    count = calls.groupby(level='case_id').count().reindex(cases['case_id'])
    if count.isna().any().any() or (count != 3).any().any():
        raise ValueError('[embeddings] a VinDr-CXR case lacks one of its 3 reads of a head finding')
    return (cases, (2 * total > count).to_numpy(dtype=np.int64))

def subsets(n_folds: int) -> List[Tuple[int, ...]]:
    return [tuple(p) for p in combinations(range(n_folds), 2)] + [(k,) for k in range(n_folds)] + [()]

def fit_path(X: np.ndarray, y: np.ndarray, rows: np.ndarray, lambdas: Sequence[float], max_iter: int, tol: float, solver: str, threads: int=1) -> Dict[str, np.ndarray]:
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    Xt = np.asarray(X[rows], dtype=np.float64)
    yt = np.asarray(y[rows], dtype=np.int64)
    L, d = (len(lambdas), Xt.shape[1])
    out = {'coef': np.full((L, d), np.nan), 'intercept': np.full(L, np.nan), 'n_iter': np.zeros(L, dtype=np.int64)}
    if min(int(yt.sum()), int((1 - yt).sum())) < 2:
        return out
    mu, sd = (Xt.mean(axis=0), Xt.std(axis=0))
    sd[sd < 1e-12] = 1.0
    Z = (Xt - mu) / sd
    model = LogisticRegression(class_weight='balanced', solver=str(solver), max_iter=int(max_iter), tol=float(tol), warm_start=True)
    with threadpool_limits(int(threads)), warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for j in sorted(range(L), key=lambda i: -float(lambdas[i])):
            model.set_params(C=1.0 / (float(lambdas[j]) * len(yt)))
            model.fit(Z, yt)
            b = model.coef_[0] / sd
            out['coef'][j], out['intercept'][j], out['n_iter'][j] = (b, float(model.intercept_[0] - mu @ b), int(model.n_iter_[0]))
    return out

def weighted_deviance(y: np.ndarray, logits: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    n_pos = y.sum()
    if n_pos == 0 or n_pos == len(y):
        return np.full(np.shape(logits)[1], np.nan)
    w = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * (len(y) - n_pos)))[:, None]
    z = np.asarray(logits, dtype=np.float64)
    loss = np.logaddexp(0.0, np.where(y[:, None] == 1, -z, z))
    return (w * loss).mean(axis=0)

def _select(table: np.ndarray, lambdas: Sequence[float]) -> int:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(table, axis=0)
    best, idx = (-np.inf, -1)
    for j in sorted(range(len(lambdas)), key=lambda i: -float(lambdas[i])):
        if np.isfinite(mean[j]) and mean[j] > best:
            best, idx = (float(mean[j]), j)
    return idx

def assemble(X: np.ndarray, y: np.ndarray, fold: np.ndarray, fits: Dict[Tuple[int, ...], Dict], lambdas: Sequence[float], finite: Optional[np.ndarray]=None) -> Dict[str, np.ndarray]:
    K, L, n = (int(fold.max()) + 1, len(lambdas), len(y))
    X = np.asarray(X, dtype=np.float64)
    finite = np.ones(n, dtype=bool) if finite is None else np.asarray(finite, dtype=bool)

    def score(held, rows):
        f = fits[held]
        return X[rows] @ f['coef'].T + f['intercept']
    inner = np.full((K, L, n), np.nan)
    auc_inner, dev_inner = (np.full((K, K, L), np.nan), np.full((K, K, L), np.nan))
    oof_path = np.full((L, n), np.nan)
    auc_outer, dev_outer = (np.full((K, L), np.nan), np.full((K, L), np.nan))
    for k in range(K):
        rows_k = np.flatnonzero((fold == k) & finite)
        oof_path[:, rows_k] = score((k,), rows_k).T
        auc_outer[k] = [auroc(y[rows_k], oof_path[j, rows_k]) for j in range(L)]
        dev_outer[k] = weighted_deviance(y[rows_k], oof_path[:, rows_k].T)
        for j in range(K):
            if j == k:
                continue
            rows_j = np.flatnonzero((fold == j) & finite)
            inner[k][:, rows_j] = score(tuple(sorted((j, k))), rows_j).T
            auc_inner[k, j] = [auroc(y[rows_j], inner[k, l, rows_j]) for l in range(L)]
            dev_inner[k, j] = weighted_deviance(y[rows_j], inner[k][:, rows_j].T)
    pick = np.array([_select(-dev_inner[k][[j for j in range(K) if j != k]], lambdas) for k in range(K)])
    full = _select(-dev_outer, lambdas)
    if (pick < 0).any() or full < 0:
        raise ValueError('[embeddings] no penalty gave a finite log loss; the finding lacks positives in a fold')
    oof = oof_path[pick[fold], np.arange(n)]
    calib = np.stack([inner[k, pick[k]] for k in range(K)])
    return {'oof': oof, 'calib': calib, 'lambda_outer': np.asarray(lambdas, dtype=float)[pick], 'lambda_full': float(lambdas[full]), 'coef_full': fits[()]['coef'][full], 'intercept_full': float(fits[()]['intercept'][full]), 'coef_outer': np.stack([fits[k,]['coef'][pick[k]] for k in range(K)]), 'intercept_outer': np.array([fits[k,]['intercept'][pick[k]] for k in range(K)]), 'auroc_inner': auc_inner, 'auroc_outer': auc_outer, 'deviance_inner': dev_inner, 'deviance_outer': dev_outer, 'pick_outer': pick, 'pick_full': full}

def _embedding_identity(cfg: Dict, encoder: str, dataset: str) -> Dict:
    path = embedding_cache_path(cfg, encoder, dataset)
    return {'params': read_build_params(path), 'file': file_signature(path)}

def _head_unit(cfg: Dict, encoder: str, reader: str, finding: str, X: np.ndarray, y: np.ndarray, fold: np.ndarray, case_ids: np.ndarray, identity: Dict, finite: np.ndarray, announce=lambda: None):
    hcfg = cfg['heads']
    out = head_path(cfg, reader, finding)
    lambdas = [float(v) for v in hcfg['lambdas']]
    params = {'stage': 'embeddings', 'version': VERSION, 'encoder': encoder, 'finding': finding, 'lambdas': lambdas, 'solver': str(hcfg['solver']), 'max_iter': int(hcfg['max_iter']), 'tol': float(hcfg['tol']), 'embeddings': identity, 'cases': file_signature(table_path(cfg, 'vindr_cxr', 'cases')), 'reads': file_signature(table_path(cfg, 'vindr_cxr', 'reads'))}

    def build():
        from joblib import Parallel, delayed
        announce()
        held = subsets(int(fold.max()) + 1)
        paths = Parallel(n_jobs=int(hcfg['n_jobs']))((delayed(fit_path)(X, y, np.flatnonzero(~np.isin(fold, h) & finite), lambdas, hcfg['max_iter'], hcfg['tol'], hcfg['solver']) for h in held))
        fits = dict(zip(held, paths))
        res = assemble(X, y, fold, fits, lambdas, finite)
        n_iter = np.stack([fits[h]['n_iter'] for h in held])
        capped = int((n_iter >= int(hcfg['max_iter'])).sum())
        edge = sorted({float(v) for v in list(res['lambda_outer']) + [res['lambda_full']]} & {min(lambdas), max(lambdas)})
        write_npz_atomic(out, **{k: v for k, v in res.items()}, lambdas=np.asarray(lambdas), n_iter=n_iter, held=np.array([str(h) for h in held], dtype=object), label=y.astype(np.int8), fold=fold.astype(np.int8), case_ids=np.asarray(case_ids, dtype=object))
        line = f"{reader} {finding}: out-of-fold AUROC {auroc(y[finite], res['oof'][finite]):.4f}, penalties {list(res['lambda_outer'])} and full {res['lambda_full']}, {capped} fits stopped at max_iter" + (f', penalty at the grid edge {edge}' if edge else '')
        append_status(status_path(cfg, 'embeddings'), line)

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                return np.array_equal(z['case_ids'].astype(str), np.asarray(case_ids, dtype=str)) and bool(np.isfinite(z['oof'][finite]).all())
        except (OSError, KeyError, ValueError):
            return False
    tag = f'embeddings_{reader}__{finding}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def _score_unit(cfg: Dict, encoder: str, reader: str, dataset: str, case_ids: np.ndarray, identity: Dict):
    out = score_cache_path(cfg, reader, dataset)
    heads = {f: head_path(cfg, reader, f) for f in HEAD_FINDINGS}
    params = {'stage': 'embeddings', 'version': VERSION, 'reader': reader, 'dataset': dataset, 'embeddings': identity, 'heads': {f: read_build_params(p) for f, p in heads.items()}}

    def build():
        cols, calib = ([], [])
        emb, image_ids, _ = load_embedding_cache(cfg, encoder, dataset)
        X = emb.astype(np.float64)
        for f in SCORE_FINDINGS:
            with np.load(heads[ALIASES.get(f, f)], allow_pickle=True) as z:
                if dataset == 'vindr_cxr':
                    cols.append(z['oof'])
                    calib.append(z['calib'])
                else:
                    cols.append(X @ z['coef_full'] + float(z['intercept_full']))
        extra = {'calib_scores': np.stack(calib, axis=-1).astype(np.float32)} if calib else {}
        write_npz_atomic(out, scores=np.stack(cols, axis=1).astype(np.float32), findings=np.array(SCORE_FINDINGS, dtype=object), image_ids=np.asarray(image_ids, dtype=object), case_ids=np.asarray(case_ids, dtype=object), **extra)
        append_status(status_path(cfg, 'embeddings'), f'{reader} {dataset}: scores of {len(case_ids)} cases')

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                return np.array_equal(z['case_ids'].astype(str), np.asarray(case_ids, dtype=str)) and z['scores'].shape == (len(case_ids), len(SCORE_FINDINGS))
        except (OSError, KeyError, ValueError):
            return False
    tag = f'embeddings_{reader}__{dataset}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def main_cxr_heads(cfg_path: str, encoder: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    encoder_spec(cfg, encoder)
    fit_heads(cfg, encoder, head_reader(encoder), cfg['embeddings']['datasets'])

def main_controlled_heads(cfg_path: str, reader: str) -> None:
    from readers_cxr.controlled import by_run
    cfg = read_config(cfg_path)[PROJECT]
    if reader not in by_run(cfg):
        raise KeyError(f'[controlled_reads] {reader} is not a controlled model')
    fit_heads(cfg, reader, reader, cfg['controlled']['datasets'])

def fit_heads(cfg: Dict, encoder: str, reader: str, datasets: List[str]) -> None:
    if not os.path.exists(table_path(cfg, 'vindr_cxr', 'cases')):
        raise MissingInput("[embeddings] no references for vindr_cxr; run main_build_references(cfg, 'vindr_cxr') first")
    X, _, emb_cases = load_embedding_cache(cfg, encoder, 'vindr_cxr')
    cases, labels = vindr_labels(cfg)
    if not np.array_equal(emb_cases, cases['case_id'].astype(str).to_numpy()):
        raise ValueError(f'[embeddings] the {encoder} cache of vindr_cxr is not in the order of the references cases; rebuild its reader_inputs unit')
    fold = cases['fold'].to_numpy(dtype=np.int64)
    finite = np.isfinite(X).all(axis=1)
    identity = _embedding_identity(cfg, encoder, 'vindr_cxr')
    told: List[bool] = []

    def announce():
        if not told:
            told.append(True)
    attempts = [_head_unit(cfg, encoder, reader, f, X, labels[:, j], fold, emb_cases, identity, finite, announce) for j, f in enumerate(HEAD_FINDINGS)]
    run_build_units(attempts, f'[embeddings {reader} heads]')
    skipped, scoring = ([], [])
    for dataset in datasets:
        if dataset == 'vindr_cxr':
            scoring.append(_score_unit(cfg, encoder, reader, dataset, emb_cases, identity))
            continue
        try:
            _, _, ext_cases = load_embedding_cache(cfg, encoder, dataset)
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        scoring.append(_score_unit(cfg, encoder, reader, dataset, ext_cases, _embedding_identity(cfg, encoder, dataset)))
    run_build_units(scoring, f'[embeddings {reader} scores]')
    if skipped:
        raise MissingInput(f'[embeddings {reader}] {len(skipped)} dataset(s) skipped: ' + '; '.join(skipped))
