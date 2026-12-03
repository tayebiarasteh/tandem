"""
readers_cxr/vlm.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import glob
import hashlib
import json
import os
from typing import Dict, List
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.references import read_reference, table_path
from Inference.model_wrappers import ServedModel, question
from Inference.parser import parser_version
from Inference.resume_utils import GateFailure, MissingInput, append_status, claim_owners, own_claim_identity, run_build_unit, run_build_units, digest_file, run_units_resumable, status_path, write_jsonl_atomic, write_npz_atomic
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1

def subset_items(cfg: Dict, root: str) -> pd.DataFrame:
    dataset = cfg['vlm']['dataset']
    if not os.path.exists(table_path(cfg, dataset, 'cases')):
        raise MissingInput(f'[generalist_scores] no references for {dataset}; run main_build_references(cfg, {dataset!r}) first')
    cases = read_reference(cfg, dataset, 'cases')
    images = read_reference(cfg, dataset, 'images').set_index('case_id')
    sub = cases[cases['vlm_subset'] == 1][['case_id']].copy()
    sub['image_id'] = images.loc[sub['case_id'], 'image_id'].to_numpy()
    sub['path'] = [os.path.join(root, p) for p in images.loc[sub['case_id'], cfg['vlm']['source_column']]]
    return sub.reset_index(drop=True)

def job_concurrency(cfg: Dict) -> tuple:
    owners = claim_owners(glob.glob(os.path.join(cfg['vlm']['dir'], '*', 'claim__*.json'))) | {own_claim_identity()}
    return (max(1, int(cfg['serving']['concurrency']) // len(owners)), len(owners))

def _units(items: pd.DataFrame, findings: List[str], wave: int) -> List[str]:
    n = (len(items) + wave - 1) // wave
    return [f'{f}__{k:04d}' for f in findings for k in range(n)]

def main_vlm_reads(cfg_path: str, model_key: str) -> None:
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    vcfg = cfg['vlm']
    if model_key not in cfg['models']:
        raise KeyError(f"[generalist_scores] {model_key} is not in models; the models are {sorted(cfg['models'])}")
    spec = cfg['models'][model_key]
    items = subset_items(cfg, full['datasets_root'])
    if not os.path.exists(items['path'].iloc[0]):
        raise RuntimeError(f"[generalist_scores] the first image {items['path'].iloc[0]} is not on disk; check datasets_root")
    findings = list(vcfg['findings'])
    model = ServedModel(model_key, cfg)
    prompts = {f: question(vcfg['question'], vcfg['findings'][f], vcfg['noun'], vcfg['instruction']) for f in findings}
    wave = int(vcfg['wave'])
    state = {'checked': False, 'abandoned': False}

    def compute(unit: str) -> List[Dict]:
        if state['abandoned']:
            raise MissingInput(f'the serving system stopped answering; {unit} runs on the next call')
        share, jobs = job_concurrency(cfg)
        if share != model.concurrency:
            model.concurrency = share
        finding, k = unit.rsplit('__', 1)
        chunk = items.iloc[int(k) * wave:(int(k) + 1) * wave]
        try:
            if not state['checked']:
                model.require_served()
                model.require_image_input()
                state['checked'] = True
            answers = model.answer_batch([{'image_path': p, 'prompt': prompts[finding]} for p in chunk['path']])
        except (GateFailure, MissingInput):
            raise
        except Exception as e:
            state['abandoned'] = True
            model.require_served()
            raise GateFailure(f'[generalist_scores {model_key}] the server refused a request of {unit} ({type(e).__name__}: {e}); read the model with main_check_server') from e
        if any((a is None for a in answers)):
            state['abandoned'] = True
            raise MissingInput(f'{sum((a is None for a in answers))} of {len(answers)} calls of {unit} were abandoned or not started; the wave runs again')
        return [{'case_id': c, 'image_id': i, 'finding': finding, 'request_digest': model.request_digest(prompts[finding]), **a} for c, i, a in zip(chunk['case_id'], chunk['image_id'], answers)]
    params = {'stage': 'generalist_scores', 'version': VERSION, 'model': model_key, 'served_name': spec['served_name'], 'extra_body': model.extra_body, 'requests': {f: model.request_digest(prompts[f]) for f in findings}, 'parser': parser_version(cfg['parser']), 'wave': wave, 'cases': list(items['case_id'])}
    partial = os.path.join(vcfg['dir'], model_key)
    rows = run_units_resumable(partial, model_key, _units(items, findings, wave), compute, progress_desc=f'[generalist_scores {model_key}]', use_claims=True, status_file=status_path(cfg, 'generalist_scores'), build_params=params)
    if rows.attrs.get('n_skipped'):
        raise MissingInput(f"[generalist_scores {model_key}] {rows.attrs['n_skipped']} of {rows.attrs['n_units']} wave(s) could not run; run it again")
    _score_unit_run(cfg, model_key, spec, rows, findings)

def _score_unit_run(cfg: Dict, model_key: str, spec: Dict, rows: pd.DataFrame, findings: List[str]) -> None:
    vcfg = cfg['vlm']
    dataset = vcfg['dataset']
    out = score_cache_path(cfg, spec['reader'], dataset)
    records = os.path.join(vcfg['dir'], f'{model_key}.jsonl')
    content = hashlib.blake2b(digest_size=16)
    for row in rows.itertuples(index=False, name=None):
        content.update(json.dumps(dict(zip(rows.columns, row)), sort_keys=True, default=str).encode('utf-8'))
        content.update(b'\n')
    params = {'stage': 'generalist_scores', 'version': VERSION + 1, 'model': model_key, 'dataset': dataset, 'records': len(rows), 'content': content.hexdigest(), 'references': {key: digest_file(table_path(cfg, dataset, key)) for key in ('cases', 'images')}, 'findings': findings, 'parser': parser_version(cfg['parser']), 'digests': sorted(set(rows['request_digest'])), 'min_coverage': float(vcfg['min_coverage'])}

    def build():
        cases = read_reference(cfg, dataset, 'cases')
        pos = {c: i for i, c in enumerate(cases['case_id'])}
        scores = np.full((len(cases), len(findings)), np.nan, dtype=np.float32)
        for j, f in enumerate(findings):
            r = rows[rows['finding'] == f]
            usable = r['p_yes_source'] == 'first_token'
            coverage = float(usable.mean()) if len(r) else 0.0
            if coverage < float(vcfg['min_coverage']):
                raise GateFailure(f"[generalist_scores] {model_key} {f}: {coverage:.1%} of the questions have Yes or No among the candidates of the first token, below {float(vcfg['min_coverage']):.0%}; read its answers with main_check_server before using it as a reader")
            idx = [pos[c] for c in r['case_id'][usable]]
            scores[idx, j] = r['p_yes'][usable].to_numpy(dtype=np.float32)
        images = read_reference(cfg, dataset, 'images')
        write_jsonl_atomic(records, rows.to_dict(orient='records'))
        write_npz_atomic(out, scores=scores, findings=np.array(findings, dtype=object), case_ids=np.array(cases['case_id'].astype(str), dtype=object), image_ids=np.array(images['image_id'].astype(str), dtype=object))
        append_status(status_path(cfg, 'generalist_scores'), f'{model_key}: {len(rows)} answers, scores of {int(np.isfinite(scores).any(axis=1).sum())} cases')

    def valid():
        return os.path.exists(out) and os.path.exists(records)
    tag = f'generalist_scores_{model_key}__scores'
    run_build_units([(tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))], f'[generalist_scores {model_key} scores]')

def vlm_panel(cfg: Dict) -> List[Dict]:
    from readers.panel import readers_of
    return readers_of('vlm')

def main_vlm_points(cfg_path: str, dataset: str) -> None:
    from analysis.operating_points import main_operating_points
    from readers_cxr.public import finding_scores
    main_operating_points(cfg_path, dataset, vlm_panel, finding_scores, score_cache_path, panel='vlm')

def main_vlm_dependence(cfg_path: str, modality: str) -> None:
    from analysis.pairs import main_dependence
    from readers_cxr.public import chest_readers
    main_dependence(cfg_path, modality, lambda cfg: chest_readers(cfg) + vlm_panel(cfg), case_set='vlm_subset')

def main_vlm_double_reading(cfg_path: str, modality: str) -> None:
    from analysis.double_reading import main_double_reading
    main_double_reading(cfg_path, modality, case_set='vlm_subset')
