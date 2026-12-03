"""
readers_other/stored_vlm.py
Created on November 3, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import content_signature, file_signature, read_csv_defensively
from data_loader.references import read_reference, table_path
from data_loader.sources.question_sets import QUESTION_SETS, manifest_path, questions
from Inference.resume_utils import MissingInput, append_status, read_jsonl, run_build_unit, run_build_units, status_path, write_npz_atomic
from readers.panel import STORED_ARTIFACTS, STORED_FOLDER, STORED_VLMS, check_stored_artifact, readers_of
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1

def check_stored_config(cfg: Dict) -> None:
    qcfg = cfg['datasets']['question_sets']
    if not os.path.exists(qcfg['models_csv']):
        raise MissingInput(f"[stored_generalist_scores] no model table of the stored evaluation at {qcfg['models_csv']}")
    facts = read_csv_defensively(qcfg['models_csv'], usecols=['model', 'hf_id'])
    got, want = (set(zip(facts['model'].astype(str), facts['hf_id'].astype(str))), {(f, h) for f, h, _ in STORED_VLMS})
    if got != want:
        raise ValueError(f'[stored_generalist_scores] the model table and the registry differ: {sorted(got - want)[:3]} only in the table, {sorted(want - got)[:3]} only in the registry')
    sets = set(QUESTION_SETS)
    if set(cfg['dependence']['datasets'].get('vlm38', [])) != sets:
        raise ValueError('[stored_generalist_scores] dependence.datasets.vlm38 differs from the question sets of data_loader/sources/question_sets.py')
    bad = sorted((d for d in sets if cfg['designs'].get(d) != 'label' or d not in cfg['operating_points']['fixed_fpr_datasets']))
    if bad:
        raise ValueError(f'[stored_generalist_scores] {bad} lack the label design or the fixed false positive rate of the question sets')

def run_path(qcfg: Dict, qset: str, reader: str) -> str:
    return os.path.join(qcfg['runs_dir'], qset, STORED_FOLDER[reader], f"{qcfg['condition']}.jsonl")

def stored_answers(path: str, q: pd.DataFrame, owner: str, folder: str=None) -> np.ndarray:
    got: Dict[str, Tuple[float, int]] = {}
    for r in read_jsonl(path, owner):
        if folder is not None:
            check_stored_artifact(folder, r.get('served_model', ''))
        qid = str(r['question_id'])
        if qid in got:
            raise ValueError(f'[{owner}] question {qid} has 2 stored answers')
        got[qid] = (float(r['p_yes']) if r.get('p_yes') is not None else np.nan, int(r['label']))
    absent = [x for x in q['question_id'] if x not in got]
    if absent:
        raise ValueError(f'[{owner}] {len(absent)} of {len(q)} questions have no stored answer, first {absent[0]}')
    p = np.array([got[x][0] for x in q['question_id']], dtype=np.float64)
    if (np.array([got[x][1] for x in q['question_id']]) != q['label'].to_numpy()).any():
        raise ValueError(f'[{owner}] a stored label differs from the manifest; the answers belong to other questions')
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError(f'[{owner}] a stored probability of Yes is missing or outside 0 and 1')
    return p

def score_matrix(q: pd.DataFrame, p: np.ndarray, case_ids: List[str], findings: List[str]) -> np.ndarray:
    pos, col = ({c: i for i, c in enumerate(case_ids)}, {f: j for j, f in enumerate(findings)})
    rows, cols = (q['case_id'].map(pos), q['finding'].map(col))
    if rows.isna().any() or cols.isna().any():
        raise ValueError('[stored_generalist_scores] a question names a case or a finding outside the references tables')
    out = np.full((len(case_ids), len(findings)), np.nan)
    out[rows.to_numpy(dtype=np.int64), cols.to_numpy(dtype=np.int64)] = p
    return out

def _unit(cfg: Dict, reader: str, qset: str, source: str, target: str):
    qcfg = cfg['datasets']['question_sets']
    out = score_cache_path(cfg, reader, target)
    src = run_path(qcfg, qset, reader)
    params = {'stage': 'stored_generalist_scores', 'version': VERSION, 'reader': reader, 'question_set': qset, 'source': source, 'condition': qcfg['condition'], 'model_provenance': STORED_ARTIFACTS[STORED_FOLDER[reader]], 'answers': content_signature(src), 'manifest': content_signature(manifest_path(qcfg, qset)), 'cases': file_signature(table_path(cfg, target, 'cases')), 'labels': file_signature(table_path(cfg, target, 'labels'))}

    def build():
        q = questions(qcfg, qset, source)
        p = stored_answers(src, q, f'stored_generalist_scores {reader} {qset} {source}', STORED_FOLDER[reader])
        case_ids = read_reference(cfg, target, 'cases')['case_id'].astype(str).tolist()
        findings = list(dict.fromkeys(read_reference(cfg, target, 'labels')['finding'].astype(str)))
        scores = score_matrix(q, p, case_ids, findings)
        write_npz_atomic(out, scores=scores.astype(np.float32), findings=np.array(findings, dtype=object), case_ids=np.array(case_ids, dtype=object))
        append_status(status_path(cfg, 'stored_generalist_scores'), f'{reader} {target}: {len(q)} stored answers on {int(np.isfinite(scores).any(axis=1).sum())} of {len(case_ids)} cases')

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                return z['case_ids'].astype(str).tolist() == read_reference(cfg, target, 'cases')['case_id'].astype(str).tolist()
        except (OSError, KeyError, ValueError):
            return False
    tag = f'stored_generalist_scores_{reader}__{target}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def main_stored_vlm_reads(cfg_path: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    qcfg = cfg['datasets']['question_sets']
    check_stored_config(cfg)
    units, skipped = ([], [])
    targets = [(qs, src, name) for name, (qs, src) in QUESTION_SETS.items()]
    for qset, source, target in targets:
        if not os.path.exists(table_path(cfg, target, 'cases')):
            skipped.append(f'{target}: no references; run main_build_references(cfg, {target!r}) first')
            continue
        for reader in readers_of('vlm38'):
            if not os.path.exists(run_path(qcfg, qset, reader['id'])):
                skipped.append(f"{reader['id']} {qset}: no stored answers at {run_path(qcfg, qset, reader['id'])}")
                continue
            units.append(_unit(cfg, reader['id'], qset, source, target))
    run_build_units(units, '[stored_generalist_scores stored reads]')
    if skipped:
        raise MissingInput(f'[stored_generalist_scores] {len(skipped)} input(s) missing: ' + '; '.join(skipped[:5]))
