"""
encoders/extract_embeddings.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import json
import os
import shutil
from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import file_signature, read_csv_defensively
from data_loader.references import read_reference, table_path
from encoders.cache_utils import absent_images, assert_declared_width, cache_is_current, cached_weights, embedding_cache_path, purge_model_cache
from encoders.panel import encoder_spec
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_npz_atomic
PROJECT = 'Tandem'
VERSION = 1

def image_table(cfg: Dict, dataset: str) -> pd.DataFrame:
    if not os.path.exists(table_path(cfg, dataset, 'cases')):
        raise MissingInput(f'[reader_inputs] no references for {dataset}; run main_build_references(cfg, {dataset!r}) first')
    return read_reference(cfg, dataset, 'images')

def datasets_for_encoder(cfg: Dict, encoder: str) -> List[str]:
    from readers.panel import READERS
    ecfg = cfg['embeddings']
    out: List[str] = []
    for r in READERS:
        if r['encoder'] != encoder or r['tag'] in ('ct', 'ctrl', 'vlm'):
            continue
        if r['tag'] == 'cxr':
            sets = ecfg['datasets']
        elif r['family'] == 'zero_shot':
            sets = cfg['dependence']['datasets'].get(r['tag'], [])
        else:
            sets = ecfg.get('modality_datasets', {}).get(r['tag'], [])
        out += [d for d in sets if d not in out]
    return out

def source_column(cfg: Dict, spec: Dict, dataset: str) -> str:
    if dataset in spec.get('source_columns', {}):
        return spec['source_columns'][dataset]
    if 'source_column' in spec:
        return spec['source_column']
    ecfg = cfg['embeddings']
    return ecfg.get('source_columns', {}).get(dataset, ecfg['source_column'])

def image_rows(cfg: Dict, root: str, spec: Dict, dataset: str) -> Tuple[pd.DataFrame, List[str], Dict]:
    table = image_table(cfg, dataset)
    copy = spec.get('image_tables', {}).get(dataset) or cfg['embeddings'].get('image_tables', {}).get(dataset)
    if not copy:
        column = source_column(cfg, spec, dataset)
        return (table, [os.path.join(root, p) for p in table[column]], {'images': file_signature(table_path(cfg, dataset, 'images')), 'source_column': column})
    index, column = (copy['index'], copy['column'])
    if column in table.columns:
        raise ValueError(f'[reader_inputs] {dataset}: its references image table already holds {column}, so the set takes it through a source column and not through {index}')
    if not os.path.exists(index):
        raise MissingInput(f'[reader_inputs] {dataset}: no index of its stored copy at {index}; prepare its stored copy first')
    idx = read_csv_defensively(index, dtype=str)
    base = os.path.dirname(index)
    if 'case_id' in idx.columns:
        rows = idx[['case_id', 'image_id', column]].reset_index(drop=True)
        unknown = sorted(set(rows['case_id']) - set(table['case_id']))
        if unknown:
            raise ValueError(f'[reader_inputs] {dataset}: {len(unknown)} cases of {index} are not references cases, first {unknown[0]}')
    else:
        rows = table.merge(idx[['image_id', column]], on='image_id', how='left')
        absent = rows[column].isna()
        if absent.any():
            raise MissingInput(f"[reader_inputs] {dataset}: {int(absent.sum())} images have no copy in {index}, first {rows.loc[absent, 'image_id'].iloc[0]}")
    return (rows, [os.path.join(base, p) for p in rows[column]], {'images': file_signature(table_path(cfg, dataset, 'images')), 'copy': file_signature(index), 'source_column': column})
DECODE_MIN_SIDE = 1024

class ImageFiles:

    def __init__(self, paths: List[str]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        from PIL import Image
        with Image.open(self.paths[k]) as im:
            im.draft('RGB', (DECODE_MIN_SIDE, DECODE_MIN_SIDE))
            return (im.convert('RGB'), self.paths[k])

def _collate(batch):
    return ([b[0] for b in batch], [b[1] for b in batch])

def _shard_stamp(path: str) -> str:
    with np.load(path, allow_pickle=True) as z:
        return str(z['params']) if 'params' in z.files else ''

def _shard_rows(n: int, size: int) -> List[slice]:
    return [slice(k, min(k + size, n)) for k in range(0, n, size)]

def _encode_shard(encode_batch: Callable, paths: List[str], batch_size: int, workers: int, label: str, first: bool, dim: int) -> np.ndarray:
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    loader = DataLoader(ImageFiles(paths), batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=_collate)
    out, n_failed = ([], 0)
    for k, (images, files) in enumerate(tqdm(loader, desc=label, unit='batch', leave=False)):
        try:
            out.append(encode_batch(images, files))
        except MissingInput:
            raise
        except Exception as e:
            if first and k == 0:
                raise RuntimeError(f'[reader_inputs] {label}: the first batch failed ({type(e).__name__}: {e}); a first-batch failure is the code path, so nothing is written') from e
            n_failed += 1
            out.append(np.full((len(images), int(dim)), np.nan, dtype=np.float32))
    emb = np.concatenate(out, axis=0).astype(np.float32)
    return emb

def main_extract(cfg_path: str, encoder: str) -> None:
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    root = full['datasets_root']
    spec = encoder_spec(cfg, encoder)
    state: Dict = {}
    weights_before = cached_weights(cfg, spec.get('hf_id'))
    skipped = []

    def encoder_state():
        if 'model' not in state:
            from encoders.image_encoders import gated_access, load_encoder, spec_key, token_holder
            from Inference.gpu_utils import gpu_device
            device = gpu_device(cfg, f'reader_inputs {encoder}')
            try:
                model, processor = load_encoder(encoder, spec_key(spec), token_holder(cfg), device)
            except MissingInput:
                raise
            except Exception as e:
                if gated_access(e):
                    raise MissingInput(f"[reader_inputs {encoder}] gated access to {spec['hf_id']} is not granted for the configured token ({type(e).__name__})") from e
                raise RuntimeError(f'[reader_inputs {encoder}] the encoder failed to load ({type(e).__name__}: {e}); nothing is written') from e
            state.update(model=model, processor=processor, device=device, width_checked=False)
        return state

    def encode_batch(images, files):
        from encoders.image_encoders import encode_with_oom_retry
        st = encoder_state()
        emb = encode_with_oom_retry(encoder, spec, st['model'], st['processor'], images, files, st['device'])
        if not st['width_checked']:
            assert_declared_width(encoder, int(spec['dim']), emb.shape[1])
            st['width_checked'] = True
        return emb
    attempts = []
    for dataset in datasets_for_encoder(cfg, encoder):
        try:
            table, paths, identity = image_rows(cfg, root, spec, dataset)
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
            continue
        ids = table['image_id'].astype(str).tolist()
        out = embedding_cache_path(cfg, encoder, dataset)
        absent = absent_images(out, ids, int(spec['dim']), f'{encoder}|{dataset}', paths)
        if absent:
            skipped.append(f'{dataset}: {len(absent)} of {len(paths)} images are not on this machine, first {absent[0]}')
            continue
        params = {'stage': 'reader_inputs', 'version': VERSION, 'encoder': encoder, 'hf_id': spec['hf_id'], 'type': spec['type'], 'dtype': spec['dtype'], 'dim': int(spec['dim']), 'dataset': dataset, 'decode_min_side': DECODE_MIN_SIDE, **identity}
        params.update({k: spec[k] for k in ('checkpoint', 'hf_revision', 'commit') if k in spec})
        attempts.append((f'reader_inputs_{encoder}__{dataset}', _unit(cfg, encoder, spec, dataset, table, ids, paths, out, params, encode_batch)))
    loaded = False
    try:
        if attempts:
            run_build_units(attempts, f'[reader_inputs {encoder}]')
    finally:
        loaded = bool(state)
        if state:
            from encoders.image_encoders import release_encoders
            state.clear()
            release_encoders()
    if loaded:
        purge_model_cache(cfg, spec['hf_id'], weights_before)
    if skipped:
        raise MissingInput(f'[reader_inputs {encoder}] {len(skipped)} dataset(s) skipped: ' + '; '.join(skipped))

def _unit(cfg: Dict, encoder: str, spec: Dict, dataset: str, table: pd.DataFrame, ids: List[str], paths: List[str], out: str, params: Dict, encode_batch: Callable) -> Callable[[bool], object]:
    ecfg = cfg['embeddings']
    label = f'{encoder}|{dataset}'
    partial = out[:-len('.npz')] + '.partial'
    stamp = json.dumps(params, sort_keys=True)

    def build():
        os.makedirs(partial, exist_ok=True)
        pieces = []
        for k, rows in enumerate(_shard_rows(len(ids), int(ecfg['shard_size']))):
            shard = os.path.join(partial, f'shard_{k:04d}.npz')
            if cache_is_current(shard, ids[rows], int(spec['dim']), f'{label} shard {k}') and _shard_stamp(shard) == stamp:
                with np.load(shard, allow_pickle=True) as z:
                    pieces.append(z['embeddings'])
                continue
            emb = _encode_shard(encode_batch, paths[rows], int(spec.get('batch_size', ecfg['batch_size'])), int(ecfg['num_workers']), f'{label} {k}', k == 0, int(spec['dim']))
            write_npz_atomic(shard, embeddings=emb, image_ids=np.array(ids[rows], dtype=object), params=np.array(stamp))
            pieces.append(emb)
        emb = np.concatenate(pieces, axis=0)
        bad = float((~np.isfinite(emb).all(axis=1)).mean())
        if bad > 0.01:
            raise RuntimeError(f'[reader_inputs] {label}: {bad:.1%} of the rows are not finite, above the 1% that a few unreadable images explain; nothing is written')
        write_npz_atomic(out, embeddings=emb, image_ids=np.array(ids, dtype=object), case_ids=np.array(table['case_id'].astype(str), dtype=object))
        shutil.rmtree(partial, ignore_errors=True)
        append_status(status_path(cfg, 'reader_inputs'), f'{encoder} {dataset}: {emb.shape[0]} images, width {emb.shape[1]}, {bad:.2%} non-finite')

    def valid():
        return cache_is_current(out, ids, int(spec['dim']), label)
    return lambda wait: run_build_unit(cfg, f'reader_inputs_{encoder}__{dataset}', out, params, valid, build, wait=wait)
