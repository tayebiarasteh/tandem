"""
readers_ct/ct_frozen.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import os
from typing import Dict, List, Tuple
import numpy as np
from config.serde import read_config
from data_loader.build_utils import assign_folds, content_signature, file_signature, read_csv_defensively, require_files
from data_loader.volume_utils import read_oriented, resize_channels, windows_uint8
from encoders.cache_utils import cached_weights, purge_model_cache
from encoders.panel import encoder_spec
from Inference.resume_utils import MissingInput, append_status, read_build_params, run_build_unit, run_build_units, status_path, write_npz_atomic
from readers_ct.ct_data import FINDINGS, adjacent_mean, bhsd_slice_labels, bhsd_volumes, cq500_volumes, rsna_training, scan_labels
from readers_cxr.heads import _select, fit_path, weighted_deviance
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1
READERS = ('ct__ct_b', 'ct__ct_c')
DATASETS = ('rsna_ich', 'bhsd', 'cq500')
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

def _feature_path(cfg: Dict, kind: str, dataset: str, shard: int=-1) -> str:
    base = os.path.join(cfg['ct']['dir'], kind, dataset)
    return os.path.join(base, f'shard_{shard:04d}.npz') if shard >= 0 else f'{base}.npz'

def _digest(values) -> str:
    h = hashlib.blake2b(digest_size=8)
    for v in values:
        h.update(str(v).encode() + b'\x1f')
    return h.hexdigest()

def _dino(cfg: Dict, state: Dict):
    from encoders.image_encoders import load_encoder, spec_key, token_holder
    from Inference.gpu_utils import gpu_device
    if 'model' not in state:
        name = cfg['ct']['ct_b']['encoder']
        state['device'] = gpu_device(cfg, 'operating_points CT-B')
        state['model'], _ = load_encoder(name, spec_key(encoder_spec(cfg, name)), token_holder(cfg), state['device'])
    return (state['model'], state['device'])

def dino_features(model, gray: np.ndarray, device: str, batch: int) -> np.ndarray:
    import torch
    from Inference.gpu_utils import in_halves
    dtype = next(model.parameters()).dtype
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in IMAGENET)

    def run(part: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(part.astype(np.float32) / 255.0)[:, None].repeat(1, 3, 1, 1)
        h = model(pixel_values=((x - mean) / std).to(device=device, dtype=dtype)).last_hidden_state[:, 0, :].float()
        return torch.nn.functional.normalize(h, p=2, dim=-1).cpu().numpy().astype(np.float16)
    out = []
    with torch.no_grad():
        for k in range(0, len(gray), batch):
            part = gray[k:k + batch]
            out += in_halves(lambda a, b: run(part[a:b]), len(part), 'operating_points CT-B')
    return np.concatenate(out)

def _png_brain(path: str, size: int) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.ascontiguousarray(resize_channels(np.asarray(im.convert('RGB'))[..., 0], size))

def _brain(cfg: Dict, hu_path: str) -> np.ndarray:
    c = cfg['ct']
    _, hu = read_oriented(hu_path)
    return np.stack([resize_channels(windows_uint8(s, [c['windows'][0]])[..., 0], int(c['image_size'])) for s in hu])

def _volume_sets(cfg: Dict, dataset: str) -> List[Tuple[str, str]]:
    if dataset == 'bhsd':
        vols = [(v['id'], v['hu']) for v in bhsd_volumes(cfg)]
    else:
        cases, paths = cq500_volumes(cfg)
        vols = [(c, paths[c]) for c in cases if c in paths]
    require_files(f'operating_points {dataset}', *[p for _, p in vols])
    return vols

def _ct_b_units(cfg: Dict, dataset: str, state: Dict) -> List:
    c, b = (cfg['ct'], cfg['ct']['ct_b'])
    spec = encoder_spec(cfg, b['encoder'])
    base = {'stage': 'operating_points', 'version': VERSION, 'reader': 'ct__ct_b', 'encoder': spec['hf_id'], 'dtype': spec['dtype'], 'window': c['windows'][0], 'image_size': int(c['image_size']), 'dataset': dataset}
    units = []
    if dataset == 'rsna_ich':
        slices, _ = rsna_training(cfg)
        n = int(b['shard_size'])
        for k in range(0, len(slices), n):
            rows = slices.iloc[k:k + n]
            out = _feature_path(cfg, 'features_ct_b', dataset, k // n)
            params = {**base, 'shard': k // n, 'sops': _digest(rows['sop'])}

            def build(rows=rows, out=out):
                from concurrent.futures import ThreadPoolExecutor
                paths = [os.path.join(c['rsna_dir'], f) for f in rows['file']]
                require_files(f'operating_points CT-B {dataset}', *paths)
                model, device = _dino(cfg, state)
                size = int(c['image_size'])
                gray = np.empty((len(paths), size, size), dtype=np.uint8)

                def fill(i):
                    gray[i] = _png_brain(paths[i], size)
                with ThreadPoolExecutor(max(1, int(c['num_workers']))) as pool:
                    list(pool.map(fill, range(len(paths))))
                write_npz_atomic(out, features=dino_features(model, gray, device, int(b['batch_size'])), sop=np.array(rows['sop'], dtype=object))
            units.append((out, params, build, len(rows)))
    else:
        vols = _volume_sets(cfg, dataset)
        out = _feature_path(cfg, 'features_ct_b', dataset)
        params = {**base, 'volumes': _digest((f'{k}:{os.path.getsize(p)}' for k, p in vols))}

        def build(vols=vols, out=out):
            model, device = _dino(cfg, state)
            feats, owner, order = ([], [], [])
            for i, (key, path) in enumerate(vols):
                gray = _brain(cfg, path)
                feats.append(dino_features(model, gray, device, int(b['batch_size'])))
                owner += [key] * len(gray)
                order += list(range(len(gray)))
            write_npz_atomic(out, features=np.concatenate(feats), volume=np.array(owner, dtype=object), slice_index=np.array(order))
        units.append((out, params, build, None))
    attempts = []
    for out, params, build, n_rows in units:

        def valid(out=out, n_rows=n_rows):
            try:
                with np.load(out, allow_pickle=True) as z:
                    return n_rows is None or len(z['features']) == n_rows
            except (OSError, KeyError, ValueError):
                return False
        tag = f'operating_points_ct_b__{dataset}__{os.path.basename(out)}'
        attempts.append((tag, lambda wait, tag=tag, out=out, params=params, valid=valid, build=build: run_build_unit(cfg, tag, out, params, valid, build, wait=wait)))
    return attempts

def main_ct_features(cfg_path: str, dataset: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    if dataset not in DATASETS:
        raise KeyError(f'[operating_points] {dataset} is not a head CT set of CT-B')
    state: Dict = {}
    hf_id = encoder_spec(cfg, cfg['ct']['ct_b']['encoder'])['hf_id']
    before = cached_weights(cfg, hf_id)
    loaded = False
    try:
        run_build_units(_ct_b_units(cfg, dataset, state), f'[operating_points CT-B {dataset}]')
    finally:
        loaded = 'model' in state
        _release(state)
    if loaded:
        purge_model_cache(cfg, hf_id, before)

def _release(state: Dict) -> None:
    import gc
    import torch
    from encoders.image_encoders import release_encoders
    state.clear()
    release_encoders()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _ct_fm(cfg: Dict, state: Dict):
    if 'model' in state:
        return (state['model'], state['transform'], state['device'])
    try:
        from lighter_zoo import SegResEncoder
        from monai.transforms import Compose, CropForeground, EnsureType, LoadImage, Orientation, ScaleIntensityRange
    except ImportError as e:
        raise MissingInput(f'[operating_points] CT-C needs monai and lighter_zoo in the environment ({e})') from e
    cc = cfg['ct']['ct_c']
    lo, hi = (float(v) for v in cc['hu_range'])
    state['transform'] = Compose([LoadImage(ensure_channel_first=True), EnsureType(), Orientation(axcodes=cc['orientation']), ScaleIntensityRange(a_min=lo, a_max=hi, b_min=0.0, b_max=1.0, clip=True), CropForeground()])
    from Inference.gpu_utils import gpu_device
    state['device'] = gpu_device(cfg, 'operating_points CT-C')
    from Inference.hub_utils import hub_load
    state['model'] = hub_load(lambda local: SegResEncoder.from_pretrained(cc['hf_id'], local_files_only=local)).to(state['device']).eval()
    return (state['model'], state['transform'], state['device'])

def ct_fm_embedding(model, tensor, device: str) -> np.ndarray:
    import torch
    with torch.no_grad():
        out = model(tensor.unsqueeze(0).to(device))[-1]
        return torch.nn.functional.adaptive_avg_pool3d(out, 1).flatten().float().cpu().numpy()

def normalized_ct_fm(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 512 or (not np.isfinite(features).all()):
        raise ValueError(f'CT-FM expects finite vectors of width 512, received {features.shape}')
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)

def rsna_volumes(cfg: Dict, series: List[str]) -> Tuple[str, Dict[str, Tuple[str, int]]]:
    index = os.path.join(cfg['ct']['rsna_dir'], 'volumes_hu.csv')
    if not os.path.exists(index):
        raise MissingInput(f"[operating_points] no RSNA HU volumes at {index}; run main_preprocess_download(cfg, 'rsna_ich') and move its output there")
    t = read_csv_defensively(index, dtype={'series': str, 'file': str})
    by = {r['series']: (os.path.join(cfg['ct']['rsna_dir'], r['file']), int(r['wrap_fixed'])) for r in t.to_dict(orient='records')}
    missing = [s for s in series if s not in by]
    if missing:
        raise ValueError(f'[operating_points] {len(missing)} RSNA training series have no HU volume in {index}, the first {missing[0]}; prepare the RSNA HU volumes again')
    return (index, by)

def _ct_c_units(cfg: Dict, dataset: str, state: Dict) -> List:
    cc = cfg['ct']['ct_c']
    base = {'stage': 'operating_points', 'version': VERSION, 'reader': 'ct__ct_c', 'model': cc['hf_id'], 'hu_range': [float(v) for v in cc['hu_range']], 'orientation': cc['orientation'], 'dataset': dataset}
    units = []
    if dataset == 'rsna_ich':
        slices, labels = rsna_training(cfg)
        scans, _ = scan_labels(slices, labels)
        index, volumes = rsna_volumes(cfg, scans['series'].tolist())
        n = int(cc['shard_size'])
        for k in range(0, len(scans), n):
            series = scans['series'].iloc[k:k + n].tolist()
            out = _feature_path(cfg, 'embeddings_ct_c', dataset, k // n)
            params = {**base, 'shard': k // n, 'series': _digest(series), 'volumes': file_signature(index)}

            def build(series=series, out=out):
                require_files(f'operating_points CT-C {dataset}', *[volumes[s][0] for s in series])
                model, transform, device = _ct_fm(cfg, state)
                emb = [ct_fm_embedding(model, transform(volumes[s][0]), device) for s in series]
                write_npz_atomic(out, embeddings=np.stack(emb).astype(np.float32), series=np.array(series, dtype=object), wrap_fixed=sum((volumes[s][1] for s in series)))
            units.append((out, params, build, len(series)))
    else:
        vols = _volume_sets(cfg, dataset)
        out = _feature_path(cfg, 'embeddings_ct_c', dataset)
        params = {**base, 'volumes': _digest((f'{k}:{os.path.getsize(p)}' for k, p in vols))}

        def build(vols=vols, out=out):
            model, transform, device = _ct_fm(cfg, state)
            write_npz_atomic(out, embeddings=np.stack([ct_fm_embedding(model, transform(p), device) for _, p in vols]).astype(np.float32), volume=np.array([k for k, _ in vols], dtype=object))
        units.append((out, params, build, len(vols)))
    attempts = []
    for out, params, build, n_rows in units:

        def valid(out=out, n_rows=n_rows):
            try:
                with np.load(out, allow_pickle=True) as z:
                    return len(z['embeddings']) == n_rows
            except (OSError, KeyError, ValueError):
                return False
        tag = f'operating_points_ct_c__{dataset}__{os.path.basename(out)}'
        attempts.append((tag, lambda wait, tag=tag, out=out, params=params, valid=valid, build=build: run_build_unit(cfg, tag, out, params, valid, build, wait=wait)))
    return attempts

def main_ct_fm_embed(cfg_path: str, dataset: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    if dataset not in DATASETS:
        raise KeyError(f'[operating_points] {dataset} is not a head CT set of CT-C')
    state: Dict = {}
    before = cached_weights(cfg, cfg['ct']['ct_c']['hf_id'])
    loaded = False
    try:
        run_build_units(_ct_c_units(cfg, dataset, state), f'[operating_points CT-C {dataset}]')
    finally:
        loaded = 'model' in state
        _release(state)
    if loaded:
        purge_model_cache(cfg, cfg['ct']['ct_c']['hf_id'], before)

def shard_paths(cfg: Dict, kind: str, n_rows: int) -> List[str]:
    size = int(cfg['ct']['ct_b' if kind == 'features_ct_b' else 'ct_c']['shard_size'])
    return [_feature_path(cfg, kind, 'rsna_ich', k) for k in range(-(-int(n_rows) // size))]

def _rsna_rows(cfg: Dict, reader: str) -> List[str]:
    slices, labels = rsna_training(cfg)
    return slices['sop'].tolist() if reader == 'ct__ct_b' else scan_labels(slices, labels)[0]['series'].tolist()

def _load_shards(cfg: Dict, kind: str, key: str, column: str, expected: List[str]) -> np.ndarray:
    parts, ids = ([], [])
    for path in shard_paths(cfg, kind, len(expected)):
        if not os.path.exists(path):
            raise MissingInput(f'[operating_points] the RSNA {kind} lack {os.path.basename(path)}; run main_operating_points first')
        with np.load(path, allow_pickle=True) as z:
            parts.append(z[key])
            ids += list(z[column].astype(str))
    if ids != list(expected):
        raise MissingInput(f'[operating_points] the RSNA {kind} cover {len(ids)} of {len(expected)} rows or another order; run main_operating_points again')
    return np.concatenate(parts).astype(np.float32)

def _training_data(cfg: Dict, reader: str) -> Dict:
    slices, labels = rsna_training(cfg)
    if reader == 'ct__ct_b':
        X = adjacent_mean(_load_shards(cfg, 'features_ct_b', 'features', 'sop', slices['sop'].tolist()), slices['series'].to_numpy())
        with np.load(_feature_path(cfg, 'features_ct_b', 'bhsd'), allow_pickle=True) as z:
            vol, Xv = (z['volume'].astype(str), adjacent_mean(z['features'], z['volume'].astype(str)))
        yv = np.concatenate([bhsd_slice_labels(read_oriented(v['label'])[1], cfg['ct']['bhsd_labels']) for v in bhsd_volumes(cfg)])
        if len(yv) != len(Xv) or list(dict.fromkeys(vol)) != [v['id'] for v in bhsd_volumes(cfg)]:
            raise ValueError('[operating_points] the BHSD features and the BHSD label volumes differ in their slices')
        return {'X': X, 'y': labels, 'X_val': Xv, 'y_val': yv, 'fold': None}
    scans, y = scan_labels(slices, labels)
    X = normalized_ct_fm(_load_shards(cfg, 'embeddings_ct_c', 'embeddings', 'series', scans['series'].tolist()))
    fold = assign_folds(scans['patient'].tolist(), int(cfg['ct']['head_folds']), 0)
    return {'X': X, 'y': y, 'X_val': None, 'y_val': None, 'fold': np.asarray(fold)}

def choose_head(X: np.ndarray, y: np.ndarray, hcfg: Dict, threads: int, X_val=None, y_val=None, fold=None) -> Dict[str, np.ndarray]:
    lambdas = [float(v) for v in hcfg['lambdas']]
    args = (lambdas, int(hcfg['max_iter']), float(hcfg['tol']), str(hcfg['solver']))
    full = fit_path(X, y, np.arange(len(y)), *args, threads=threads)
    if fold is None:
        dev = weighted_deviance(y_val, X_val @ full['coef'].T + full['intercept'])[None]
    else:
        dev = np.full((int(fold.max()) + 1, len(lambdas)), np.nan)
        for k in range(len(dev)):
            path = fit_path(X, y, np.flatnonzero(fold != k), *args, threads=threads)
            rows = np.flatnonzero(fold == k)
            dev[k] = weighted_deviance(y[rows], X[rows] @ path['coef'].T + path['intercept'])
    pick = _select(-dev, lambdas)
    if pick < 0:
        raise ValueError('no penalty gives a finite validation loss; the head cannot be chosen')
    return {'coef': full['coef'][pick], 'intercept': float(full['intercept'][pick]), 'lambda': lambdas[pick], 'deviance': dev, 'lambdas': np.array(lambdas), 'n_iter': full['n_iter']}

def _head_path(cfg: Dict, reader: str, finding: str) -> str:
    return os.path.join(cfg['ct']['dir'], 'heads', reader, f'{finding}.npz')

def _inputs(cfg: Dict, reader: str) -> Dict:
    kind = 'features_ct_b' if reader == 'ct__ct_b' else 'embeddings_ct_c'
    out = {os.path.basename(p): read_build_params(p) if os.path.exists(p) else None for p in shard_paths(cfg, kind, len(_rsna_rows(cfg, reader)))}
    if reader == 'ct__ct_b':
        p = _feature_path(cfg, kind, 'bhsd')
        out['bhsd'] = read_build_params(p) if os.path.exists(p) else None
    return out

def _score(cfg: Dict, reader: str, dataset: str, heads: Dict[str, Dict]) -> Dict[str, np.ndarray]:
    W = np.stack([heads[f]['coef'] for f in FINDINGS], axis=1)
    b = np.array([heads[f]['intercept'] for f in FINDINGS])
    kind = 'features_ct_b' if reader == 'ct__ct_b' else 'embeddings_ct_c'
    with np.load(_feature_path(cfg, kind, dataset), allow_pickle=True) as z:
        if reader == 'ct__ct_b':
            owner = z['volume'].astype(str)
            logits = adjacent_mean(z['features'], owner) @ W + b
            keys = list(dict.fromkeys(owner))
            scan = np.stack([logits[owner == k].max(axis=0) for k in keys])
            extra = {'slice_scores': logits.astype(np.float32), 'slice_volume': owner}
        else:
            keys = list(z['volume'].astype(str))
            scan = normalized_ct_fm(z['embeddings']).astype(np.float64) @ W + b
            extra = {}
    if dataset == 'bhsd':
        return {'scores': scan.astype(np.float32), 'findings': np.array(FINDINGS, dtype=object), 'volume_ids': np.array(keys, dtype=object), **extra}
    cases, _ = cq500_volumes(cfg)
    pos = {k: i for i, k in enumerate(keys)}
    scores = np.full((len(cases), len(FINDINGS)), np.nan, dtype=np.float32)
    for i, case in enumerate(cases):
        if case in pos:
            scores[i] = scan[pos[case]]
    return {'scores': scores, 'findings': np.array(FINDINGS, dtype=object), 'case_ids': np.array(cases, dtype=object), **extra}

def main_ct_head(cfg_path: str, reader: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    if reader not in READERS:
        raise KeyError(f'[operating_points] {reader} is not a head reader of head CT; the readers are {READERS}')
    hcfg = cfg['heads']
    threads = len(os.sched_getaffinity(0))
    inputs = _inputs(cfg, reader)
    absent = [k for k, v in inputs.items() if v is None]
    if absent:
        line = 'main_ct_features' if reader == 'ct__ct_b' else 'main_ct_fm_embed'
        raise MissingInput(f'[operating_points {reader}] {len(absent)} feature file(s) are missing, first {absent[0]}; run the {line} lines first')
    state: Dict = {}

    def data():
        if 'd' not in state:
            state['d'] = _training_data(cfg, reader)
            n, d = state['d']['X'].shape
        return state['d']
    attempts = []
    for j, f in enumerate(FINDINGS):
        out = _head_path(cfg, reader, f)
        params = {'stage': 'operating_points', 'version': VERSION + int(reader == 'ct__ct_c'), 'reader': reader, 'finding': f, 'inputs': inputs, 'slices': content_signature(os.path.join(cfg['ct']['rsna_dir'], 'slices.csv')), 'lambdas': [float(v) for v in hcfg['lambdas']], 'solver': hcfg['solver'], 'max_iter': int(hcfg['max_iter']), 'tol': float(hcfg['tol']), 'folds': int(cfg['ct']['head_folds']) if reader == 'ct__ct_c' else None}

        def build(j=j, out=out, f=f):
            d = data()
            h = choose_head(d['X'], d['y'][:, j], hcfg, threads, None if d['X_val'] is None else d['X_val'], None if d['y_val'] is None else d['y_val'][:, j], d['fold'])
            write_npz_atomic(out, **h)
            append_status(status_path(cfg, 'operating_points'), f"{reader} {f}: penalty {h['lambda']:g}")

        def valid(out=out):
            return os.path.exists(out)
        tag = f'operating_points_head__{reader}__{f}'
        attempts.append((tag, lambda wait, tag=tag, out=out, params=params, valid=valid, build=build: run_build_unit(cfg, tag, out, params, valid, build, wait=wait)))
    run_build_units(attempts, f'[operating_points heads {reader}]')
    state.clear()
    skipped, scoring = ([], [])
    for dataset in ('bhsd', 'cq500'):
        kind = 'features_ct_b' if reader == 'ct__ct_b' else 'embeddings_ct_c'
        if not os.path.exists(_feature_path(cfg, kind, dataset)):
            skipped.append(f'{dataset}: no {kind}; run main_operating_points first')
            continue
        out = score_cache_path(cfg, reader, dataset)
        params = {'stage': 'operating_points', 'version': VERSION + int(reader == 'ct__ct_c'), 'reader': reader, 'dataset': dataset, 'heads': {f: read_build_params(_head_path(cfg, reader, f)) for f in FINDINGS}, 'features': read_build_params(_feature_path(cfg, kind, dataset))}

        def build(dataset=dataset, out=out):
            heads = {}
            for f in FINDINGS:
                with np.load(_head_path(cfg, reader, f), allow_pickle=True) as z:
                    heads[f] = {'coef': z['coef'], 'intercept': float(z['intercept'])}
            write_npz_atomic(out, **_score(cfg, reader, dataset, heads))
            append_status(status_path(cfg, 'operating_points'), f'{reader} {dataset}: scores written')

        def valid(out=out):
            return os.path.exists(out)
        tag = f'operating_points_score__{reader}__{dataset}'
        scoring.append((tag, lambda wait, tag=tag, out=out, params=params, valid=valid, build=build: run_build_unit(cfg, tag, out, params, valid, build, wait=wait)))
    run_build_units(scoring, f'[operating_points scores {reader}]')
    if skipped:
        raise MissingInput(f'[operating_points {reader}] ' + '; '.join(skipped))
