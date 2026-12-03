"""
readers_cxr/public.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import re
from typing import Dict, List, Sequence
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.references import table_path
from encoders.extract_embeddings import image_table
from Inference.resume_utils import ClaimedElsewhere, MissingInput, append_status, run_build_unit, run_build_units, status_path, write_npz_atomic
PROJECT = 'Tandem'
VERSION = 1
TXRV_WEIGHTS = {'cxr__txrv_all': 'densenet121-res224-all', 'cxr__txrv_nih': 'densenet121-res224-nih', 'cxr__txrv_pc': 'densenet121-res224-pc', 'cxr__txrv_chex': 'densenet121-res224-chex', 'cxr__txrv_mimic_nb': 'densenet121-res224-mimic_nb', 'cxr__txrv_mimic_ch': 'densenet121-res224-mimic_ch', 'cxr__txrv_rsna': 'densenet121-res224-rsna', 'cxr__txrv_r50_all_512': 'resnet50-res512-all'}
TXRV_OUTPUTS = {'cardiomegaly': ('Cardiomegaly',), 'pleural_effusion': ('Effusion',), 'consolidation': ('Consolidation',), 'atelectasis': ('Atelectasis',), 'pneumothorax': ('Pneumothorax',), 'nodule_mass': ('Nodule', 'Mass', 'Lung Lesion'), 'lung_opacity': ('Lung Opacity',), 'pleural_thickening': ('Pleural_Thickening',), 'infiltration': ('Infiltration',), 'pulmonary_fibrosis': ('Fibrosis',), 'airspace_opacity': ('Lung Opacity', 'Consolidation'), 'fracture': ('Fracture',), 'edema': ('Edema',)}
CHEXZERO_NAMES = {'cardiomegaly': ('cardiomegaly',), 'pleural_effusion': ('pleural effusion',), 'consolidation': ('consolidation',), 'atelectasis': ('atelectasis',), 'pneumothorax': ('pneumothorax',), 'nodule_mass': ('nodule', 'mass', 'lung lesion'), 'lung_opacity': ('lung opacity',), 'pleural_thickening': ('pleural thickening',), 'infiltration': ('infiltration',), 'pulmonary_fibrosis': ('fibrosis',), 'airspace_opacity': ('lung opacity', 'consolidation'), 'fracture': ('fracture',), 'edema': ('edema',)}
CHEXZERO_MEAN, CHEXZERO_STD = (101.48761, 83.43944)

def txrv_finding_scores(outputs: np.ndarray, pathologies: Sequence[str], op_threshs: np.ndarray, findings: Sequence[str]) -> np.ndarray:
    path = list(pathologies)
    out = np.full((outputs.shape[0], len(findings)), np.nan, dtype=np.float32)
    for j, f in enumerate(findings):
        cols = [path.index(p) for p in TXRV_OUTPUTS.get(f, ()) if p in path and np.isfinite(op_threshs[path.index(p)])]
        if cols:
            out[:, j] = np.max(outputs[:, cols], axis=1)
    return out

def load_reader_scores(cfg: Dict, reader: str, dataset: str) -> Dict[str, np.ndarray]:
    path = score_cache_path(cfg, reader, dataset)
    if not os.path.exists(path):
        raise MissingInput(f'no scores of {reader} on {dataset} at {path}; read its scores first')
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

def score_cache_path(cfg: Dict, reader: str, dataset: str) -> str:
    return os.path.join(cfg['scores']['dir'], reader, f'{dataset}.npz')

def per_case(values: np.ndarray, case_ids: np.ndarray):
    order = list(dict.fromkeys(case_ids.tolist()))
    if len(order) == len(case_ids):
        return (values, case_ids)
    frame = pd.DataFrame(values.reshape(len(case_ids), -1))
    frame['case'] = case_ids
    agg = frame.groupby('case', sort=False).max().loc[order]
    return (agg.to_numpy(dtype=np.float64).reshape((len(order),) + values.shape[1:]), np.asarray(order, dtype=str))

def finding_scores(cfg: Dict, reader: str, dataset: str, findings: Sequence[str]) -> Dict[str, np.ndarray]:
    path = score_cache_path(cfg, reader, dataset)
    if not os.path.exists(path):
        raise MissingInput(f'no scores of {reader} on {dataset} at {path}; read its scores or extract its embeddings first')
    F = len(findings)
    with np.load(path, allow_pickle=True) as z:
        case_ids = (z['case_ids'] if 'case_ids' in z.files else z['volume_ids']).astype(str)
        released = np.full(F, np.nan)
        calib = None
        if 'outputs' in z.files:
            scores = txrv_finding_scores(z['outputs'], z['pathologies'].astype(str), z['op_threshs'], findings)
            released[np.isfinite(scores).any(axis=0)] = 0.5
        else:
            names = list(z['findings'].astype(str))
            cols = [names.index(f) if f in names else -1 for f in findings]
            raw = z['scores']
            scores = np.stack([raw[:, c] if c >= 0 else np.full(len(case_ids), np.nan, dtype=np.float32) for c in cols], axis=1)
            if 'calib_scores' in z.files:
                cs = z['calib_scores']
                calib = np.stack([cs[..., c] if c >= 0 else np.full(cs.shape[:2], np.nan, dtype=np.float32) for c in cols], axis=-1)
        degenerate = None
        if 'degenerate' in z.files:
            flags, names = (np.asarray(z['degenerate'], dtype=bool), list(z['findings'].astype(str)))
            degenerate = np.array([bool(flags[names.index(f)] if flags.size == len(names) else flags[0]) if f in names else False for f in findings])
    if len(set(case_ids.tolist())) < len(case_ids):
        if calib is not None:
            raise ValueError(f'[embeddings] {reader} on {dataset}: a cross-fitted head scores single images, but the set has cases with several images')
        scores, case_ids = per_case(scores.astype(np.float64), case_ids)
    return {'scores': scores.astype(np.float64), 'released': released, 'calib': None if calib is None else calib.astype(np.float64), 'case_ids': case_ids, 'degenerate': degenerate}

def chest_readers(cfg: Dict) -> List[Dict]:
    from readers.panel import checkpoint_reader, readers_of
    out = []
    for r in readers_of('cxr'):
        out.append(r)
        if r['id'] == 'cxr__chexzero_ens':
            stems = [os.path.splitext(os.path.basename(c))[0] for c in _chexzero_checkpoints(cfg)]
            out += [checkpoint_reader(r, s, chexzero_run(s)) for s in stems]
    return out
CHEXZERO_NAME = re.compile('^best_(\\d+)_([0-9.eE+-]+)_original_(\\d+)_([0-9.]+)$')

def chexzero_run(stem: str) -> str:
    m = CHEXZERO_NAME.match(stem)
    if not m:
        raise ValueError(f'the CheXzero checkpoint {stem}.pt does not follow the released name best_<batch size>_<learning rate>_original_<step>_<AUROC>.pt, so its training run is unknown')
    return f'chexzero_batch{int(m.group(1))}_lr{float(m.group(2)):g}'

def _gray_batch(paths: List[str]) -> np.ndarray:
    from PIL import Image
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(np.asarray(im.convert('L'), dtype=np.float32))
    return np.stack(out)

def _load_txrv(weights: str, device: str):
    import torch
    import torchxrayvision as xrv
    original = torch.load

    def trusted(*args, **kwargs):
        kwargs['weights_only'] = False
        return original(*args, **kwargs)
    torch.load = trusted
    try:
        model = xrv.models.ResNet(weights=weights) if weights.startswith('resnet') else xrv.models.DenseNet(weights=weights)
    finally:
        torch.load = original
    return model.to(device).eval()

def _txrv_batch(model, gray: np.ndarray, size: int, device: str):
    import torch
    import torchxrayvision as xrv
    x = np.stack([xrv.datasets.XRayResizer(size)(xrv.datasets.XRayCenterCrop()(xrv.datasets.normalize(g, 255)[None])) for g in gray])
    t = torch.from_numpy(x.astype(np.float32)).to(device)
    with torch.no_grad():
        outputs = model(t)
        feats = model.features(t) if isinstance(model, xrv.models.ResNet) else model.features2(t)
    return (outputs.float().cpu().numpy(), feats.float().cpu().numpy())

def _txrv_unit(cfg: Dict, root: str, reader: str, dataset: str, device_state: Dict):
    weights = TXRV_WEIGHTS[reader]
    size = 512 if weights.startswith('resnet') else 224
    column = 'path_512' if size == 512 else 'path_224'
    table = image_table(cfg, dataset)
    paths = [os.path.join(root, p) for p in table[column]]
    out = score_cache_path(cfg, reader, dataset)
    params = {'stage': 'reader_inputs', 'version': VERSION, 'reader': reader, 'weights': weights, 'input': size, 'dataset': dataset, 'source_column': column, 'images': file_signature(table_path(cfg, dataset, 'images'))}

    def build():
        from tqdm import tqdm
        from Inference.gpu_utils import gpu_device, in_halves
        device = gpu_device(cfg, f'reader_inputs {reader}')
        if 'model' not in device_state:
            device_state['model'] = _load_txrv(weights, device)
        model = device_state['model']
        bs = int(cfg['scores']['batch_size'])
        outs, feats = ([], [])
        for k in tqdm(range(0, len(paths), bs), desc=f'{reader}|{dataset}', unit='batch', leave=False):
            gray = _gray_batch(paths[k:k + bs])
            pieces = in_halves(lambda a, b: _txrv_batch(model, gray[a:b], size, device), len(gray), f'reader_inputs {reader}')
            o, f = (np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces]))
            if k == 0:
                trained = np.isfinite(model.op_threshs.cpu().numpy())
                lo, hi = (float(np.min(o[:, trained])), float(np.max(o[:, trained])))
                if lo < 0.0 or hi > 1.0 or (not np.isfinite(f).all()):
                    raise RuntimeError(f'[reader_inputs] {reader}: outputs outside [0, 1] or non-finite features on the first batch; the head differs from the released one')
            outs.append(o)
            feats.append(f)
        write_npz_atomic(out, outputs=np.concatenate(outs).astype(np.float32), features=np.concatenate(feats).astype(np.float32), pathologies=np.array(list(model.pathologies), dtype=object), op_threshs=model.op_threshs.cpu().numpy().astype(np.float32), image_ids=np.array(table['image_id'].astype(str), dtype=object), case_ids=np.array(table['case_id'].astype(str), dtype=object))
        append_status(status_path(cfg, 'reader_inputs'), f'{reader} {dataset}: {len(paths)} images')

    def valid():
        try:
            with np.load(out, allow_pickle=True) as z:
                return np.array_equal(z['image_ids'].astype(str), table['image_id'].astype(str).to_numpy()) and z['outputs'].shape == (len(paths), 18)
        except (OSError, KeyError, ValueError):
            return False
    return lambda wait: run_build_unit(cfg, f'reader_inputs_{reader}__{dataset}', out, params, valid, build, wait=wait)

def _chexzero_checkpoints(cfg: Dict) -> List[str]:
    w = cfg['weights']
    paths = [os.path.join(w['chexzero_dir'], n) for n in sorted(w['chexzero_files'])]
    return [p for p in paths if os.path.isfile(p)]

def fetch_chexzero(cfg: Dict) -> List[str]:
    from Inference.fetch_utils import fetch_gdrive_folder
    w = cfg['weights']
    for name in w['chexzero_files']:
        chexzero_run(os.path.splitext(name)[0])
    fetch_gdrive_folder(w['chexzero_url'], w['chexzero_dir'], list(w['chexzero_files']))
    return _chexzero_checkpoints(cfg)

def chexzero_model(path: str, device: str):
    import open_clip
    import torch
    state = torch.load(path, map_location='cpu')
    state = state.get('state_dict', state) if isinstance(state, dict) else state
    return open_clip.model.build_model_from_openai_state_dict(state, cast_dtype=torch.float32).float().to(device).eval()

def chexzero_scores(model, gray: np.ndarray, findings: Sequence[str], device: str) -> Dict[str, np.ndarray]:
    import open_clip
    import torch
    import torch.nn.functional as F
    x = (np.repeat(gray[:, None], 3, axis=1) - CHEXZERO_MEAN) / CHEXZERO_STD
    with torch.no_grad():
        img = F.normalize(model.encode_image(torch.from_numpy(x.astype(np.float32)).to(device)).float(), dim=-1)
        names = sorted({n for f in findings for n in CHEXZERO_NAMES[f]})
        tokens = open_clip.tokenize([n for n in names] + [f'no {n}' for n in names]).to(device)
        txt = F.normalize(model.encode_text(tokens).float(), dim=-1)
        sim = img @ txt.T
        k = len(names)
        prob = torch.softmax(torch.stack([sim[:, :k], sim[:, k:]], dim=-1), dim=-1)[..., 0].cpu().numpy()
    col = {n: i for i, n in enumerate(names)}
    scores = np.stack([np.max(prob[:, [col[n] for n in CHEXZERO_NAMES[f]]], axis=1) for f in findings], axis=1).astype(np.float32)
    return {'scores': scores, 'features': img.cpu().numpy().astype(np.float32)}

def _chexzero_units(cfg: Dict, root: str, dataset: str, findings: Sequence[str]):
    ckpts = _chexzero_checkpoints(cfg)
    table = image_table(cfg, dataset)
    paths = [os.path.join(root, p) for p in table['path_224']]
    ids = table['image_id'].astype(str).to_numpy()
    attempts = []
    for ck in ckpts:
        reader = f'cxr__chexzero_{os.path.splitext(os.path.basename(ck))[0]}'
        out = score_cache_path(cfg, reader, dataset)
        params = {'stage': 'reader_inputs', 'version': VERSION, 'reader': reader, 'checkpoint': file_signature(ck), 'dataset': dataset, 'findings': list(findings), 'images': file_signature(table_path(cfg, dataset, 'images'))}

        def build(ck=ck, out=out, reader=reader):
            from tqdm import tqdm
            from Inference.gpu_utils import gpu_device
            device = gpu_device(cfg, f'reader_inputs {reader}')
            model = chexzero_model(ck, device)
            bs = int(cfg['scores']['batch_size'])
            parts = [chexzero_scores(model, _gray_batch(paths[k:k + bs]), findings, device) for k in tqdm(range(0, len(paths), bs), desc=f'{reader}|{dataset}', leave=False)]
            write_npz_atomic(out, scores=np.concatenate([p['scores'] for p in parts]), features=np.concatenate([p['features'] for p in parts]), findings=np.array(list(findings), dtype=object), image_ids=np.array(ids, dtype=object), case_ids=np.array(table['case_id'].astype(str), dtype=object))

        def valid(out=out):
            return _ids_match(out, ids)
        attempts.append((f'reader_inputs_{reader}__{dataset}', lambda wait, o=out, p=params, v=valid, b=build, r=reader: run_build_unit(cfg, f'reader_inputs_{r}__{dataset}', o, p, v, b, wait=wait)))
    ens = score_cache_path(cfg, 'cxr__chexzero_ens', dataset)
    members = [score_cache_path(cfg, f'cxr__chexzero_{os.path.splitext(os.path.basename(c))[0]}', dataset) for c in ckpts]

    def build_ens():
        stack = []
        for m in members:
            with np.load(m, allow_pickle=True) as z:
                if not np.array_equal(z['image_ids'].astype(str), ids):
                    raise RuntimeError(f"[reader_inputs] {m}: its images are not the reference table's")
                stack.append(z['scores'])
        write_npz_atomic(ens, scores=np.mean(np.stack(stack), axis=0).astype(np.float32), findings=np.array(list(findings), dtype=object), image_ids=np.array(ids, dtype=object), case_ids=np.array(table['case_id'].astype(str), dtype=object), members=np.array([os.path.basename(c) for c in ckpts], dtype=object))
        append_status(status_path(cfg, 'reader_inputs'), f'cxr__chexzero_ens {dataset}: {len(paths)} images, {len(ckpts)} checkpoints')
    ens_params = {'stage': 'reader_inputs', 'version': VERSION, 'reader': 'cxr__chexzero_ens', 'checkpoints': [file_signature(c) for c in ckpts], 'dataset': dataset, 'findings': list(findings)}

    def ens_attempt(wait):
        if not all((_ids_match(m, ids) for m in members)):
            if not wait:
                raise ClaimedElsewhere(f'the CheXzero checkpoints of {dataset} are not all finished')
            raise MissingInput(f'[reader_inputs] the CheXzero checkpoints of {dataset} did not all finish')
        return run_build_unit(cfg, f'reader_inputs_cxr__chexzero_ens__{dataset}', ens, ens_params, lambda: _ids_match(ens, ids), build_ens, wait=wait)
    attempts.append((f'reader_inputs_cxr__chexzero_ens__{dataset}', ens_attempt))
    return attempts

def _ids_match(path: str, ids: np.ndarray) -> bool:
    try:
        with np.load(path, allow_pickle=True) as z:
            return np.array_equal(z['image_ids'].astype(str), ids)
    except (OSError, KeyError, ValueError):
        return False

def main_cxr_public_reads(cfg_path: str, reader: str) -> None:
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    root = full['datasets_root']
    attempts, skipped, state = ([], [], {})
    if reader == 'cxr__chexzero_ens':
        fetch_chexzero(cfg)
    elif reader not in TXRV_WEIGHTS:
        raise ValueError(f'[reader_inputs] {reader} is not a public chest reader; the readers are {sorted(TXRV_WEIGHTS)} and cxr__chexzero_ens')
    for dataset in cfg['embeddings']['datasets']:
        findings = list(cfg['scores']['findings']) + list(cfg['scores'].get('extra_findings', {}).get(dataset, []))
        try:
            attempts += _chexzero_units(cfg, root, dataset, findings) if reader == 'cxr__chexzero_ens' else [(f'reader_inputs_{reader}__{dataset}', _txrv_unit(cfg, root, reader, dataset, state))]
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
    try:
        if attempts:
            run_build_units(attempts, f'[reader_inputs {reader}]')
    finally:
        if state:
            import gc
            import torch
            state.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if skipped:
        raise MissingInput(f'[reader_inputs {reader}] {len(skipped)} dataset(s) skipped: ' + '; '.join(skipped))
