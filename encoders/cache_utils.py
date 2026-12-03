"""
encoders/cache_utils.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import gc
import os
import shutil
from typing import Dict, List, Optional, Tuple
import numpy as np
from Inference.resume_utils import MissingInput

def embedding_cache_path(cfg: Dict, encoder: str, dataset: str) -> str:
    return os.path.join(cfg['embeddings']['dir'], encoder, f'{dataset}.npz')

def npz_member_shape(npz_path: str, member: str) -> Optional[tuple]:
    import zipfile
    from numpy.lib import format as npformat
    try:
        with zipfile.ZipFile(npz_path) as zf:
            name = member if member in zf.namelist() else member + '.npy'
            with zf.open(name) as f:
                version = npformat.read_magic(f)
                if version == (1, 0):
                    return npformat.read_array_header_1_0(f)[0]
                if version == (2, 0):
                    return npformat.read_array_header_2_0(f)[0]
    except Exception:
        return None
    return None

def cache_is_current(npz_path: str, expected_ids: List[str], expected_dim: int, label: str='') -> bool:
    if not os.path.exists(npz_path):
        return False
    try:
        shape = npz_member_shape(npz_path, 'embeddings')
        if shape is None:
            with np.load(npz_path, allow_pickle=True) as z:
                shape = z['embeddings'].shape
        if len(shape) != 2 or int(shape[0]) != len(expected_ids):
            return False
        if expected_dim and int(shape[1]) != int(expected_dim):
            return False
        with np.load(npz_path, allow_pickle=True) as z:
            ids = z['image_ids'].astype(str)
            finite = bool((~np.isfinite(z['embeddings']).all(axis=1)).mean() <= 0.01)
        if not np.array_equal(ids, np.asarray([str(i) for i in expected_ids], dtype=str)):
            return False
        if not finite:
            return False
        return True
    except Exception:
        return False

def absent_images(npz_path: str, expected_ids: List[str], expected_dim: int, label: str, images: List[str]) -> List[str]:
    if cache_is_current(npz_path, expected_ids, expected_dim, label):
        return []
    return [p for p in images if not os.path.exists(p)]

def assert_declared_width(encoder: str, declared: int, got: int) -> None:
    if declared and int(got) != int(declared):
        raise RuntimeError(f"[extract] {encoder}: the encoder returned {int(got)}-dim vectors while the panel declares {int(declared)}. Read the width from the checkpoint's config, correct config.yaml, and check that the tower kept its projection and its weights.")

def load_embedding_cache(cfg: Dict, encoder: str, dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = embedding_cache_path(cfg, encoder, dataset)
    if not os.path.exists(path):
        raise MissingInput(f'no embedding cache for ({encoder}, {dataset}) at {path}; extract the embeddings of {encoder} first.')
    with np.load(path, allow_pickle=True) as z:
        return (z['embeddings'].astype(np.float32, copy=False), z['image_ids'].astype(str), z['case_ids'].astype(str))

def hub_folder(cfg: Dict, hf_id: str) -> str:
    try:
        from huggingface_hub import repo_folder_name
        name = repo_folder_name(repo_id=hf_id, repo_type='model')
    except Exception:
        name = 'models--' + hf_id.replace('/', '--')
    return os.path.join(cfg['embeddings']['hf_cache_dir'], name)
WEIGHT_SUFFIXES = ('.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.msgpack', '.h5')

def cached_weights(cfg: Dict, hf_id: Optional[str]) -> Optional[set]:
    if not hf_id or os.path.isdir(hf_id):
        return set()
    folder = hub_folder(cfg, hf_id)
    if not os.path.isdir(folder):
        return None
    return {os.path.relpath(os.path.join(r, f), folder) for r, _, fs in os.walk(os.path.join(folder, 'snapshots')) for f in fs if f.endswith(WEIGHT_SUFFIXES)}

def purge_model_cache(cfg: Dict, hf_id: Optional[str], before: Optional[set]) -> None:
    if not cfg['embeddings'].get('purge_hf_cache_after_use', False) or not hf_id or os.path.isdir(hf_id):
        return
    folder = hub_folder(cfg, hf_id)
    if not os.path.isdir(folder):
        return
    new = sorted((cached_weights(cfg, hf_id) or set()) - (before or set()))
    if before is not None and (not new):
        return
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        if before is None:
            shutil.rmtree(folder)
        else:
            for rel in new:
                link = os.path.join(folder, rel)
                blob = os.path.realpath(link)
                os.remove(link)
                if blob != os.path.abspath(link) and os.path.exists(blob):
                    os.remove(blob)
    except OSError:
        pass
