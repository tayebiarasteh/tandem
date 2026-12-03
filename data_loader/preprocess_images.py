"""
data_loader/preprocess_images.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import glob
import os
from typing import Dict, List
import numpy as np
import pandas as pd
from Inference.resume_utils import MissingInput
IMAGE_DOWNLOADS = ('gleason2019_tiles',)

def _png(arr: np.ndarray, path: str) -> None:
    import cv2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp.png'
    if not cv2.imwrite(tmp, arr):
        raise OSError(f'cv2 could not write {tmp}')
    os.replace(tmp, path)

def tissue_share(rgb: np.ndarray, white: float) -> float:
    return float((rgb.min(axis=-1) < white).mean())

def tile_starts(size: int, tile: int) -> List[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, tile))
    return starts if starts[-1] == size - tile else starts + [size - tile]

def gleason_core(item: Dict, d: Dict, out: str) -> List[Dict]:
    import cv2
    img = cv2.imread(item['path'], cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"[gleason2019_tiles] {item['path']} does not read as an image")
    factor = float(d['source_magnification']) / float(d['target_magnification'])
    small = cv2.resize(img, (int(round(img.shape[1] / factor)), int(round(img.shape[0] / factor))), interpolation=cv2.INTER_AREA)
    t = int(d['tile'])
    rows = []
    for i, y in enumerate(tile_starts(small.shape[0], t)):
        for j, x in enumerate(tile_starts(small.shape[1], t)):
            tile = small[y:y + t, x:x + t]
            share = tissue_share(tile[..., ::-1], float(d['white_level']))
            if share < float(d['min_tissue']):
                continue
            rel = os.path.join('tiles', item['core'], f"{item['core']}__r{i}_c{j}.png")
            _png(tile, os.path.join(out, rel))
            rows.append({'case_id': item['core'], 'image_id': f"{item['core']}__r{i}_c{j}", 'path': rel, 'tissue': round(share, 4), 'y': y, 'x': x})
    return rows

def gleason_items(d: Dict) -> List[Dict]:
    folder = os.path.join(d['dir'], d['images_dir'])
    if not os.path.isdir(folder):
        raise MissingInput(f'[gleason2019_tiles] no core images at {folder}; place the Gleason2019 archive there (the Gleason2019 entry of the download file)')
    return [{'core': os.path.splitext(os.path.basename(p))[0], 'path': p} for p in sorted(glob.glob(os.path.join(folder, f"*{d['image_extension']}")))]
VIEW_CODES = {'399162004': 'CC', '399368009': 'MLO'}

def finish_tiles(rows: pd.DataFrame, items: List[Dict]) -> Dict:
    per_core = rows.groupby('case_id').size() if len(rows) else pd.Series(dtype=int)
    return {'cores': len(items), 'cores_with_tiles': int(per_core.size), 'tiles': int(len(rows)), 'tiles_per_core_median': float(per_core.median()) if per_core.size else 0.0}
