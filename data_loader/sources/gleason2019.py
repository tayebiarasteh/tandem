"""
data_loader/sources/gleason2019.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import re
from typing import Dict, List
import numpy as np
import pandas as pd
from data_loader.build_utils import long_reads, rel_to_root
from data_loader.findings import GLEASON_4_5

def inputs(dcfg: Dict) -> List[str]:
    return [os.path.join(dcfg['dir'], d) for d in dcfg['map_dirs']]

def _core(name: str, suffix: str, pattern: re.Pattern) -> str:
    stem = name[:-len(suffix)] if name.endswith(suffix) else None
    if stem is None or not pattern.match(stem):
        raise ValueError(f'[gleason2019] the map {name} does not follow the naming of the challenge')
    return stem

def build(dcfg: Dict, rcfg: Dict, root: str) -> Dict[str, pd.DataFrame]:
    from PIL import Image
    from tqdm import tqdm
    owner = 'gleason2019'
    allowed, present = ({int(v) for v in dcfg['map_values']}, {int(v) for v in dcfg['pattern_values']})
    pattern = re.compile(dcfg['core_pattern'])
    rows = []
    for slot, d in enumerate(dcfg['map_dirs']):
        folder = os.path.join(dcfg['dir'], d)
        names = sorted((n for n in os.listdir(folder) if n.endswith(dcfg['map_suffix'])))
        for n in tqdm(names, desc=f'[{owner}] {d}', unit='map', leave=False):
            with Image.open(os.path.join(folder, n)) as im:
                values = set(np.unique(np.asarray(im)).tolist())
            if not values <= allowed:
                raise ValueError(f'[{owner}] {d}/{n} has values {sorted(values - allowed)} outside the documented {sorted(allowed)}')
            rows.append({'case_id': _core(n, dcfg['map_suffix'], pattern), 'slot': slot, 'reader': d, 'call': int(bool(values & present))})
    t = pd.DataFrame(rows)
    per_core = t.groupby('case_id').size()
    ids = sorted(per_core.index)
    image_paths = [os.path.join(dcfg['dir'], dcfg['images_dir'], f"{c}{dcfg['image_extension']}") for c in ids]
    have = [os.path.exists(p) for p in image_paths]
    cases = pd.DataFrame({'case_id': ids, 'group_id': ids, 'patient_id': ids, 'n_maps': per_core.loc[ids].to_numpy()})
    images = pd.DataFrame({'case_id': [c for c, h in zip(ids, have) if h], 'image_id': [c for c, h in zip(ids, have) if h], 'view': '', 'path_core': [rel_to_root(p, root) for p, h in zip(image_paths, have) if h]})
    reads = long_reads(t['case_id'].tolist(), t['slot'].tolist(), t['reader'].tolist(), {GLEASON_4_5: t['call'].to_numpy()})
    return {'cases': cases, 'images': images, 'reads': reads}
