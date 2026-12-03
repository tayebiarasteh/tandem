"""
analysis/case_resampling.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from analysis.local_validation import _signature
from analysis.operating_points import dataset_references
from analysis.pair_cells import aa_cells
from Inference.resume_utils import write_json_atomic, write_npz_atomic
from Inference.stats_utils import BOOT_SEED, N_BOOT, cluster_weights, log_odds_ratio
VERSION = 1

def pair_tensor(first, second, exposure):
    valid = np.isfinite(first) & np.isfinite(second)
    a, b = (first == 0, second == 0)
    return np.stack([a & b, a & ~b, ~a & b, ~a & ~b], axis=-1) * (exposure[:, None] * valid)[..., None]

def bootstrapped_pairs(cfg, root, dataset, table, directory):
    table = table.reset_index(drop=True)
    assert not table.duplicated(['finding', 'first', 'second']).any()
    refs = dataset_references(cfg, dataset)
    W = cluster_weights(refs['groups'], N_BOOT, BOOT_SEED, dtype=np.float64)
    resample_hash = hashlib.sha256(W.tobytes()).hexdigest()
    readers = sorted(set(table['first']) | set(table['second']))
    calls = {}
    paths = sorted((root / 'references' / dataset).glob('*.csv'))
    for reader in readers:
        path = root / 'operating_points' / dataset / f'{reader}.npz'
        paths.append(path)
        with np.load(path, allow_pickle=True) as z:
            np.testing.assert_array_equal(z['case_ids'].astype(str), refs['case_ids'])
            k = list(z['rules'].astype(str)).index('spec')
            calls[reader] = dict(findings=list(z['findings'].astype(str)), calls=z['calls'][k].astype(float))
    dependencies = {name: _signature(Path(__file__).parents[1] / name) for name in ['analysis/case_resampling.py', 'analysis/pair_cells.py', 'analysis/operating_points.py', 'analysis/designs.py', 'Inference/stats_utils.py']}
    parameters = dict(version=VERSION, n_boot=N_BOOT, seed=BOOT_SEED, resample_hash=resample_hash, inputs={str(p.relative_to(root)): _signature(p) for p in paths}, dependencies=dependencies, design=refs['design'], min_reads=cfg['dependence']['min_reads'])
    directory.mkdir(parents=True, exist_ok=True)
    output = np.empty((len(table), N_BOOT), dtype=float)
    for finding, block in tqdm(table.groupby('finding', sort=True), desc=f'Case ORs {dataset}'):
        target, meta = (directory / f'{finding}.npz', directory / f'{finding}.json')
        selected = block[['first', 'second', 'value']].reset_index(drop=True)
        params = dict(parameters, pairs=hashlib.sha256(pd.util.hash_pandas_object(selected, index=False).values.tobytes()).hexdigest())
        if target.exists() and meta.exists():
            record = json.loads(meta.read_text())
            if record['parameters'] == params and record['sha256'] == _signature(target):
                with np.load(target, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['first'], block['first'])
                    np.testing.assert_array_equal(z['second'], block['second'])
                    output[block.index] = z['boot']
                continue
        per = refs['per'][finding]
        positive = per['pos'] > 0
        exposure, weights = (per['pos'][positive].astype(float), W[:, positive])
        values = np.empty(len(block))
        boot = np.empty((len(block), N_BOOT))
        n_positive = np.empty(len(block), int)
        rows = list(block.itertuples())
        for start in tqdm(range(0, len(rows), 128), desc=f'{finding} pair blocks', leave=False):
            batch = rows[start:start + 128]
            first = np.column_stack([calls[r.first]['calls'][positive, calls[r.first]['findings'].index(finding)] for r in batch])
            second = np.column_stack([calls[r.second]['calls'][positive, calls[r.second]['findings'].index(finding)] for r in batch])
            cells = pair_tensor(first, second, exposure)
            point = cells.sum(axis=0)
            values[start:start + len(batch)] = log_odds_ratio(*point.T)[0]
            n_positive[start:start + len(batch)] = (cells.sum(axis=-1) > 0).sum(axis=0)
            totals = (weights @ cells.reshape(len(exposure), -1)).reshape(N_BOOT, len(batch), 4)
            b = log_odds_ratio(*np.moveaxis(totals, -1, 0))[0]
            b[totals.sum(axis=-1) == 0] = np.nan
            boot[start:start + len(batch)] = b.T
        np.testing.assert_allclose(values, block.value, rtol=2e-10, atol=2e-12)
        assert (n_positive >= int(cfg['dependence']['min_positive_cases'])).all()
        for index in sorted(set([0, len(rows) // 2, len(rows) - 1])):
            r = rows[index]
            a = calls[r.first]['calls'][:, calls[r.first]['findings'].index(finding)]
            b = calls[r.second]['calls'][:, calls[r.second]['findings'].index(finding)]
            cells = aa_cells(per['H'], a, b, refs['design'], per['label'])[:, :4]
            direct = W[:, positive] @ cells[positive].astype(float)
            expected = log_odds_ratio(*direct.T)[0]
            expected[direct.sum(axis=1) == 0] = np.nan
            np.testing.assert_allclose(boot[index], expected, rtol=0, atol=0, equal_nan=True)
        write_npz_atomic(str(target), first=block['first'].to_numpy(str), second=block['second'].to_numpy(str), point=values, boot=boot, n_positive=n_positive, resample_hash=np.array(resample_hash))
        write_json_atomic(str(meta), dict(parameters=params, sha256=_signature(target)))
        output[block.index] = boot
    return (output, resample_hash)
