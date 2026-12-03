"""
analysis/pair_cells.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

from itertools import combinations
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
from analysis.designs import DESIGNS, check_design, reference_value
CELLS = ('miss_both', 'miss_first', 'miss_second', 'miss_neither', 'fc_both', 'fc_first', 'fc_second', 'fc_neither')

def _add(cells: np.ndarray, ok: np.ndarray, ref: np.ndarray, first: np.ndarray, second: np.ndarray) -> None:
    pos, neg = (ok & (ref == 1), ok & (ref == 0))
    a, b = (first == 1, second == 1)
    cells[:, 0] += pos & ~a & ~b
    cells[:, 1] += pos & ~a & b
    cells[:, 2] += pos & a & ~b
    cells[:, 3] += pos & a & b
    cells[:, 4] += neg & a & b
    cells[:, 5] += neg & a & ~b
    cells[:, 6] += neg & ~a & b
    cells[:, 7] += neg & ~a & ~b

def member_cells(H: np.ndarray, first: np.ndarray, second: np.ndarray, exclude: Iterable[int], design: str, label: Optional[np.ndarray]=None) -> np.ndarray:
    check_design(design)
    size, rule, fsize, frule, is_label = DESIGNS[design]
    n = len(first)
    cells = np.zeros((n, 8), dtype=np.int64)
    valid = np.isfinite(first) & np.isfinite(second)
    if is_label:
        if label is None:
            raise ValueError(f'the design {design} needs the fixed label')
        ok = valid & np.isfinite(label)
        _add(cells, ok, label, first, second)
        return cells
    avail = np.isfinite(H)
    pool = [s for s in range(H.shape[1]) if s not in set(exclude)]
    for draw in combinations(pool, size):
        ok = valid & avail[:, list(draw)].all(axis=1)
        if ok.any():
            ref = reference_value(np.where(ok[:, None], H[:, list(draw)], 0.0), rule)
            _add(cells, ok & np.isfinite(ref), ref, first, second)
    if fsize:
        remaining = avail[:, pool].sum(axis=1) if pool else np.zeros(n, dtype=np.int64)
        for draw in combinations(pool, fsize):
            ok = valid & avail[:, list(draw)].all(axis=1) & (remaining == fsize)
            if ok.any():
                ref = reference_value(np.where(ok[:, None], H[:, list(draw)], 0.0), frule)
                _add(cells, ok & np.isfinite(ref), ref, first, second)
    return cells

def hh_cells(H: np.ndarray, design: str, label: Optional[np.ndarray]=None) -> Dict[Tuple[int, int], np.ndarray]:
    return {(a, b): member_cells(H, H[:, a], H[:, b], (a, b), design, label) for a, b in combinations(range(H.shape[1]), 2)}

def symmetric_cells(cells: np.ndarray) -> np.ndarray:
    cells = np.asarray(cells, dtype=np.float64)
    if cells.shape[-1] % 4:
        raise ValueError('Expected four-cell blocks')
    out = cells.copy()
    out[..., 1::4] = out[..., 2::4] = (cells[..., 1::4] + cells[..., 2::4]) / 2.0
    return out

def pooled_hh_cells(H: np.ndarray, design: str, label: Optional[np.ndarray]=None) -> np.ndarray:
    slots = hh_cells(H, design, label)
    total = sum(slots.values()) if slots else np.zeros((len(H), 8), dtype=np.int64)
    return symmetric_cells(total)

def ha_cells(H: np.ndarray, ai: np.ndarray, design: str, label: Optional[np.ndarray]=None) -> np.ndarray:
    total = np.zeros((len(ai), 8), dtype=np.int64)
    for h in range(H.shape[1]):
        total += member_cells(H, ai, H[:, h], (h,), design, label)
    return total

def aa_cells(H: np.ndarray, first: np.ndarray, second: np.ndarray, design: str, label: Optional[np.ndarray]=None) -> np.ndarray:
    return member_cells(H, first, second, (), design, label)

def single_cells(H: np.ndarray, calls: np.ndarray, design: str, label: Optional[np.ndarray]=None) -> np.ndarray:
    return member_cells(H, calls, calls, (), design, label)

def human_single_cells(H: np.ndarray, design: str, label: Optional[np.ndarray]=None) -> np.ndarray:
    total = np.zeros((H.shape[0], 8), dtype=np.int64)
    for h in range(H.shape[1]):
        total += member_cells(H, H[:, h], H[:, h], (h,), design, label)
    return total

def named_pair_cells(per_slot_pair: Dict[Tuple[int, int], np.ndarray], R: np.ndarray) -> Dict[Tuple[str, str], np.ndarray]:
    out: Dict[Tuple[str, str], np.ndarray] = {}
    for (a, b), cells in per_slot_pair.items():
        names = [tuple(sorted((str(x), str(y)))) for x, y in zip(R[:, a], R[:, b])]
        for key in sorted(set(names)):
            if '' in key:
                continue
            mask = np.array([k == key for k in names])
            reverse = np.array([str(x) > str(y) for x, y in zip(R[:, a], R[:, b])])
            ordered = np.where(reverse[:, None], cells[:, [0, 2, 1, 3, 4, 6, 5, 7]], cells)
            block = np.where(mask[:, None], ordered, 0)
            out[key] = out.get(key, np.zeros_like(cells)) + block
    return out

def pair_list(members: List[str]) -> List[Tuple[str, str]]:
    return list(combinations(members, 2))
