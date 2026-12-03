"""
data_loader/preprocess_downloads.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import functools
import glob
import hashlib
import json
import os
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from data_loader.build_utils import content_signature, file_signature, read_csv_defensively
from data_loader.preprocess_images import IMAGE_DOWNLOADS, finish_tiles, gleason_core, gleason_items
from data_loader.volume_utils import dicom_hu, read_dicom_series, series_nifti, window_to_uint8, windows_uint8, resize_channels, write_nifti_like
from Inference.resume_utils import MissingInput, append_status, run_units_resumable, status_path, write_csv_atomic, write_json_atomic
PROJECT = 'Tandem'
VERSION = 3
SUBTYPES = ('any', 'epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural')
AIR_HU = -500.0

def find_path(root: str, name: str) -> str:
    direct = os.path.join(root, name)
    if os.path.exists(direct):
        return direct
    hits = sorted(glob.glob(os.path.join(root, '*', name)))
    if len(hits) > 1:
        raise ValueError(f'{name} is under {root} more than once: {hits[:3]}')
    if not hits:
        raise MissingInput(f'{name} is not under {root}; place the download there')
    return hits[0]

def _png(arr: np.ndarray, path: str) -> None:
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp.png'
    Image.fromarray(arr).save(tmp, compress_level=3)
    os.replace(tmp, path)

def _rsna_slice(args: Tuple[str, str, List, int]) -> Dict:
    import pydicom
    path, out, windows, size = args
    sop = os.path.splitext(os.path.basename(path))[0]
    try:
        ds = pydicom.dcmread(path)
        hu, fixed = dicom_hu(ds)
        iop = np.array([float(v) for v in ds.ImageOrientationPatient])
        ipp = np.array([float(v) for v in ds.ImagePositionPatient])
    except Exception as e:
        return {'sop': sop, 'readable': False, 'error': f'{type(e).__name__}: {str(e)[:120]}'}
    study = str(ds.StudyInstanceUID)
    rel = os.path.join('slices', study, f'{sop}.png')
    _png(resize_channels(windows_uint8(hu, windows), size), os.path.join(out, rel))
    border = np.concatenate([hu[0], hu[-1], hu[:, 0], hu[:, -1]])
    return {'sop': sop, 'readable': True, 'error': '', 'patient': str(ds.PatientID), 'study': study, 'series': str(ds.SeriesInstanceUID), 'z': float(ipp @ np.cross(iop[:3], iop[3:])), 'rows': int(hu.shape[0]), 'cols': int(hu.shape[1]), 'wrap_fixed': bool(fixed), 'border_hu': float(np.median(border)), 'file': rel}

def _rsna_items(d: Dict) -> List[str]:
    folder = find_path(d['raw'], d['dicom_dir'])
    with os.scandir(folder) as it:
        return sorted((e.path for e in it if e.name.endswith('.dcm')))

def rsna_labels(path: str) -> pd.DataFrame:
    t = read_csv_defensively(path, dtype={'ID': str, 'Label': 'Int64'})
    t = t.drop_duplicates()
    parts = t['ID'].str.rsplit('_', n=1)
    t = t.assign(sop=parts.str[0], subtype=parts.str[1])
    if t.duplicated(['sop', 'subtype']).any():
        raise ValueError('[rsna_ich] a slice has 2 different labels for one subtype in the label file')
    wide = t.pivot(index='sop', columns='subtype', values='Label')
    missing = [s for s in SUBTYPES if s not in wide.columns]
    if missing:
        raise ValueError(f'[rsna_ich] the label file has no column for {missing}')
    return wide[list(SUBTYPES)].astype(int).reset_index()

def bhsd_patients(d: Dict) -> Dict[str, str]:
    idx = read_csv_defensively(d['bhsd_index'], dtype=str)
    names = [os.path.basename(f)[:-len('.nii.gz')] for f in idx.loc[idx['kind'] == 'volume', 'file']]
    out = {}
    for n in names:
        parts = n.split('_')
        if len(parts) != 4 or parts[0] != 'ID' or parts[2] != 'ID':
            raise ValueError(f'[rsna_ich] the BHSD name {n} is not ID_<patient>_ID_<uid>')
        out[n] = f'ID_{parts[1]}'
    return out

def _rsna_finish(rows: pd.DataFrame, d: Dict, out: str) -> Dict:
    labels = rsna_labels(find_path(d['raw'], d['labels_csv']))
    bad = rows[~rows['readable'].astype(bool)]
    if len(bad) > float(d['max_unreadable_share']) * len(rows):
        raise ValueError(f"[rsna_ich] {len(bad)} of {len(rows)} files are unreadable, the first: {bad['error'].iloc[0]}")
    ok = rows[rows['readable'].astype(bool)].copy()
    t = ok.merge(labels, on='sop', how='left', validate='one_to_one')
    unlabeled = int(t['any'].isna().sum())
    t = t[t['any'].notna()].copy()
    t['slice_index'] = t.groupby('series')['z'].rank(method='first').astype(int) - 1
    bhsd = bhsd_patients(d)
    t['bhsd'] = t['patient'].isin(set(bhsd.values())).astype(int)
    second = {n.split('_', 2)[2]: n for n in bhsd}
    write_csv_atomic(t.sort_values(['series', 'slice_index']).reset_index(drop=True), os.path.join(out, 'slices.csv'))
    return {'slices': int(len(t)), 'unreadable': int((~rows['readable'].astype(bool)).sum()), 'without_label': unlabeled, 'wrap_fixed': int(t['wrap_fixed'].astype(bool).sum()), 'border_not_air': int((t['border_hu'] > AIR_HU).sum()), 'series': int(t['series'].nunique()), 'patients': int(t['patient'].nunique()), 'bhsd_volumes': len(bhsd), 'bhsd_patients_found': int(len(set(bhsd.values()) & set(t['patient']))), 'bhsd_second_id_is_study': int(len(set(second) & set(t['study']))), 'bhsd_second_id_is_series': int(len(set(second) & set(t['series']))), 'bhsd_slices': int(t['bhsd'].sum())}

def _series_table(directory: str) -> pd.DataFrame:
    import pydicom
    rows = {}
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for f in sorted(files):
            try:
                ds = pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True)
            except Exception:
                continue
            uid = str(getattr(ds, 'SeriesInstanceUID', ''))
            rows.setdefault(uid, {'series_uid': uid, 'folder': root, 'n_files': 0})['n_files'] += 1
    return pd.DataFrame(list(rows.values()))

def _stored_array(path: str) -> np.ndarray:
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(path))

def stored_digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    return hashlib.sha256(repr(a.shape).encode() + a.tobytes()).hexdigest()

def stored_digests(stored_index: str, stored_dir: str) -> pd.DataFrame:
    rows = []
    for r in read_csv_defensively(stored_index, dtype=str).query("kind == 'volume'").to_dict(orient='records'):
        a = _stored_array(os.path.join(stored_dir, r['file']))
        rows.append({'file': r['file'], 'shape': 'x'.join(map(str, a.shape)), 'digest': stored_digest(a)})
    return pd.DataFrame(rows)

@functools.lru_cache(maxsize=4)
def _digest_table(path: str) -> Dict[str, Tuple[str, str]]:
    t = read_csv_defensively(path, dtype=str)
    return {r['file']: (r['shape'], r['digest']) for r in t.to_dict(orient='records')}

def _check_against_stored(hu: np.ndarray, d: Dict, file: str, name: str, fits_int16: bool=True) -> None:
    win = window_to_uint8(hu, float(d['stored_center']), float(d['stored_width']))
    if d.get('stored_digests'):
        shape, digest = _digest_table(d['stored_digests']).get(file, (None, None))
        if digest is None:
            raise ValueError(f"[{d['name']}] {name}: {file} has no row in {d['stored_digests']}")
        if 'x'.join(map(str, win.shape)) != shape:
            raise ValueError(f"[{d['name']}] {name}: the HU volume is {win.shape} and the stored copy {shape}")
        if stored_digest(win) != digest:
            raise ValueError(f"[{d['name']}] {name}: the voxels differ from the stored 8-bit copy after the brain window (its digest differs)")
    else:
        stored = _stored_array(os.path.join(d['stored_dir'], file))
        if hu.shape != stored.shape:
            raise ValueError(f"[{d['name']}] {name}: the HU volume is {hu.shape} and the stored copy {stored.shape}")
        diff = int((win != stored).sum())
        if diff:
            raise ValueError(f"[{d['name']}] {name}: {diff} voxels differ from the stored 8-bit copy after the brain window")
    if fits_int16 and (hu.min() < np.iinfo(np.int16).min or hu.max() > np.iinfo(np.int16).max):
        raise ValueError(f"[{d['name']}] {name}: HU from {hu.min()} to {hu.max()} do not fit 16 bits")

def unwrap_12bit(hu: np.ndarray) -> Tuple[np.ndarray, bool]:
    border = np.concatenate([hu[:, 0, :].ravel(), hu[:, -1, :].ravel(), hu[:, :, 0].ravel(), hu[:, :, -1].ravel()])
    if hu.min() < 0 or hu.max() >= 4096 or np.median(border) < 2048:
        return (hu, False)
    return (np.where(hu >= 2048, hu - 4096, hu), True)

def _cq500_scan(scan: Dict, d: Dict, out: str) -> Dict:
    zpath = os.path.join(d['zips_dir'], f"{scan['source']}.zip")
    if not os.path.isfile(zpath):
        raise MissingInput(f'[cq500_hu] {zpath} is not on disk')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        table = _series_table(tmp)
        hit = table[table['series_uid'] == scan['series_uid']]
        if hit.empty:
            raise ValueError(f"[cq500_hu] {scan['source']}: the zip has no series {scan['series_uid']}, which the stored copy used")
        img, hu, files = read_dicom_series(hit.iloc[0]['folder'], scan['series_uid'])
    _check_against_stored(hu, d, scan['file'], scan['source'])
    rel = os.path.join('volumes_hu', f"{scan['source']}.nii.gz")
    write_nifti_like(hu.astype(np.int16), img, os.path.join(out, rel))
    return {'id': scan['source'], 'source': os.path.basename(zpath), 'file': rel, 'kind': 'volume', 'series_uid': scan['series_uid'], 'n_slices': int(hu.shape[0]), 'hu_min': float(hu.min()), 'hu_max': float(hu.max())}

def _bhsd_volume(item: Dict, d: Dict, out: str) -> Dict:
    import SimpleITK as sitk
    if not os.path.isfile(d['zip']):
        raise MissingInput(f"[bhsd_hu] {d['zip']} is not on disk")
    rel = os.path.join('volumes_hu', os.path.basename(item['source']))
    dest = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f"{dest[:-len('.nii.gz')]}.{os.getpid()}.tmp.nii.gz"
    with zipfile.ZipFile(d['zip']) as z, open(tmp, 'wb') as f:
        f.write(z.read(item['source']))
    img = sitk.ReadImage(tmp)
    hu = sitk.GetArrayFromImage(img)
    try:
        if not np.array_equal(hu, np.round(hu)):
            raise ValueError(f"[bhsd_hu] {item['source']}: values of type {hu.dtype} that are not integers are not Hounsfield units")
        _check_against_stored(hu, d, item['file'], item['source'], fits_int16=False)
        hu, wrapped = unwrap_12bit(hu)
        if hu.min() > AIR_HU:
            raise ValueError(f"[bhsd_hu] {item['source']}: values from {hu.min()} to {hu.max()} ({hu.dtype}) are not Hounsfield units")
        outside = int(((hu < np.iinfo(np.int16).min) | (hu > np.iinfo(np.int16).max)).sum())
        if wrapped:
            write_nifti_like(hu.astype(np.int16), img, dest)
        else:
            os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return {'id': item['id'], 'source': item['source'], 'file': rel, 'kind': 'volume', 'hu_min': float(hu.min()), 'hu_max': float(hu.max()), 'label': item['label'], 'voxels_outside_int16': outside, 'wrap_fixed': int(wrapped)}

def _stored_items(d: Dict, kind: str='volume') -> List[Dict]:
    idx = read_csv_defensively(d['stored_index'], dtype=str)
    return idx[idx['kind'] == kind].to_dict(orient='records')

def _rsna_volume(args: Tuple[str, str, List[str], str]) -> Dict:
    dicoms, series, sops, out = args
    rel = os.path.join('volumes_hu', f'{series}.nii.gz')
    fixed = series_nifti(dicoms, sops, os.path.join(out, rel))
    return {'series': series, 'file': rel, 'n_slices': len(sops), 'wrap_fixed': int(fixed)}

def _rsna_volumes(d: Dict, out: str, pcfg: Dict, status: str) -> Dict:
    table = os.path.join(out, 'slices.csv')
    t = read_csv_defensively(table, dtype={'sop': str, 'series': str})
    t = t[t['bhsd'] == 0].sort_values(['series', 'slice_index'])
    by_series = t.groupby('series', sort=True)['sop'].apply(list)
    series, shard = (list(by_series.index), int(d['volume_shard_size']))
    dicoms = find_path(d['raw'], d['dicom_dir'])
    params = {'stage': 'preprocessing', 'version': VERSION, 'download': 'rsna_ich_hu', 'slices': content_signature(table), 'shard_size': shard}

    def compute(unit: str) -> List[Dict]:
        part = series[int(unit):int(unit) + shard]
        with ProcessPoolExecutor(max_workers=int(pcfg['workers'])) as pool:
            return list(pool.map(_rsna_volume, [(dicoms, s, by_series[s], out) for s in part], chunksize=4))
    units = [f'{i:07d}' for i in range(0, len(series), shard)]
    rows = run_units_resumable(os.path.join(pcfg['partials_dir'], 'rsna_ich_hu'), 'rsna_ich_hu', units, compute, progress_desc='[preprocessing] rsna_ich_hu', use_claims=True, status_file=status, build_params=params)
    if rows.attrs.get('n_skipped'):
        raise MissingInput(f"[rsna_ich_hu] {rows.attrs['n_skipped']} of {len(units)} unit(s) could not run; run it again")
    write_csv_atomic(rows, os.path.join(out, 'volumes_hu.csv'))
    return {'hu_volumes': int(len(rows)), 'hu_slices': int(rows['n_slices'].sum())}

def main_preprocess_download(cfg_path: str, name: str) -> None:
    from config.serde import read_config
    preprocess_download(read_config(cfg_path), name)

def preprocess_download(full: Dict, name: str) -> None:
    cfg = full[PROJECT]
    pcfg = cfg['downloads']
    if name not in ('rsna_ich', 'cq500_hu', 'bhsd_hu') + IMAGE_DOWNLOADS:
        raise KeyError(f'[preprocessing] {name} is not a download of this project')
    d = {**pcfg[name], 'name': name}
    out = os.path.join(pcfg['staging_root'], name)
    if os.path.abspath(out).startswith(os.path.abspath(full['datasets_root']) + os.sep):
        raise ValueError(f'[preprocessing] {name}: {out} lies under datasets_root, which this project only reads')
    os.makedirs(out, exist_ok=True)
    shard, workers = (int(d['shard_size']), int(pcfg['workers']))
    if name == 'rsna_ich':
        items = _rsna_items(d)
        windows = [list(map(float, w)) for w in cfg['ct']['windows']]
        size = int(cfg['ct']['image_size'])
        params = {'stage': 'preprocessing', 'version': VERSION, 'download': name, 'windows': windows, 'image_size': size, 'n_files': len(items), 'shard_size': shard}

        def compute(unit: str) -> List[Dict]:
            todo = [(p, out, windows, size) for p in items[int(unit):int(unit) + shard]]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_rsna_slice, todo, chunksize=32))
    elif name == 'cq500_hu':
        items = _stored_items(d)
        params = {'stage': 'preprocessing', 'version': VERSION, 'download': name, 'stored': file_signature(d['stored_index']), 'shard_size': shard, 'window': [float(d['stored_center']), float(d['stored_width'])]}

        def compute(unit: str) -> List[Dict]:
            return [_cq500_scan(s, d, out) for s in items[int(unit):int(unit) + shard]]
    elif name == 'gleason2019_tiles':
        items = gleason_items(d)
        params = {'stage': 'preprocessing', 'version': VERSION, 'download': name, 'cores': len(items), 'shard_size': shard, **{k: d[k] for k in ('source_magnification', 'target_magnification', 'tile', 'min_tissue', 'white_level')}}

        def compute(unit: str) -> List[Dict]:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                return [row for rows in pool.map(gleason_core, items[int(unit):int(unit) + shard], [d] * shard, [out] * shard) for row in rows]
    else:
        labels = {os.path.basename(r['source']): r['file'] for r in _stored_items(d, 'label')}
        items = [{**r, 'label': labels.get(os.path.basename(r['source']), '')} for r in _stored_items(d)]
        params = {'stage': 'preprocessing', 'version': VERSION, 'download': name, 'stored': file_signature(d['stored_index']), 'zip': file_signature(d['zip']) if os.path.isfile(d['zip']) else None, 'shard_size': shard, 'window': [float(d['stored_center']), float(d['stored_width'])]}

        def compute(unit: str) -> List[Dict]:
            return [_bhsd_volume(it, d, out) for it in items[int(unit):int(unit) + shard]]
    if not items:
        raise ValueError(f'[preprocessing] {name}: no item found; check the paths of downloads.{name}')
    units = [f'{i:07d}' for i in range(0, len(items), shard)]
    status = status_path(cfg, 'preprocessing')
    rows = run_units_resumable(os.path.join(pcfg['partials_dir'], name), name, units, compute, progress_desc=f'[preprocessing] {name}', use_claims=True, status_file=status, build_params=params)
    if rows.attrs.get('n_skipped'):
        raise MissingInput(f"[{name}] {rows.attrs['n_skipped']} of {len(units)} unit(s) could not run; run it again once their input exists")
    if name in IMAGE_DOWNLOADS:
        write_csv_atomic(rows, os.path.join(out, 'index.csv'))
        report = finish_tiles(rows, items)
        write_json_atomic(os.path.join(out, 'preprocess_report.json'), {'download': name, **report})
        append_status(status, f'P {name}: {json.dumps(report)}')
        return
    tail = '' if name == 'rsna_ich' else '_hu'
    if name == 'rsna_ich':
        report = _rsna_finish(rows, d, out)
        report.update(_rsna_volumes(d, out, pcfg, status))
    else:
        write_csv_atomic(rows, os.path.join(out, f'preprocess_index{tail}.csv'))
        report = {'volumes': int(len(rows)), 'hu_min': float(rows['hu_min'].min()), 'hu_max': float(rows['hu_max'].max())}
        if name == 'bhsd_hu':
            report['wrap_fixed'] = rows.loc[rows['wrap_fixed'] == 1, 'source'].tolist()
            report['volumes_with_voxels_outside_int16'] = {r['source']: int(r['voxels_outside_int16']) for r in rows.to_dict(orient='records') if r['voxels_outside_int16']}
    write_json_atomic(os.path.join(out, f'preprocess_report{tail}.json'), {'download': name, **report})
    append_status(status, f'P {name}: {json.dumps(report)}')
