"""
data_loader/volume_utils.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import uuid
from typing import List, Sequence, Tuple
import numpy as np
Window = Tuple[float, float]

def dicom_hu(ds) -> Tuple[np.ndarray, bool]:
    raw = ds.pixel_array.astype(np.int32)
    slope, intercept = (float(getattr(ds, 'RescaleSlope', 1.0)), float(getattr(ds, 'RescaleIntercept', 0.0)))
    if int(getattr(ds, 'BitsStored', 16)) == 12 and int(getattr(ds, 'PixelRepresentation', 1)) == 0 and (intercept > -100):
        x = raw + 1000
        x[x >= 4096] -= 4096
        return ((x * slope - 1000.0).astype(np.float32), True)
    return ((raw * slope + intercept).astype(np.float32), False)

def window_to_uint8(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    lo, hi = (center - width / 2.0, center + width / 2.0)
    return np.rint((np.clip(hu.astype(np.float32), lo, hi) - lo) / (hi - lo) * 255.0).astype(np.uint8)

def windows_uint8(hu: np.ndarray, windows: Sequence[Window]) -> np.ndarray:
    return np.stack([window_to_uint8(hu, float(c), float(w)) for c, w in windows], axis=-1)

def resize_channels(img: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    if img.shape[0] == size and img.shape[1] == size:
        return img
    if img.ndim == 2:
        return np.asarray(Image.fromarray(img).resize((size, size), Image.Resampling.BILINEAR))
    return np.stack([np.asarray(Image.fromarray(img[..., k]).resize((size, size), Image.Resampling.BILINEAR)) for k in range(img.shape[-1])], axis=-1)

def write_nifti_like(arr: np.ndarray, reference, path: str, compress: bool=True) -> None:
    import SimpleITK as sitk
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(reference)
    ext = '.nii.gz' if path.endswith('.nii.gz') else '.nii'
    tmp = f'{path[:-len(ext)]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp{ext}'
    try:
        sitk.WriteImage(img, tmp, useCompression=compress)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def read_dicom_series(directory: str, series_uid: str) -> Tuple[object, np.ndarray, List[str]]:
    import SimpleITK as sitk
    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(directory, series_uid))
    if not files:
        raise ValueError(f'no file of series {series_uid} in {directory}')
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()
    return (img, sitk.GetArrayFromImage(img), files)

def series_image(datasets: Sequence) -> Tuple[object, List[int], int]:
    import SimpleITK as sitk
    iop = np.array([float(v) for v in datasets[0].ImageOrientationPatient])
    row, col = (iop[:3], iop[3:])
    normal = np.cross(row, col)
    pos = [np.array([float(v) for v in ds.ImagePositionPatient]) for ds in datasets]
    order = sorted(range(len(datasets)), key=lambda i: float(pos[i] @ normal))
    slices, n_fixed = ([], 0)
    for i in order:
        hu, fixed = dicom_hu(datasets[i])
        slices.append(hu)
        n_fixed += int(fixed)
    arr = np.stack(slices).astype(np.int16) if len({s.shape for s in slices}) == 1 else None
    if arr is None:
        raise ValueError('the slices of one series differ in size')
    img = sitk.GetImageFromArray(arr)
    spacing_rc = [float(v) for v in datasets[0].PixelSpacing]
    gaps = np.diff([float(pos[i] @ normal) for i in order])
    dz = float(np.median(gaps)) if len(gaps) else float(getattr(datasets[0], 'SliceThickness', 1.0) or 1.0)
    img.SetSpacing((spacing_rc[1], spacing_rc[0], dz if dz > 0 else 1.0))
    img.SetOrigin(tuple((float(v) for v in pos[order[0]])))
    img.SetDirection(tuple(np.stack([row, col, normal], axis=1).ravel().tolist()))
    return (img, order, n_fixed)

def series_nifti(dicom_dir: str, sops: Sequence[str], path: str) -> int:
    import pydicom
    import SimpleITK as sitk
    img, _, n_fixed = series_image([pydicom.dcmread(os.path.join(dicom_dir, f'{s}.dcm')) for s in sops])
    write_nifti_like(sitk.GetArrayFromImage(img), img, path)
    return n_fixed

def read_oriented(path: str) -> Tuple[object, np.ndarray]:
    import SimpleITK as sitk
    img = sitk.DICOMOrient(sitk.ReadImage(path), 'LPS')
    return (img, sitk.GetArrayFromImage(img))
