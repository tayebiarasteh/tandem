"""
reported/study_data.py
Created on November 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import re
import numpy as np
import pandas as pd
from config.serde import read_config
from data_loader.build_utils import read_csv_defensively
from data_loader.references import read_reference
from Inference.resume_utils import write_csv_atomic

PROJECT = 'Tandem'
QUESTION_SOURCES = [('LIDC-IDRI', ['qs_ct__lidc'], True), ('PatchCamelyon', ['qs_histo__pcam'], False), ('CRC-VAL-HE-7K', ['qs_histo__nct_crc'], False), ('Camelyon17-WILDS', ['qs_ext_camelyon17_h1__camelyon17', 'qs_ext_camelyon17_h2__camelyon17'], True), ('VinDr-Mammo', ['qs_mammo__vindr_mammo'], False), ('CBIS-DDSM', ['qs_ext_cbis_ddsm__cbis_ddsm'], True), ('CMMD', ['qs_ext_cmmd__cmmd'], True), ('DDR', ['qs_fundus__ddr'], False), ('APTOS 2019', ['qs_ext_aptos__aptos'], False), ('Messidor-2', ['qs_ext_messidor2__messidor2'], False), ('IDRiD', ['qs_ext_idrid__idrid'], False), ('ISIC 2019', ['qs_derm__isic2019'], False), ('Derm7pt', ['qs_ext_derm7pt__derm7pt'], False), ('DDI', ['qs_ext_ddi__ddi'], False), ('Fitzpatrick17k', ['qs_ext_fitzpatrick17k__fitzpatrick17k'], False), ('PAD-UFES-20', ['qs_ext_padufes__padufes'], True), ('BraTS 2021', ['qs_mri__brats2021'], True), ('PI-CAI', ['qs_mri__picai', 'qs_ext_picai__picai'], True), ('BUS-BRA', ['qs_us__busbra'], True), ('BUSI', ['qs_us__busi', 'qs_ext_busi__busi'], False), ('BrEaST', ['qs_ext_breast__breast'], False)]
VOLUME_SLICE = '__z\\d+$'


def _without(values: pd.Series, prefix: str) -> set:
    return set(values.astype(str).str.replace(prefix, '', regex=False))


def _training_list(path: str, image: str) -> pd.DataFrame:
    t = read_csv_defensively(path, dtype=str, usecols=[image, 'subject_id'])
    if t[image].isna().any() or t['subject_id'].isna().any():
        raise ValueError(f'[study_data] {path} has rows without an image or a patient identifier')
    return t


def dataset_rows(cfg: dict) -> list:
    sd, rows = (cfg['study_data'], [])
    v_test = set(read_reference(cfg, 'vindr_cxr_test', 'images').image_id)
    if not _without(read_reference(cfg, 'qs_cxr__vindr_cxr', 'cases').case_id, 'vindr_cxr__') <= v_test:
        raise ValueError('[study_data] the chest question set holds images outside the VinDr-CXR test split')
    rows.append(('VinDr-CXR', 1, len(set(read_reference(cfg, 'vindr_cxr', 'images').image_id) | v_test), None))
    nih, nih810 = (read_reference(cfg, 'nih_4findings', 'cases'), read_reference(cfg, 'nih_810', 'cases'))
    if not set(nih810.case_id) <= set(nih.case_id):
        raise ValueError('[study_data] the NIH 810-image set holds images outside the NIH 1,962-image set')
    rows.append(('NIH ChestX-ray14', 1, nih.case_id.nunique(), set(nih.patient_id)))
    rows.append(('ChestX-Det', 1, read_reference(cfg, 'qs_ext_chestxdet__chestxdet', 'cases').case_id.nunique(), None))
    master = read_csv_defensively(cfg['datasets']['reflacx']['mimic_master_csv'], usecols=['jpg_rel_path', 'split', 'view'])
    mimic = _training_list(sd['training_lists']['mimic'], 'image_key')
    mimic['dicom'] = mimic.image_key.str.extract('([^/]+)\\.jpg$')[0]
    frontal_train = set(master[master.split.eq('train') & master.view.isin(['AP', 'PA'])].jpg_rel_path.str.extract('([^/]+)\\.jpg$')[0])
    if not frontal_train <= set(mimic.dicom):
        raise ValueError('[study_data] a frontal MIMIC-CXR training radiograph is missing from the training list of the controlled models')
    reflacx = read_reference(cfg, 'reflacx', 'cases')
    rows.append(('MIMIC-CXR and REFLACX', 2, len(set(mimic.dicom) | set(reflacx.case_id)), set(mimic.subject_id) | set(reflacx.patient_id)))
    chexpert = read_reference(cfg, 'chexpert_test', 'cases')
    rows.append(('CheXpert test set', 1, read_reference(cfg, 'chexpert_test', 'images').image_id.nunique(), set(chexpert.patient_id)))
    taix = _training_list(sd['training_lists']['taix'], 'image_id')
    tq = read_reference(cfg, 'qs_ext_taix__taix', 'cases')
    rows.append(('TAIX-Ray', 1, len(set(taix.image_id) | _without(tq.case_id, 'taix__')), set(taix.subject_id) | set(tq.patient_id)))
    pad = read_csv_defensively(sd['padchest_master_csv'], dtype=str, usecols=['ImageID', 'PatientID'])
    pq = _without(read_reference(cfg, 'qs_ext_padchest__padchest', 'cases').case_id, 'padchest__')
    rows.append(('PadChest', 1, len(pq), set(pad[pad.ImageID.isin(pq)].PatientID)))
    sl = read_csv_defensively(os.path.join(cfg['ct']['rsna_dir'], 'slices.csv'), usecols=['readable', 'patient', 'study', 'series', 'bhsd'])
    train = sl[(sl.readable.astype(str) == 'True') & (sl.bhsd.astype(int) == 0)]
    if train.series.nunique() != train.study.nunique():
        raise ValueError('[study_data] an RSNA 2019 training study has more than one series')
    names = [re.match('(ID_[0-9a-f]+)_(ID_[0-9a-f]+)\\.nii\\.gz$', f) for f in os.listdir(os.path.join(cfg['ct']['bhsd_dir'], 'volumes', 'images'))]
    bhsd = sl[sl.study.isin({m.group(2) for m in names if m})]
    rows.append(('RSNA 2019 and BHSD', 2, train.series.nunique() + bhsd.study.nunique(), set(train.patient) | set(bhsd.patient)))
    cq = read_reference(cfg, 'cq500', 'cases')
    if not set(read_reference(cfg, 'qs_ext_cq500__cq500', 'cases').case_id.str.extract('cq500__(CQ500-CT-\\d+)__z')[0]) <= set(cq.case_id):
        raise ValueError('[study_data] a CQ500 question slice comes from a scan outside the annotated scans')
    rows.append(('CQ500', 1, cq.case_id.nunique(), None))
    rows.append(('Gleason2019', 1, read_reference(cfg, 'gleason2019', 'images').image_id.nunique(), None))
    sic = read_reference(cfg, 'sicapv2', 'cases')
    rows.append(('SICAPv2', 1, sic.case_id.nunique(), set(sic.patient_id)))
    for name, refs, patients in QUESTION_SOURCES:
        frames = [read_reference(cfg, r, 'cases') for r in refs]
        cases = set().union(*[set(f.case_id.str.replace(VOLUME_SLICE, '', regex=True)) for f in frames])
        rows.append((name, 1, len(cases), set().union(*[set(f.patient_id) for f in frames]) if patients else None))
    return rows


def study_data(cfg: dict) -> pd.DataFrame:
    rows = dataset_rows(cfg)
    table = pd.DataFrame([(n, k, i, len(p) if p is not None else np.nan) for n, k, i, p in rows], columns=['dataset', 'datasets', 'images', 'patients'])
    total = pd.DataFrame([{'dataset': 'All datasets', 'datasets': int(table.datasets.sum()), 'images': int(table.images.sum()), 'patients': table.patients.sum(min_count=1)}])
    return pd.concat([table, total], ignore_index=True)


def main_study_data(cfg_path, output_csv):
    cfg = read_config(cfg_path)[PROJECT]
    result = study_data(cfg)
    write_csv_atomic(result, output_csv)
    return result
