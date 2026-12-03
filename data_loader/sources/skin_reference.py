"""
data_loader/sources/skin_reference.py
Created on November 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import pandas as pd

from data_loader.build_utils import read_csv_defensively


SOURCE_FIELDS = {"derm": "isic_groundtruth_csv", "ext_padufes": "pad_metadata_csv"}


def reference_labels(qset, questions, config):
    labels = questions["label"].astype(int).copy()
    if qset not in SOURCE_FIELDS:
        return labels
    selected = questions["finding"].eq("malignant")
    if not selected.any():
        return labels
    path = config[SOURCE_FIELDS[qset]]
    if qset == "derm":
        classes = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
        source = read_csv_defensively(path, usecols=["image"] + classes)
        if not source[classes].isin([0, 1]).all().all() or not source[classes].sum(axis=1).eq(1).all():
            raise ValueError("ISIC diagnoses must have one active class per image")
        keys = "isic2019__" + source["image"].astype(str).str.removesuffix("_downsampled")
        cancer = source[["MEL", "BCC", "SCC"]].sum(axis=1).astype(int)
        original = source[["MEL", "BCC", "AK", "SCC"]].sum(axis=1).astype(int)
    else:
        source = read_csv_defensively(path, usecols=["img_id", "diagnostic"], dtype=str)
        diagnosis = source["diagnostic"].str.strip()
        if not diagnosis.isin(["BCC", "SCC", "MEL", "ACK", "NEV", "SEK"]).all():
            raise ValueError("PAD-UFES-20 contains an unknown diagnosis")
        keys = "padufes__" + source["img_id"].str.removesuffix(".png")
        cancer = diagnosis.isin(["BCC", "SCC", "MEL"]).astype(int)
        original = diagnosis.isin(["BCC", "SCC", "MEL", "ACK"]).astype(int)
    if keys.duplicated().any():
        raise ValueError("A skin image has duplicate diagnosis records")
    new = questions.loc[selected, "case_id"].map(pd.Series(cancer.to_numpy(), index=keys))
    old = questions.loc[selected, "case_id"].map(pd.Series(original.to_numpy(), index=keys))
    if new.isna().any() or old.isna().any():
        raise ValueError("A malignancy question lacks a source diagnosis")
    if not (labels[selected].eq(old) | labels[selected].eq(new)).all():
        raise ValueError("A stored malignancy label disagrees with its source diagnosis")
    labels.loc[selected] = new.astype(int)
    return labels
