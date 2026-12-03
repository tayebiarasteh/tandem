"""
analysis/unanimous_reference.py
Created on November 30, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Callable, Dict, List
import pandas as pd
from analysis.pairs import PROJECT, main_dependence, primary_rule, summaries_over_sets, table_suffix, variant_key
from config.serde import read_config
from data_loader.build_utils import file_signature
from Inference.resume_utils import MissingInput, append_status, status_path, write_csv_if_changed
MODALITY = 'cxr'

def output_dir(cfg: Dict) -> str:
    return os.path.join(os.path.dirname(cfg['outputs']['final_tables_dir']), 'analysis_validation', 'unanimous_reference')

def main_unanimous_reference(cfg_path: str, readers: Callable[[Dict], List[Dict]]) -> pd.DataFrame:
    cfg = read_config(cfg_path)[PROJECT]
    rule = primary_rule(cfg, MODALITY)
    parts = []
    for design, datasets in cfg['dependence']['unanimous_designs'].items():
        main_dependence(cfg_path, MODALITY, readers, design=design, datasets=list(datasets))
        path = os.path.join(cfg['dependence']['dir'], f'{MODALITY}_contrasts{table_suffix(cfg, variant_key(rule, design=design), modality=MODALITY)}.csv')
        if not os.path.exists(path) or os.path.getsize(path) <= 1:
            raise MissingInput(f"[unanimous reference] the design {design} has no contrasts on {', '.join(datasets)}")
        parts.append(pd.read_csv(path, float_precision='round_trip', low_memory=False))
    table = summaries_over_sets(pd.concat(parts, ignore_index=True))
    out = os.path.join(output_dir(cfg), 'unanimous_reference.csv')
    write_csv_if_changed(table, out)
    append_status(status_path(cfg, 'unanimous_reference'), f"Unanimous reference: {len(table)} contrast rows of {table['dataset'].nunique()} sets, {file_signature(out)}")
    return table
