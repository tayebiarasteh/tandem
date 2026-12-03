"""
reported/data.py
Created on November 5, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

from pathlib import Path
import numpy as np
import pandas as pd
from Inference.resume_utils import write_csv_atomic

SETS = ['vindr_cxr','nih_4findings','nih_810','reflacx','chexpert_test','cq500','gleason2019']

class TableInput:
    SETS = SETS
    HA = AI = AI_SAME = ANNOTATOR = None
    def __init__(self, directory):
        self.TABLES = Path(directory)
    def table(self, name):
        return pd.read_csv(self.TABLES / f'tandem_{name}.csv', low_memory=False)

def export_values(values, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    scalar = []
    def visit(name, value):
        if isinstance(value, pd.Series):
            value = value.to_frame()
        if isinstance(value, pd.DataFrame):
            table = value.copy()
            table.index.names = [n or f'index_{i}' for i,n in enumerate(table.index.names)]
            table = table.reset_index()
            if isinstance(table.columns,pd.MultiIndex):
                table.columns = ['__'.join(str(x) for x in c if str(x)) for c in table.columns]
            path = directory / (name + '.csv')
            write_csv_atomic(table, str(path))
            actual = pd.read_csv(path, low_memory=False)
            if len(actual) != len(table) or list(actual.columns) != list(table.columns):
                raise ValueError(f'Output validation failed: {path}')
            written.append(str(path))
        elif hasattr(value, '_asdict'):
            visit(name,value._asdict())
        elif isinstance(value,dict):
            for k,v in value.items():
                part = '__'.join(map(str,k)) if isinstance(k,tuple) else str(k)
                visit(name+'__'+part,v)
        elif isinstance(value,(tuple,list,set,np.ndarray)):
            for i,v in enumerate(value): visit(name+'__'+str(i),v)
        else:
            scalar.append({'quantity':name,'value':value})
    for k,v in values.items(): visit(k,v)
    if scalar:
        path = directory/'summary.csv'
        write_csv_atomic(pd.DataFrame(scalar),str(path))
        written.append(str(path))
    return written
