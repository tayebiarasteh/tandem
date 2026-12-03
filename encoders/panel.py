"""
encoders/panel.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
from typing import Dict, Optional

def resolve_hf_token(cfg: Dict) -> Optional[str]:
    token = str(cfg.get('hf_token') or '').strip()
    if token.startswith('hf_'):
        return token
    env = os.environ.get(str(cfg.get('hf_token_env') or ''), '').strip()
    return env if env.startswith('hf_') else None

def export_hf_token(token: Optional[str]) -> None:
    if token:
        os.environ['HF_TOKEN'] = token
        os.environ.setdefault('HUGGING_FACE_HUB_TOKEN', token)

def encoder_spec(cfg: Dict, name: str) -> Dict:
    panel = cfg['encoder_panel']
    if name not in panel:
        raise KeyError(f'encoder {name!r} is not in encoder_panel; the encoders are {sorted(panel)}')
    return panel[name]
