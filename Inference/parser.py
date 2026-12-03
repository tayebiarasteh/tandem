"""
Inference/parser.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple
PARSER_VERSION = 1
ANSWER_CLASSES = ('yes', 'no', 'abstain', 'truncated', 'empty', 'unparsed')
_STRIP = '.,!?:;*"\'`()[]'

def parser_version(pcfg: Dict) -> str:
    blob = json.dumps(pcfg, sort_keys=True, ensure_ascii=True).encode('ascii')
    return f'{PARSER_VERSION}-{hashlib.blake2b(blob, digest_size=6).hexdigest()}'

def clean_text(text: Optional[str]) -> str:
    text = '' if text is None else str(text)
    return text.replace('Ġ', ' ').replace('Ċ', '\n').replace('▁', ' ').strip()

def _tokens(pcfg: Dict, key: str) -> List[str]:
    toks = pcfg[key]
    if not all((isinstance(t, str) for t in toks)):
        raise TypeError(f'parser.{key} contains a non-string token {toks}; quote yes, no, true, and false in config.yaml')
    return toks

def is_abstention(text: Optional[str], pcfg: Dict) -> bool:
    low = clean_text(text).lower()
    return any((p in low for p in pcfg['abstention_phrases']))

def parse_answer(text: Optional[str], pcfg: Dict) -> int:
    text = clean_text(text)
    if not text:
        return -1
    word = text.split()[0].lower().strip(_STRIP)
    if word in _tokens(pcfg, 'affirmative_tokens'):
        return 1
    if word in _tokens(pcfg, 'negative_tokens'):
        return 0
    if is_abstention(text, pcfg):
        return -1
    head = text.lower()[:int(pcfg['head_chars'])]
    has_yes, has_no = (re.search('\\byes\\b', head) is not None, re.search('\\bno\\b', head) is not None)
    if has_yes != has_no:
        return 1 if has_yes else 0
    return -1

def classify(raw: Optional[str], parsed: int, finish_reason: Optional[str], pcfg: Dict) -> str:
    if parsed == 1:
        return 'yes'
    if parsed == 0:
        return 'no'
    if not clean_text(raw):
        return 'empty'
    if is_abstention(raw, pcfg):
        return 'abstain'
    if finish_reason == 'length':
        return 'truncated'
    return 'unparsed'

def _normalize(token: str) -> str:
    return str(token).replace('Ġ', ' ').replace('▁', ' ')

def p_yes(candidates: Optional[Sequence[Tuple[str, float]]], pcfg: Dict) -> Tuple[float, str]:
    if not candidates:
        return (0.5, 'no_answer_position')
    yes, no = (set(_tokens(pcfg, 'yes_tokens')), set(_tokens(pcfg, 'no_tokens')))
    py = sum((math.exp(float(lp)) for tok, lp in candidates if _normalize(tok) in yes))
    pn = sum((math.exp(float(lp)) for tok, lp in candidates if _normalize(tok) in no))
    if py + pn <= 0:
        return (0.5, 'none_in_top')
    return (float(py / (py + pn)), 'first_token')
