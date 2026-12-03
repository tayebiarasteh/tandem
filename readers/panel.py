"""
readers/panel.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import re
from typing import Dict, List, Optional, Sequence, Tuple
TAGS = ('cxr', 'ct', 'path', 'ctrl', 'vlm', 'vlm38')
FAMILIES = ('end_to_end', 'ensemble', 'head', 'zero_shot', 'trained_here', 'generalist', 'released')
ROLES = ('reader', 'check', 'variant')

def _r(rid: str, tag: str, family: str, developer: str, lineage: str, source: str, encoder: str='', members: Sequence[str]=(), role: str='reader', released_thresholds: bool=False, datasets: Sequence[str]=(), name_lineage: str='') -> Dict:
    return {'id': rid, 'tag': tag, 'family': family, 'developer': developer, 'lineage': lineage, 'source': source, 'encoder': encoder, 'members': tuple(members), 'role': role, 'released_thresholds': released_thresholds, 'datasets': tuple(datasets), 'name_lineage': name_lineage or lineage}
_TXRV = ('densenet121-res224-all', 'densenet121-res224-nih', 'densenet121-res224-pc', 'densenet121-res224-chex', 'densenet121-res224-mimic_nb', 'densenet121-res224-mimic_ch', 'densenet121-res224-rsna', 'resnet50-res512-all')
LEADERBOARD = {'desmond': ('chexpert_lb_desmond', 'desmond'), 'drnet': ('chexpert_lb_drnet', 'drnet'), 'hieupham': ('chexpert_lb_hieupham', 'hieupham'), 'jfaboy': ('chexpert_lb_jfaboy', 'jfaboy'), 'ngango2': ('chexpert_lb_hieupham', 'ngango'), 'ngango3': ('chexpert_lb_hieupham', 'ngango'), 'yww211': ('chexpert_lb_desmond', 'yww211')}
LEADERBOARD_DUPLICATES = {'drnet': ('drnet', 'ihil', 'sensexdr', 'uestc')}
STORED_VLMS = (('Gemma-3-12B', 'google/gemma-3-12b-it', 'gemma'), ('Gemma-3-27B', 'google/gemma-3-27b-it', 'gemma'), ('Gemma-3-4B', 'google/gemma-3-4b-it', 'gemma'), ('Gemma-4-26B', 'google/gemma-4-26B-A4B-it', 'gemma'), ('Gemma-4-31B', 'google/gemma-4-31B-it', 'gemma'), ('Gemma-4-E4B', 'google/gemma-4-E4B-it', 'gemma'), ('MedGemma-1.5-4B', 'google/medgemma-1.5-4b-it', 'medgemma'), ('MedGemma-27B', 'google/medgemma-27b-it', 'medgemma'), ('InternVL3-14B', 'OpenGVLab/InternVL3-14B', 'internvl'), ('InternVL3-1B', 'OpenGVLab/InternVL3-1B', 'internvl'), ('InternVL3-2B', 'OpenGVLab/InternVL3-2B', 'internvl'), ('InternVL3-8B', 'OpenGVLab/InternVL3-8B', 'internvl'), ('InternVL3.5-14B', 'OpenGVLab/InternVL3_5-14B', 'internvl'), ('InternVL3.5-1B', 'OpenGVLab/InternVL3_5-1B', 'internvl'), ('InternVL3.5-2B', 'OpenGVLab/InternVL3_5-2B', 'internvl'), ('InternVL3.5-4B', 'OpenGVLab/InternVL3_5-4B', 'internvl'), ('InternVL3.5-8B', 'OpenGVLab/InternVL3_5-8B', 'internvl'), ('Qwen2.5-VL-7B', 'Qwen/Qwen2.5-VL-7B-Instruct', 'qwen'), ('Qwen3-VL-2B', 'Qwen/Qwen3-VL-2B-Instruct', 'qwen'), ('Qwen3-VL-32B', 'Qwen/Qwen3-VL-32B-Instruct', 'qwen'), ('Qwen3-VL-4B', 'Qwen/Qwen3-VL-4B-Instruct', 'qwen'), ('Qwen3-VL-8B', 'Qwen/Qwen3-VL-8B-Instruct', 'qwen'), ('Qwen3.5-122B-A10B', 'Qwen/Qwen3.5-122B-A10B', 'qwen'), ('Qwen3.5-27B', 'Qwen/Qwen3.5-27B', 'qwen'), ('Qwen3.5-4B', 'Qwen/Qwen3.5-4B', 'qwen'), ('Qwen3.5-9B', 'Qwen/Qwen3.5-9B', 'qwen'), ('Qwen3.6-27B', 'Qwen/Qwen3.6-27B', 'qwen'), ('Qwen3.6-35B-A3B', 'Qwen/Qwen3.6-35B-A3B', 'qwen'), ('Qwen3.8-27B', 'Qwen/Qwen3.8-27B', 'qwen'), ('Qwen3.8-Flash-Next', 'Qwen/Qwen3.8-Flash-Next', 'qwen'), ('Ministral-3-14B', 'mistralai/Ministral-3-14B-Instruct-2512-BF16', 'mistral'), ('Ministral-3-3B', 'mistralai/Ministral-3-3B-Instruct-2512-BF16', 'mistral'), ('Ministral-3-8B', 'mistralai/Ministral-3-8B-Instruct-2512-BF16', 'mistral'), ('Mistral-Small-3.2-24B', 'mistralai/Mistral-Small-3.2-24B-Instruct-2506', 'mistral'), ('Mistral-Small-4-119B-A6B', 'mistralai/Mistral-Small-4-119B-2603', 'mistral'), ('Lingshu-I-8B', 'lingshu-medical-mllm/Lingshu-I-8B', 'lingshu'), ('LLaVA-Med-7B', 'chaoyinshe/llava-med-v1.5-mistral-7b-hf', 'llava_med'), ('Nemotron-3-Nano-Omni-30B-A3B', 'nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16', 'nemotron'))
_FAMILY_DEVELOPER = {'gemma': 'Google', 'medgemma': 'Google', 'internvl': 'Shanghai AI Laboratory', 'qwen': 'Alibaba', 'mistral': 'Mistral AI', 'lingshu': 'Alibaba DAMO Academy', 'llava_med': 'Microsoft', 'nemotron': 'NVIDIA'}
STORED_ARTIFACTS = {folder: dict(metadata_hf_id=hf_id, served_artifact=hf_id, artifact_kind='hub_repository', weight_revision=None) for folder, hf_id, _ in STORED_VLMS}
for _folder, _artifact in {'Qwen3.5-122B-A10B': 'Qwen/Qwen3.5-122B-A10B-FP8', 'Qwen3.8-Flash-Next': 'nvidia/Qwen3.8-Flash-Next-NVFP4', 'Mistral-Small-4-119B-A6B': 'mistralai/Mistral-Small-4-119B-2603-NVFP4'}.items():
    STORED_ARTIFACTS[_folder]['served_artifact'] = _artifact
STORED_ARTIFACTS['LLaVA-Med-7B'].update(served_artifact='llava-med-v1.5-7b-hf', artifact_kind='local_conversion')

def check_stored_artifact(folder: str, served_model: str) -> None:
    provenance = STORED_ARTIFACTS[folder]
    actual = str(served_model)
    if provenance['artifact_kind'] == 'local_conversion':
        actual = actual.rstrip('/').rsplit('/', 1)[-1]
    if actual != provenance['served_artifact']:
        raise ValueError(f"{folder}: stored served identity {actual!r} differs from {provenance['served_artifact']!r}")

def stored_vlm_id(folder: str) -> str:
    return 'vlm38__' + re.sub('[^a-z0-9]+', '_', folder.lower()).strip('_')
STORED_FOLDER = {stored_vlm_id(f): f for f, _, _ in STORED_VLMS}
READERS: Tuple[Dict, ...] = (*(_r(f"cxr__txrv_{(m.split('-')[-1] if m.startswith('densenet') else 'r50_all_512')}", 'cxr', 'end_to_end', 'TorchXRayVision', 'torchxrayvision', f'torchxrayvision {m}', released_thresholds=True) for m in _TXRV), _r('cxr__chexzero_ens', 'cxr', 'ensemble', 'Rajpurkar Lab', 'chexzero', 'github.com/rajpurkarlab/CheXzero', members=('cxr__chexzero_*',)), _r('cxr__head_rad_dino', 'cxr', 'head', 'Microsoft', 'rad_dino', 'microsoft/rad-dino', encoder='rad_dino'), _r('cxr__head_biomedclip', 'cxr', 'head', 'Microsoft', 'biomedclip', 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', encoder='biomedclip'), _r('cxr__head_medsiglip', 'cxr', 'head', 'Google', 'medgemma', 'google/medsiglip-448', encoder='medsiglip'), _r('cxr__head_dinov3_b', 'cxr', 'head', 'Meta', 'dinov3', 'facebook/dinov3-vitb16-pretrain-lvd1689m', encoder='dinov3_b'), _r('cxr__head_dinov3_l', 'cxr', 'head', 'Meta', 'dinov3', 'facebook/dinov3-vitl16-pretrain-lvd1689m', encoder='dinov3_l'), _r('cxr__head_dinov2_l', 'cxr', 'head', 'Meta', 'dinov2', 'facebook/dinov2-large', encoder='dinov2_l'), _r('cxr__head_siglip2_l', 'cxr', 'head', 'Google', 'siglip2', 'google/siglip2-large-patch16-512', encoder='siglip2_l'), _r('cxr__head_clip_l', 'cxr', 'head', 'OpenAI', 'clip', 'openai/clip-vit-large-patch14', encoder='clip_l'), _r('cxr__head_biovil_t', 'cxr', 'head', 'Microsoft', 'biovil', 'microsoft/BiomedVLP-BioViL-T', encoder='biovil_t'), _r('cxr__head_medgemma_vision', 'cxr', 'head', 'Google', 'medgemma', 'google/medgemma-1.5-4b-it', encoder='medgemma_vision'), *(_r(f'cxr__lb_{m}', 'cxr', 'released', 'CheXpert leaderboard', lin, f'github.com/rajpurkarlab/cheXpert-test-set-labels {m}_predictions.csv', datasets=('chexpert_test',), name_lineage=name) for m, (lin, name) in LEADERBOARD.items()), _r('vlm__medgemma_4b', 'vlm', 'generalist', 'Google', 'medgemma', 'google/medgemma-1.5-4b-it'), _r('vlm__medgemma_27b', 'vlm', 'generalist', 'Google', 'medgemma', 'google/medgemma-27b-it'), _r('vlm__qwen38_27b', 'vlm', 'generalist', 'Alibaba', 'qwen', 'Qwen/Qwen3.8-27B'), _r('vlm__gemma4_31b', 'vlm', 'generalist', 'Google', 'gemma', 'google/gemma-4-31B-it'), *(_r(stored_vlm_id(folder), 'vlm38', 'generalist', _FAMILY_DEVELOPER[family], family, hf_id) for folder, hf_id, family in STORED_VLMS), _r('ct__ct_a_seed0', 'ct', 'trained_here', 'this project', 'ct_a', 'timm densenet121.tv_in1k'), _r('ct__ct_a_seed1', 'ct', 'trained_here', 'this project', 'ct_a', 'timm densenet121.tv_in1k'), _r('ct__ct_d', 'ct', 'trained_here', 'this project', 'ct_d', 'timm convnext_tiny.fb_in22k'), _r('ct__ct_b', 'ct', 'trained_here', 'this project', 'dinov3', 'facebook/dinov3-vitb16-pretrain-lvd1689m', encoder='dinov3_b'), _r('ct__ct_c', 'ct', 'trained_here', 'this project', 'ct_fm', 'project-lighter/ct_fm_feature_extractor', encoder='ct_fm'), _r('path__head_uni2h', 'path', 'head', 'Mahmood Lab', 'uni', 'MahmoodLab/UNI2-h', encoder='uni2h'), _r('path__head_virchow2', 'path', 'head', 'Paige', 'virchow', 'paige-ai/Virchow2', encoder='virchow2'), _r('path__head_conch', 'path', 'head', 'Mahmood Lab', 'conch', 'MahmoodLab/CONCH', encoder='conch'), _r('path__head_phikon2', 'path', 'head', 'Owkin', 'phikon', 'owkin/phikon-v2', encoder='phikon2'))
RESOLUTION_VARIANTS = ('rad_dino', 'siglip2_l', 'medsiglip', 'biovil_t', 'medgemma_vision')
READERS = READERS + tuple(({**r, 'id': f"{r['id']}_512", 'encoder': f"{r['encoder']}_512", 'role': 'variant', 'source': f"{r['source']} at 512 x 512 pixels"} for r in READERS if r['family'] == 'head' and r['tag'] == 'cxr' and (r['encoder'] in RESOLUTION_VARIANTS)))
_TXRV_DATA = {'all': ('NIH ChestX-ray14', 'PadChest', 'CheXpert', 'MIMIC-CXR', 'OpenI'), 'nih': ('NIH ChestX-ray14',), 'pc': ('PadChest',), 'chex': ('CheXpert',), 'mimic_nb': ('MIMIC-CXR',), 'mimic_ch': ('MIMIC-CXR',), 'rsna': ('NIH ChestX-ray14',), 'r50_all_512': ('PadChest', 'NIH ChestX-ray14', 'VinDr-CXR')}
_MEDSIGLIP_DATA = ('MIMIC-CXR', 'Slake-VQA', 'PAD-UFES-20', 'SCIN', 'TCGA', 'CAMELYON', 'PMC-OA', 'Mendeley Digital Knee X-Ray')
TRAINING = {**{f'cxr__txrv_{k}': (v, 'supervised', 'torchxrayvision weight file name') for k, v in _TXRV_DATA.items()}, 'cxr__chexzero_ens': (('MIMIC-CXR',), 'image_text', 'github.com/rajpurkarlab/CheXzero'), 'cxr__head_rad_dino': (('MIMIC-CXR', 'CheXpert', 'NIH ChestX-ray14', 'PadChest', 'BRAX'), 'self_distillation', 'huggingface.co/microsoft/rad-dino'), 'cxr__head_biomedclip': (('PMC-15M',), 'image_text', 'huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'), 'cxr__head_medsiglip': (_MEDSIGLIP_DATA, 'image_text', 'huggingface.co/google/medsiglip-448'), 'cxr__head_dinov3_b': (('LVD-1689M',), 'self_distillation', 'huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m'), 'cxr__head_dinov3_l': (('LVD-1689M',), 'self_distillation', 'huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m'), 'cxr__head_dinov2_l': (('LVD-142M',), 'self_distillation', 'huggingface.co/facebook/dinov2-large'), 'cxr__head_siglip2_l': (('WebLI',), 'image_text', 'huggingface.co/google/siglip2-large-patch16-512'), 'cxr__head_clip_l': (('OpenAI WIT',), 'image_text', 'huggingface.co/openai/clip-vit-large-patch14'), 'cxr__head_biovil_t': (('MIMIC-CXR',), 'image_text', 'huggingface.co/microsoft/BiomedVLP-BioViL-T'), 'cxr__head_medgemma_vision': (_MEDSIGLIP_DATA + ('NIH ChestX-ray14', 'Chest ImaGenome'), 'image_text', 'huggingface.co/google/medgemma-1.5-4b-it'), 'vlm__medgemma_4b': (('MIMIC-CXR', 'NIH ChestX-ray14', 'Chest ImaGenome'), 'generative', 'huggingface.co/google/medgemma-1.5-4b-it'), 'vlm__medgemma_27b': (('MIMIC-CXR', 'Chest ImaGenome'), 'generative', 'huggingface.co/google/medgemma-27b-it'), 'vlm__qwen38_27b': ((), 'generative', 'not documented'), 'vlm__gemma4_31b': ((), 'generative', 'not documented'), **{f'cxr__lb_{m}': (('CheXpert',), 'supervised', 'the CheXpert competition, trained on its training set') for m in LEADERBOARD}}
READERS = tuple(({**r, 'training_data': TRAINING.get(r['id'].replace('_512', '') if r['role'] == 'variant' else r['id'], ((), '', ''))[0], 'objective': TRAINING.get(r['id'].replace('_512', '') if r['role'] == 'variant' else r['id'], ((), '', ''))[1]} for r in READERS))
DATASET_SOURCE = {'vindr_cxr': 'VinDr-CXR', 'vindr_cxr_test': 'VinDr-CXR', 'nih_4findings': 'NIH ChestX-ray14', 'nih_810': 'NIH ChestX-ray14', 'reflacx': 'MIMIC-CXR', 'chexpert_test': 'CheXpert test set', 'cq500': 'CQ500', 'gleason2019': 'Gleason2019'}

def overlaps(reader: Dict, dataset: str) -> bool:
    return DATASET_SOURCE.get(dataset, '') in set(reader.get('training_data', ()))

def reads_dataset(reader: Dict, dataset: str) -> bool:
    return not reader.get('datasets') or dataset in reader['datasets']

def lineage_digest(readers: Sequence[Dict]) -> str:
    import hashlib
    import json
    rows = sorted(((r['id'], r['lineage'], r['family'], list(r['members']), r.get('run', '')) for r in readers))
    return hashlib.blake2b(json.dumps(rows).encode('utf-8'), digest_size=8).hexdigest()
SHARED_LINEAGES = {'cxr': {'torchxrayvision', 'dinov3', 'medgemma', 'chexzero', 'chexpert_lb_hieupham', 'chexpert_lb_desmond'}, 'ct': {'ct_a'}, 'vlm38': {'gemma', 'medgemma', 'internvl', 'qwen', 'mistral'}}

def by_id() -> Dict[str, Dict]:
    return {r['id']: r for r in READERS}

def readers_of(tag: str, include_checks: bool=False) -> List[Dict]:
    if tag not in TAGS:
        raise ValueError(f'unknown tag {tag!r}')
    return [r for r in READERS if r['tag'] == tag and (include_checks or r['role'] == 'reader')]

def checkpoint_reader(base: Dict, stem: str, run: str) -> Dict:
    return {**base, 'id': f"{base['id'].rsplit('_', 1)[0]}_{stem}", 'family': 'end_to_end', 'members': (), 'source': f"{base['source']} {stem}", 'run': run}

def ai_pair_type(a: Dict, b: Dict) -> Optional[str]:
    if a['id'] == b['id'] or _member_of(a, b) or _member_of(b, a):
        return None
    if a.get('run') and a.get('run') == b.get('run'):
        return None
    return 'AA-same' if a['lineage'] == b['lineage'] else 'AA-cross'

def _member_of(ensemble: Dict, reader: Dict) -> bool:
    for m in ensemble['members']:
        if m == reader['id'] or (m.endswith('*') and reader['id'].startswith(m[:-1]) and (reader['family'] != 'ensemble')):
            return True
    return False

def check_registry() -> None:
    ids = [r['id'] for r in READERS]
    if len(ids) != len(set(ids)):
        raise ValueError('a reader id repeats in the registry')
    for r in READERS:
        if r['tag'] not in TAGS or r['family'] not in FAMILIES or r['role'] not in ROLES:
            raise ValueError(f"{r['id']}: tag, family, or role outside the registry vocabulary")
        absent = [m for m in r['members'] if not m.endswith('*') and m not in ids]
        if absent:
            raise ValueError(f"{r['id']}: members {absent} are not registered")
    for tag, want in SHARED_LINEAGES.items():
        lineages = [r['lineage'] for r in readers_of(tag) + (readers_of('vlm') if tag == 'cxr' else [])]
        shared = {x for x in lineages if lineages.count(x) > 1}
        if shared | ({'chexzero'} if tag == 'cxr' else set()) != want:
            raise ValueError(f'[{tag}] shared lineages {sorted(shared)} differ from the expected lineages {sorted(want)}')
