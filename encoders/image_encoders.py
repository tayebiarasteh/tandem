"""
encoders/image_encoders.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import gc
import json
import os
from functools import lru_cache
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from encoders.panel import export_hf_token, resolve_hf_token
from Inference.hub_utils import hub_load
_DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '30')

def _l2(x: torch.Tensor) -> np.ndarray:
    return F.normalize(x.float(), p=2, dim=-1).cpu().numpy()

def _from_pretrained(cls, hf_id: str, token, **kwargs):
    return hub_load(lambda local: cls.from_pretrained(hf_id, token=token, local_files_only=local, **kwargs))

def checked_load(cls, hf_id: str, token, name: str, within: str='', **kwargs):
    model, info = _from_pretrained(cls, hf_id, token, output_loading_info=True, **kwargs)
    keys = [k for k in info.get('missing_keys', []) or [] if not k.startswith('pooler.')] + [str(x) for x in info.get('mismatched_keys', []) or []]
    bad = [k for k in keys if within in k]
    if bad:
        raise RuntimeError(f'[load] {name}: {len(bad)} weights of {hf_id} are missing from the checkpoint or re-initialized (first {bad[:3]}), so the model would be partly its random initialization; nothing is extracted')
    return model

def _clean_clip_like(hf_id: str, token, name: str):
    import transformers as tf
    from transformers import AutoConfig
    conf = _from_pretrained(AutoConfig, hf_id, token)
    by_type = {'siglip': ['SiglipModel', 'Siglip2Model'], 'siglip2': ['Siglip2Model', 'SiglipModel'], 'clip': ['CLIPModel']}
    order = []
    for n in list(getattr(conf, 'architectures', []) or []) + by_type.get(str(getattr(conf, 'model_type', '')), []) + ['CLIPModel', 'SiglipModel']:
        if n not in order:
            order.append(n)
    errors = []
    for n in order:
        cls = getattr(tf, n, None)
        if cls is None:
            continue
        try:
            model, info = _from_pretrained(cls, hf_id, token, output_loading_info=True)
        except TimeoutError:
            raise
        except Exception as e:
            errors.append(f'{n}: {type(e).__name__}: {str(e)[:120]}')
            continue
        bad = list(info.get('missing_keys', []) or []) + [str(x) for x in info.get('mismatched_keys', []) or []]
        if bad or not hasattr(model, 'get_image_features'):
            errors.append(f'{n}: {len(bad)} missing or re-initialized weights' if bad else f'{n}: no get_image_features')
            del model
            continue
        return model
    raise RuntimeError(f'[load] {name}: no class loads {hf_id} cleanly. Tried:\n  ' + '\n  '.join(errors))

def _vlm_vision_tower(hf_id: str, token, attr: str):
    import transformers as tf
    from transformers import AutoConfig
    conf = _from_pretrained(AutoConfig, hf_id, token)
    arch = (getattr(conf, 'architectures', None) or [None])[0]
    cls = getattr(tf, arch, None) if arch else None
    if cls is None:
        raise RuntimeError(f'[load] {hf_id} declares the architecture {arch!r}, which this transformers does not provide')
    full = checked_load(cls, hf_id, token, hf_id, within=attr.split('.')[-1], dtype=torch.bfloat16, low_cpu_mem_usage=True)
    node = full
    for part in attr.split('.'):
        node = getattr(node, part)
    for name, child in list(full.named_children()):
        if child is not node:
            setattr(full, name, None)
    inner = getattr(full, 'model', None)
    if inner is not None and inner is not node:
        for name, child in list(inner.named_children()):
            if child is not node:
                setattr(inner, name, None)
    del full
    gc.collect()
    return node

def spec_key(spec: Dict) -> str:
    return json.dumps(spec, sort_keys=True)

@lru_cache(maxsize=2)
def load_encoder(name: str, spec_json: str, token_holder: Tuple, device: str):
    spec = json.loads(spec_json)
    token = dict(token_holder).get('hf_token')
    export_hf_token(token)
    kind, hf_id = (spec['type'], spec['hf_id'])
    dtype = _DTYPES[spec['dtype']]
    if kind == 'dino_cls':
        from transformers import AutoImageProcessor, AutoModel
        model = checked_load(AutoModel, hf_id, token, name)
        return (model.to(device=device, dtype=dtype).eval(), _from_pretrained(AutoImageProcessor, hf_id, token))
    if kind == 'open_clip':
        import open_clip
        model, _, preprocess = hub_load(lambda local: open_clip.create_model_and_transforms(f'hf-hub:{hf_id}'))
        return (model.to(device=device, dtype=dtype).eval(), preprocess)
    if kind == 'clip_pooled':
        from transformers import AutoProcessor
        model = _clean_clip_like(hf_id, token, name)
        return (model.to(device=device, dtype=dtype).eval(), _from_pretrained(AutoProcessor, hf_id, token))
    if kind == 'vlm_vision':
        from transformers import AutoProcessor
        tower = _vlm_vision_tower(hf_id, token, spec['vision_attr'])
        return (tower.to(device=device, dtype=dtype).eval(), _from_pretrained(AutoProcessor, hf_id, token))
    if kind == 'biovil':
        from health_multimodal.image.utils import ImageModelType, get_image_inference
        engine = get_image_inference(ImageModelType.BIOVIL_T)
        engine.to(device)
        engine.model.freeze_encoder = True
        return (engine, None)
    if kind == 'timm_cls':
        return _timm_cls(hf_id, spec, device, dtype)
    if kind == 'conch':
        return _conch(hf_id, token, device, dtype)
    raise ValueError(f'[load] {name}: unknown encoder type {kind!r}')

def gated_access(error: Exception) -> bool:
    text = f'{type(error).__name__} {error}'.lower()
    return any((k in text for k in ('401', '403', 'gated', 'restricted', 'access to model')))

def _missing_package(name: str, package: str, error: Exception):
    from Inference.resume_utils import MissingInput
    return MissingInput(f'[load] {name} needs the {package} package in the environment ({error})')
TIMM_KEYS = ('img_size', 'patch_size', 'depth', 'num_heads', 'init_values', 'embed_dim', 'mlp_ratio', 'no_embed_class', 'reg_tokens', 'dynamic_img_size')

def _timm_cls(hf_id: str, spec: Dict, device: str, dtype):
    import timm
    kwargs = dict(spec.get('timm_kwargs', {}))
    unknown = sorted(set(kwargs) - set(TIMM_KEYS))
    if unknown:
        raise ValueError(f'[load] {hf_id}: timm arguments {unknown} are not among {TIMM_KEYS}')
    if spec.get('swiglu'):
        kwargs.update(mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    model = hub_load(lambda local: timm.create_model(f'hf-hub:{hf_id}', pretrained=True, num_classes=0, **kwargs))
    transform = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
    return (model.to(device=device, dtype=dtype).eval(), transform)

def _conch(hf_id: str, token, device: str, dtype):
    try:
        from conch.open_clip_custom import create_model_from_pretrained
    except ImportError as e:
        raise _missing_package('CONCH', 'conch package of git+https://github.com/mahmoodlab/CONCH.git', e) from e
    from torchvision import transforms
    model, _ = hub_load(lambda local: create_model_from_pretrained('conch_ViT-B-16', checkpoint_path=f'hf_hub:{hf_id}', hf_auth_token=token))
    transform = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])])
    return (model.visual.to(device=device, dtype=dtype).eval(), transform)

def _image_inputs(processor, images: List[Image.Image]):
    proc = getattr(processor, 'image_processor', processor)
    out = proc(images=images, return_tensors='pt')
    return out['pixel_values']

def encode(name: str, spec: Dict, model, processor, images: List[Image.Image], paths: List[str], device: str) -> np.ndarray:
    kind = spec['type']
    dtype = _DTYPES[spec['dtype']]
    with torch.no_grad():
        if kind == 'dino_cls':
            out = model(pixel_values=_image_inputs(processor, images).to(device=device, dtype=dtype))
            return _l2(out.last_hidden_state[:, 0, :])
        if kind == 'open_clip':
            pixels = torch.stack([processor(im.convert('RGB')) for im in images]).to(device=device, dtype=dtype)
            return _l2(model.encode_image(pixels))
        if kind == 'clip_pooled':
            out = model.get_image_features(pixel_values=_image_inputs(processor, images).to(device=device, dtype=dtype))
            if not isinstance(out, torch.Tensor):
                pooled = getattr(out, 'pooler_output', None)
                proj = getattr(model, 'visual_projection', None)
                if pooled is None:
                    raise RuntimeError(f'[encode] {name}: get_image_features returned {type(out).__name__} without pooler_output')
                out = proj(pooled) if proj is not None and pooled.shape[-1] == proj.in_features != proj.out_features else pooled
            return _l2(out)
        if kind == 'vlm_vision':
            out = model(pixel_values=_image_inputs(processor, images).to(device=device, dtype=dtype))
            hidden = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
            return _l2(hidden.mean(dim=1))
        if kind == 'biovil':
            from pathlib import Path
            return _l2(torch.stack([model.get_projected_global_embedding(Path(p)).detach().float().cpu() for p in paths]))
        if kind in ('timm_cls', 'conch'):
            pixels = torch.stack([processor(im.convert('RGB')) for im in images]).to(device=device, dtype=dtype)
            out = model(pixels) if kind == 'conch' else model.forward_features(pixels)
            out = out[0] if isinstance(out, (tuple, list)) else out
            return _l2(out[:, 0, :] if out.dim() == 3 else out)
    raise ValueError(f'[encode] {name}: unknown encoder type {kind!r}')

def encode_with_oom_retry(name: str, spec: Dict, model, processor, images: List[Image.Image], paths: List[str], device: str) -> np.ndarray:
    oom = False
    try:
        return encode(name, spec, model, processor, images, paths, device)
    except torch.cuda.OutOfMemoryError:
        oom = True
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not oom:
        raise RuntimeError('unreachable')
    if len(images) == 1:
        free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
        raise torch.cuda.OutOfMemoryError(f'[encode] {name}: out of memory at a batch of 1 image with {free / 1024 ** 3:.1f} of {total / 1024 ** 3:.1f} GiB free, which no batch size can fix')
    half = len(images) // 2
    first = encode_with_oom_retry(name, spec, model, processor, images[:half], paths[:half], device)
    second = encode_with_oom_retry(name, spec, model, processor, images[half:], paths[half:], device)
    return np.concatenate([first, second], axis=0)

def token_holder(cfg: Dict) -> Tuple:
    return (('hf_token', resolve_hf_token(cfg)),)

def release_encoders() -> None:
    load_encoder.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
