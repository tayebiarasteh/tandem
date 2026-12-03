"""
readers_cxr/controlled.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import os
from typing import Dict, List
import numpy as np
from config.serde import read_config
from data_loader.build_utils import file_signature
from data_loader.references import table_path
from encoders.cache_utils import cache_is_current, embedding_cache_path
from encoders.extract_embeddings import image_table
from encoders.panel import export_hf_token, resolve_hf_token
from Inference.resume_utils import MissingInput, append_status, run_build_unit, run_build_units, status_path, write_npz_atomic
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1
WIDTH = {'vit_s': 384, 'vit_b': 768}
SECOND_RECIPE_OBJECTIVE = {'ssl': 'simclr', 'supervised': 'supervised', 'image_text': 'image_text'}
SECOND_RECIPE_REPORT = {'natural': 'natural', 'balanced': 'natural', 'scrubbed': 'scrubbed', 'amplified': 'demographic'}
SECOND_RECIPE_DATA = {'natural': 'second_natural', 'balanced': 'second_balanced', 'scrubbed': 'second_natural', 'amplified': 'second_natural'}

def _model(rid: str, source: str, checkpoint: str, data: str, objective: str, init: str, size: str, seed: int, recipe: str, label_form: str='', report: str='') -> Dict:
    return {'id': rid, 'tag': 'ctrl', 'family': 'head', 'developer': 'this lab', 'lineage': f'ctrl_{recipe}', 'source': source, 'checkpoint': checkpoint, 'encoder': rid, 'members': (), 'role': 'reader', 'released_thresholds': False, 'data': data, 'objective': objective, 'label_form': label_form, 'report': report or ('natural' if objective == 'image_text' else 'none'), 'init': init, 'size': size, 'seed': int(seed), 'recipe': recipe, 'backbone_impl': 'dinov3' if init.startswith('dinov3') else 'standard_vit'}

def controlled_models(cfg: Dict) -> List[Dict]:
    c = cfg['controlled']
    first, root = (c['first_recipe'], c['first_recipe_ckpts'])
    out = []
    for obj in first['objectives']:
        for init, bbs, n in (('dinov3', first['backbones'], first['n_seeds']), ('random', first['random_arm']['backbones'], first['random_arm']['n_seeds'])):
            for bb in bbs:
                for seed in range(int(n)):
                    run = f'cxr__{obj}__{bb}__{init}__seed{seed}'
                    out.append(_model(f'ctrl__{run}', 'first_recipe', os.path.join(root, run), 'first_cxr', obj, init, bb, seed, 'first_recipe'))
    dp = first['disjoint_pair']
    for half in ('cxrh1', 'cxrh2'):
        for seed in range(int(dp['n_seeds'])):
            run = f"{half}__{dp['objective']}__{dp['backbone']}__dinov3__seed{seed}"
            out.append(_model(f'ctrl__{run}', 'first_recipe', os.path.join(root, run), half, dp['objective'], 'dinov3', dp['backbone'], seed, 'first_recipe'))
    gr = first['granularity']
    for form in gr['forms']:
        for bb in gr['backbones']:
            for seed in range(int(gr['n_seeds'])):
                run = f'taix__{form}__{bb}__dinov3__seed{seed}'
                out.append(_model(f'ctrl__{run}', 'first_recipe', os.path.join(root, run), 'taix', 'supervised', 'dinov3', bb, seed, 'first_recipe', label_form=form))
    for fid in c['second_recipe_runs']:
        _, obj, bb, _init, comp, seed = fid.split('__')
        out.append(_model(f'ctrl__second__{fid}', 'second_recipe', os.path.join(c['second_recipe_ckpts'], f'{fid}.pt'), SECOND_RECIPE_DATA[comp], SECOND_RECIPE_OBJECTIVE[obj], 'dinov3', bb, int(seed.replace('seed', '')), 'second_recipe', report=SECOND_RECIPE_REPORT[comp] if obj == 'image_text' else 'none'))
    return out

def by_run(cfg: Dict) -> Dict[str, Dict]:
    return {m['id']: m for m in controlled_models(cfg)}

def checkpoint_identity(m: Dict) -> Dict:
    if m['source'] == 'first_recipe':
        flag = os.path.join(m['checkpoint'], 'done.flag')
        if not os.path.exists(flag):
            raise MissingInput(f"[controlled_reads] {m['id']}: the cell has no done.flag at {flag}; it is not finished or not on this machine")
        with open(flag, 'rb') as f:
            return {'done_flag': hashlib.blake2b(f.read(), digest_size=16).hexdigest()}
    if not os.path.exists(m['checkpoint']):
        raise MissingInput(f"[controlled_reads] {m['id']}: the controlled checkpoint is absent at {m['checkpoint']}")
    size = os.path.getsize(m['checkpoint'])
    h = hashlib.blake2b(digest_size=16)
    with open(m['checkpoint'], 'rb') as f:
        h.update(f.read(16 * 1024 ** 2))
        f.seek(max(0, size - 16 * 1024 ** 2))
        h.update(f.read())
    return {'size': int(size), 'head_tail': h.hexdigest()}

def load_model(m: Dict, cfg: Dict, device: str):
    import torch
    if m['source'] == 'first_recipe':
        model_pt = os.path.join(m['checkpoint'], 'model.pt')
        if os.path.exists(model_pt):
            import timm
            model = timm.create_model('vit_small_patch16_224' if m['size'] == 'vit_s' else 'vit_base_patch16_224', pretrained=False, num_classes=0)
            model.load_state_dict(torch.load(model_pt, map_location='cpu'))
        else:
            from transformers import AutoModel
            from encoders.image_encoders import checked_load
            model = checked_load(AutoModel, m['checkpoint'], None, m['id'], trust_remote_code=True)
        return model.to(device).eval()
    from transformers import AutoModel
    blob = torch.load(m['checkpoint'], map_location='cpu', weights_only=False)
    if 'state_dict' not in blob or 'backbone_hf_id' not in blob:
        raise MissingInput(f"[controlled_reads] {m['checkpoint']} has {sorted(blob)}, not a controlled checkpoint")
    token = resolve_hf_token(cfg)
    export_hf_token(token)
    from encoders.image_encoders import _from_pretrained
    model = _from_pretrained(AutoModel, str(blob['backbone_hf_id']), token, trust_remote_code=True)
    missing, _ = model.load_state_dict(blob['state_dict'], strict=False)
    hard = [k for k in missing if not k.startswith(('head.', 'proj.', 'img_proj.', 'txt_proj.'))]
    if hard:
        raise RuntimeError(f"[controlled_reads] {m['id']}: {len(hard)} backbone weights are missing from the checkpoint (first {hard[:3]}), so the model would be partly its initialization")
    return model.to(device).eval()

def eval_transform():
    from torchvision import transforms
    return transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def raw_cls(model, batch):
    import torch
    batch = batch.to(dtype=next(model.parameters()).dtype)
    with torch.no_grad():
        if hasattr(model, 'forward_features'):
            feats = model.forward_features(batch)
            return (feats[:, 0, :] if feats.dim() == 3 else feats).float()
        return model(pixel_values=batch).last_hidden_state[:, 0, :].float()

def forward_cls(model, batch):
    import torch
    return torch.nn.functional.normalize(raw_cls(model, batch), p=2, dim=-1).cpu().numpy()

class _Images:

    def __init__(self, paths: List[str], tfm):
        self.paths, self.tfm = (paths, tfm)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        from PIL import Image
        with Image.open(self.paths[k]) as im:
            return self.tfm(im.convert('RGB'))

def _unit(cfg: Dict, root: str, m: Dict, dataset: str, identity: Dict, state: Dict):
    c = cfg['controlled']
    table = image_table(cfg, dataset)
    ids = table['image_id'].astype(str).tolist()
    paths = [os.path.join(root, p) for p in table[c['source_column']]]
    out = embedding_cache_path(cfg, m['id'], dataset)
    params = {'stage': 'controlled_reads', 'version': VERSION, 'model': m['id'], 'checkpoint': identity, 'dataset': dataset, 'source_column': c['source_column'], 'transform': 'resize224_crop224_imagenet', 'images': file_signature(table_path(cfg, dataset, 'images'))}

    def build():
        from torch.utils.data import DataLoader
        from tqdm import tqdm
        from Inference.gpu_utils import gpu_device, in_halves
        if 'model' not in state:
            state['device'] = gpu_device(cfg, f"controlled_reads {m['id']}")
            state['model'] = load_model(m, cfg, state['device'])
        loader = DataLoader(_Images(paths, eval_transform()), batch_size=int(c['batch_size']), shuffle=False, num_workers=int(c['num_workers']))
        parts = []
        for k, batch in enumerate(tqdm(loader, desc=f"{m['id'][6:40]}|{dataset}", unit='batch', leave=False)):
            emb = np.concatenate(in_halves(lambda a, b: forward_cls(state['model'], batch[a:b].to(state['device'])), len(batch), f"controlled_reads {m['id']}"))
            if k == 0 and emb.shape[1] != WIDTH[m['size']]:
                raise RuntimeError(f"[controlled_reads] {m['id']}: the first batch is {emb.shape[1]} wide, while a {m['size']} is {WIDTH[m['size']]}; the wrong backbone loaded")
            parts.append(emb)
        emb = np.concatenate(parts).astype(np.float32)
        if not np.isfinite(emb).all():
            raise RuntimeError(f"[controlled_reads] {m['id']} {dataset}: non-finite features; nothing is written")
        write_npz_atomic(out, embeddings=emb, image_ids=np.array(ids, dtype=object), case_ids=np.array(table['case_id'].astype(str), dtype=object))
        append_status(status_path(cfg, 'controlled_reads'), f"{m['id']} {dataset}: {emb.shape}")

    def valid():
        return cache_is_current(out, ids, WIDTH[m['size']], f"{m['id']}|{dataset}")
    tag = f"controlled_reads_{m['id']}__{dataset}"
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def _release(state: Dict) -> None:
    if state:
        import gc
        import torch
        state.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def _read_all(cfg_path: str, reader: str, models: Dict[str, Dict], make_unit, stage: str) -> None:
    full = read_config(cfg_path)
    cfg = full[PROJECT]
    if reader not in models:
        raise KeyError(f'[{stage}] {reader} is not one of the {len(models)} requested models, the first {sorted(models)[:2]}')
    m = models[reader]
    identity = checkpoint_identity(m)
    if m.get('head') and (not os.path.exists(m['head'])):
        raise MissingInput(f"[{stage}] {reader}: no head at {m['head']}; the cell is not on this machine")
    attempts, skipped, state = ([], [], {})
    for dataset in cfg['controlled']['datasets']:
        try:
            attempts.append(make_unit(cfg, full['datasets_root'], m, dataset, identity, state))
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
    try:
        if attempts:
            run_build_units(attempts, f'[{stage} {reader}]')
    finally:
        _release(state)
    if skipped:
        raise MissingInput(f'[{stage} {reader}] {len(skipped)} dataset(s) skipped: ' + '; '.join(skipped))

def main_controlled_reads(cfg_path: str, reader: str) -> None:
    _read_all(cfg_path, reader, by_run(read_config(cfg_path)[PROJECT]), _unit, 'controlled_reads')

def main_controlled_points(cfg_path: str, dataset: str) -> None:
    from analysis.operating_points import main_operating_points
    from readers_cxr.public import finding_scores
    main_operating_points(cfg_path, dataset, controlled_models, finding_scores, score_cache_path, panel='ctrl')
