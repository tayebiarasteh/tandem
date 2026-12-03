"""
readers_ct/ct_a.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
import math
import os
from typing import Dict, List, Optional
import numpy as np
from config.serde import read_config
from data_loader.build_utils import content_signature, file_signature, require_files
from data_loader.volume_utils import read_oriented
from Inference.resume_utils import MissingInput, append_status, digest_file, run_build_unit, run_build_units, status_path, trained_model_valid, write_json_atomic, write_npz_atomic
from Inference.stats_utils import auroc
from readers.panel import by_id
from readers_ct.ct_data import FINDINGS, bhsd_slice_labels, bhsd_volumes, cq500_volumes, rsna_training, volume_slices
from readers_cxr.public import score_cache_path
PROJECT = 'Tandem'
VERSION = 1
READERS = ('ct__ct_a_seed0', 'ct__ct_a_seed1', 'ct__ct_d')

class TrainingStopped(Exception):
    pass

def seed_of(reader: str, cfg: Optional[Dict]=None) -> int:
    if reader not in READERS:
        raise KeyError(f'[operating_points] {reader} is not a trained head CT reader; the readers are {READERS}')
    if reader == 'ct__ct_d':
        if cfg is None:
            raise ValueError('[operating_points] the seed of CT-D is a key of the config')
        return int(cfg['ct']['ct_d']['seed'])
    return int(reader.rsplit('seed', 1)[1])

def settings(cfg: Dict, reader: str) -> Dict:
    seed_of(reader, cfg)
    return {**cfg['ct']['ct_a'], **cfg['ct']['ct_d']} if reader == 'ct__ct_d' else dict(cfg['ct']['ct_a'])

def input_kind(cfg: Dict, reader: str) -> str:
    return str(settings(cfg, reader).get('input', 'windows'))

def adjacent_rows(series: np.ndarray) -> np.ndarray:
    series = np.asarray(series)
    idx = np.arange(len(series))
    prev = np.where(np.r_[False, series[1:] == series[:-1]], idx - 1, idx)
    after = np.where(np.r_[series[:-1] == series[1:], False], idx + 1, idx)
    return np.stack([prev, idx, after], axis=1)

def reader_slices(cfg: Dict, kind: str, path: str) -> np.ndarray:
    c = cfg['ct']
    if kind == 'windows':
        return volume_slices(path, c['windows'], int(c['image_size']))
    if kind != 'adjacent_brain':
        raise ValueError(f'[operating_points] unknown input {kind!r}')
    brain = volume_slices(path, [c['windows'][0]], int(c['image_size']))[..., 0]
    idx = np.arange(len(brain))
    return np.stack([brain[np.maximum(idx - 1, 0)], brain, brain[np.minimum(idx + 1, len(brain) - 1)]], axis=-1)

def create_model(a: Dict, n_out: int, pretrained: bool=True):
    import timm
    from Inference.hub_utils import hub_load
    load = lambda local: timm.create_model(a['timm_id'], pretrained=pretrained, num_classes=n_out)
    return hub_load(load) if pretrained else load(True)

def _json(path: str) -> Dict:
    with open(path) as f:
        return json.load(f)

def _normalize(x, mean, std):
    import torch
    return (x - torch.tensor(mean, dtype=x.dtype).view(1, -1, 1, 1)) / torch.tensor(std, dtype=x.dtype).view(1, -1, 1, 1)

class _Slices:

    def __init__(self, root: str, files: List[str], labels: np.ndarray, size: int, seed: int, epoch: int, aug: Dict, neighbors: Optional[np.ndarray]=None):
        self.root, self.files, self.labels, self.size, self.seed, self.epoch, self.aug = (root, files, labels, size, seed, epoch, aug)
        self.neighbors = neighbors

    def __len__(self):
        return len(self.files)

    def _image(self, j: int) -> np.ndarray:
        from PIL import Image
        with Image.open(os.path.join(self.root, self.files[j])) as im:
            return np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0

    def __getitem__(self, i):
        import torch
        import torchvision.transforms.functional as TF
        if self.neighbors is None:
            x = torch.from_numpy(self._image(i)).permute(2, 0, 1)
        else:
            x = torch.from_numpy(np.stack([self._image(int(j))[..., 0] for j in self.neighbors[i]]))
        if x.shape[1] != self.size or x.shape[2] != self.size:
            x = TF.resize(x, [self.size, self.size], antialias=True)
        rng = np.random.default_rng([self.seed, self.epoch, i])
        flip, angle, scale, tx, ty = (rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
        if flip < float(self.aug['flip']):
            x = TF.hflip(x)
        shift = float(self.aug['translate']) * self.size
        x = TF.affine(x, angle=float(self.aug['degrees']) * angle, translate=[int(round(shift * tx)), int(round(shift * ty))], scale=1.0 + float(self.aug['scale']) * scale, shear=[0.0], interpolation=TF.InterpolationMode.BILINEAR, fill=0.0)
        return (x, torch.from_numpy(self.labels[i].astype(np.float32)))

def _predict(model, slices: np.ndarray, mean, std, device: str, batch: int) -> np.ndarray:
    import torch
    from Inference.gpu_utils import in_halves

    def run(part: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(part.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            return torch.sigmoid(model(_normalize(x, mean, std).to(device)).float()).cpu().numpy()
    out = []
    for k in range(0, len(slices), batch):
        part = slices[k:k + batch]
        out += in_halves(lambda a, b: run(part[a:b]), len(part), 'operating_points CT-A')
    return np.concatenate(out) if out else np.zeros((0, len(FINDINGS)), dtype=np.float32)

def bhsd_scores(model, cfg: Dict, mean, std, device: str, kind: str='windows') -> Dict[str, np.ndarray]:
    c = cfg['ct']
    probs, labels, vol = ([], [], [])
    for k, v in enumerate(bhsd_volumes(cfg)):
        probs.append(_predict(model, reader_slices(cfg, kind, v['hu']), mean, std, device, int(c['batch_size_read'])))
        labels.append(bhsd_slice_labels(read_oriented(v['label'])[1], c['bhsd_labels']))
        vol.append(np.full(len(labels[-1]), k))
    return {'probs': np.concatenate(probs), 'labels': np.concatenate(labels), 'volume': np.concatenate(vol)}

def bhsd_auroc(scores: Dict[str, np.ndarray]) -> np.ndarray:
    return np.array([auroc(scores['labels'][:, j], scores['probs'][:, j]) for j in range(len(FINDINGS))])

def _atomic_torch(obj, path: str) -> None:
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)

def _train(cfg: Dict, reader: str, out_dir: str, params: Dict, stop_after: Optional[int]) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from Inference.gpu_utils import backward_in_pieces, gpu_device
    c, a = (cfg['ct'], settings(cfg, reader))
    seed, kind = (seed_of(reader, cfg), input_kind(cfg, reader))
    slices, labels = rsna_training(cfg)
    neighbors = adjacent_rows(slices['series'].to_numpy()) if kind == 'adjacent_brain' else None
    require_files(f'operating_points {reader}', *[os.path.join(c['rsna_dir'], f) for f in slices.groupby('series')['file'].first()])
    device = gpu_device(cfg, f'operating_points {reader}')
    torch.manual_seed(seed)
    model = create_model(a, len(FINDINGS)).to(device)
    mean, std = (list(model.pretrained_cfg['mean']), list(model.pretrained_cfg['std']))
    opt = torch.optim.AdamW(model.parameters(), lr=float(a['lr']), weight_decay=float(a['weight_decay']))
    bs, epochs, size = (int(a['batch_size']), int(a['epochs']), int(c['image_size']))
    per_epoch = math.ceil(len(slices) / bs)
    total, warm = (epochs * per_epoch, max(1, int(a['warmup_steps'])))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total) / total)))
    weights = torch.tensor([float(a['ich_weight']) if f == 'ich' else 1.0 for f in FINDINGS], device=device)
    stamp = json.dumps(params, sort_keys=True, default=str)
    resume = os.path.join(out_dir, 'resume.pt')
    epoch0, step0, done = (0, 0, 0)
    if os.path.exists(resume):
        blob = torch.load(resume, map_location='cpu', weights_only=False)
        if blob['params'] == stamp:
            model.load_state_dict(blob['model'])
            opt.load_state_dict(blob['opt'])
            sched.load_state_dict(blob['sched'])
            epoch0, step0, done = (int(blob['epoch']), int(blob['step']), int(blob['global_step']))
        else:
            for f in os.listdir(out_dir):
                if f.startswith(('resume', 'epoch')):
                    os.remove(os.path.join(out_dir, f))
        del blob

    def save(epoch, step):
        _atomic_torch({'params': stamp, 'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': epoch, 'step': step, 'global_step': done}, resume)
    first = next((p for n, p in model.named_parameters() if not n.startswith(str(model.pretrained_cfg.get('classifier', 'classifier')))))
    pieces: Dict = {}
    for epoch in range(epoch0, epochs):
        begin = step0 if epoch == epoch0 else 0
        order = np.random.default_rng([seed, epoch]).permutation(len(slices))[begin * bs:]
        data = _Slices(c['rsna_dir'], slices['file'].tolist(), labels, size, seed, epoch, a['augment'], neighbors)
        loader = DataLoader(data, batch_size=bs, sampler=order.tolist(), num_workers=int(c['num_workers']), pin_memory=device == 'cuda')
        model.train()
        for k, (x, y) in enumerate(tqdm(loader, desc=f'{reader} epoch {epoch}', initial=begin, total=per_epoch, unit='step')):
            x, y = (_normalize(x, mean, std).to(device, non_blocking=True), y.to(device))

            def piece_loss(i, j, x=x, y=y):
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                    logits = model(x[i:j])
                return (F.binary_cross_entropy_with_logits(logits.float(), y[i:j], reduction='none') * weights).sum(dim=1).mean() / weights.sum()
            opt.zero_grad(set_to_none=True)
            backward_in_pieces(piece_loss, len(x), lambda: opt.zero_grad(set_to_none=True), pieces, f'operating_points {reader}')
            if done == 0 and (first.grad is None or not bool(torch.isfinite(first.grad).all()) or (not bool(first.grad.abs().sum() > 0))):
                raise RuntimeError(f'[operating_points {reader}] the first step left the backbone without a finite, non-zero gradient; nothing trains')
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(a['max_grad_norm']))
            opt.step()
            sched.step()
            done += 1
            if (begin + k + 1) % int(a['ckpt_every']) == 0 or (stop_after is not None and done >= stop_after):
                save(epoch, begin + k + 1)
            if stop_after is not None and done >= stop_after:
                raise TrainingStopped(f'stopped after {done} steps')
        model.eval()
        auc = bhsd_auroc(bhsd_scores(model, cfg, mean, std, device, kind))
        _atomic_torch(model.state_dict(), os.path.join(out_dir, f'epoch{epoch}.pt'))
        write_json_atomic(os.path.join(out_dir, f'epoch{epoch}.json'), {'epoch': epoch, 'bhsd_auroc': dict(zip(FINDINGS, auc.tolist())), 'bhsd_mean_auroc': float(np.nanmean(auc)), 'steps': done})
        append_status(status_path(cfg, 'operating_points'), f'{reader} epoch {epoch}: BHSD mean slice AUROC {np.nanmean(auc):.4f}')
        save(epoch + 1, 0)
    scores = {e: _json(os.path.join(out_dir, f'epoch{e}.json'))['bhsd_mean_auroc'] for e in range(epochs)}
    best = max(scores, key=lambda e: (scores[e], -e))
    _atomic_torch(torch.load(os.path.join(out_dir, f'epoch{best}.pt'), map_location='cpu'), os.path.join(out_dir, 'model.pt'))
    write_json_atomic(os.path.join(out_dir, 'done.flag'), {'reader': reader, 'epoch': best, 'bhsd_mean_auroc': scores, 'mean': mean, 'std': std, 'params': hashlib.blake2b(stamp.encode(), digest_size=8).hexdigest(), 'model': digest_file(os.path.join(out_dir, 'model.pt'))})
    os.remove(resume)

def train_unit(cfg: Dict, reader: str, stop_after: Optional[int]=None):
    c, a = (cfg['ct'], settings(cfg, reader))
    out_dir = os.path.join(c['dir'], 'ckpts', reader)
    model_pt = os.path.join(out_dir, 'model.pt')
    table = os.path.join(c['rsna_dir'], 'slices.csv')
    params = {'stage': 'operating_points', 'version': VERSION, 'reader': reader, 'seed': seed_of(reader, cfg), 'slices': content_signature(table), 'bhsd': file_signature(os.path.join(c['bhsd_dir'], 'preprocess_index_hu.csv')), 'windows': c['windows'], 'image_size': int(c['image_size']), **{k: v for k, v in a.items()}}

    def build():
        _train(cfg, reader, out_dir, params, stop_after)

    def valid():
        return trained_model_valid(out_dir)
    tag = f'operating_points_train__{reader}'
    return (tag, lambda wait: run_build_unit(cfg, tag, model_pt, params, valid, build, wait=wait))

def main_train_ct(cfg_path: str, reader: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    if reader not in by_id():
        raise KeyError(f'[operating_points] {reader} is not in the reader registry')
    run_build_units([train_unit(cfg, reader)], f'[operating_points train {reader}]')

def load_trained(cfg: Dict, reader: str, device: str):
    import torch
    out_dir = os.path.join(cfg['ct']['dir'], 'ckpts', reader)
    flag = os.path.join(out_dir, 'done.flag')
    if not os.path.exists(flag):
        raise MissingInput(f'[operating_points] {reader} has not finished training; run main_train_ct(cfg, {reader!r}) first')
    info = _json(flag)
    model = create_model(settings(cfg, reader), len(FINDINGS), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(out_dir, 'model.pt'), map_location='cpu'))
    return (model.to(device).eval(), info['mean'], info['std'], {'done_flag': file_signature(flag)})

def _read_unit(cfg: Dict, reader: str, dataset: str, state: Dict):
    c = cfg['ct']
    out = score_cache_path(cfg, reader, dataset)
    flag = os.path.join(c['dir'], 'ckpts', reader, 'done.flag')
    index = os.path.join(c[f'{dataset}_dir'], 'preprocess_index_hu.csv')
    kind = input_kind(cfg, reader)
    params = {'stage': 'operating_points', 'version': VERSION, 'reader': reader, 'dataset': dataset, 'model': file_signature(flag), 'volumes': file_signature(index), 'windows': c['windows'], 'image_size': int(c['image_size'])}
    if kind != 'windows':
        params['input'] = kind

    def build():
        from Inference.gpu_utils import gpu_device
        if dataset == 'cq500':
            require_files(f'operating_points {reader} cq500', *cq500_volumes(cfg)[1].values())
        if 'model' not in state:
            state['device'] = gpu_device(cfg, f'operating_points {reader}')
            state['model'], state['mean'], state['std'], _ = load_trained(cfg, reader, state['device'])
        model, mean, std, device = (state['model'], state['mean'], state['std'], state['device'])
        if dataset == 'bhsd':
            s = bhsd_scores(model, cfg, mean, std, device, kind)
            n_vol = int(s['volume'].max()) + 1
            scan = np.stack([s['probs'][s['volume'] == k].max(axis=0) for k in range(n_vol)])
            write_npz_atomic(out, slice_scores=s['probs'].astype(np.float32), slice_labels=s['labels'], slice_volume=s['volume'], scores=scan.astype(np.float32), findings=np.array(FINDINGS, dtype=object), volume_ids=np.array([v['id'] for v in bhsd_volumes(cfg)], dtype=object))
        else:
            cases, paths = cq500_volumes(cfg)
            scores = np.full((len(cases), len(FINDINGS)), np.nan, dtype=np.float32)
            parts, owner = ([], [])
            for i, case in enumerate(cases):
                if case not in paths:
                    continue
                p = _predict(model, reader_slices(cfg, kind, paths[case]), mean, std, device, int(c['batch_size_read']))
                scores[i] = p.max(axis=0)
                parts.append(p)
                owner.append(np.full(len(p), i))
            write_npz_atomic(out, scores=scores, findings=np.array(FINDINGS, dtype=object), case_ids=np.array(cases, dtype=object), slice_scores=np.concatenate(parts).astype(np.float32), slice_case=np.concatenate(owner))
        append_status(status_path(cfg, 'operating_points'), f'{reader} {dataset}: scores written')

    def valid():
        return os.path.exists(out)
    tag = f'operating_points_read__{reader}__{dataset}'
    return (tag, lambda wait: run_build_unit(cfg, tag, out, params, valid, build, wait=wait))

def main_read_ct(cfg_path: str, reader: str) -> None:
    cfg = read_config(cfg_path)[PROJECT]
    seed_of(reader, cfg)
    if not os.path.exists(os.path.join(cfg['ct']['dir'], 'ckpts', reader, 'done.flag')):
        raise MissingInput(f'[operating_points] {reader} has not finished training; run main_train_ct(cfg, {reader!r}) first')
    state, attempts, skipped = ({}, [], [])
    for dataset, check in (('bhsd', bhsd_volumes), ('cq500', cq500_volumes)):
        try:
            check(cfg)
            attempts.append(_read_unit(cfg, reader, dataset, state))
        except MissingInput as e:
            skipped.append(f'{dataset}: {e}')
    try:
        if attempts:
            run_build_units(attempts, f'[operating_points read {reader}]')
    finally:
        _free(state)
    if skipped:
        raise MissingInput(f'[operating_points read {reader}] ' + '; '.join(skipped))

def _free(state: Dict) -> None:
    if state:
        import gc
        import torch
        state.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
