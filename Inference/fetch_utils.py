"""
Inference/fetch_utils.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from typing import Dict, List, Optional, Sequence
from Inference.resume_utils import MissingInput
STAMP = '.fetched.json'
OFFLINE_ENV = 'TANDEM_FETCH'

def _offline(what: str) -> None:
    if os.environ.get(OFFLINE_ENV, '').lower() == 'off':
        raise MissingInput(f'[fetch] {what} is absent, and fetching is off ({OFFLINE_ENV}=off)')

def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()

def _matches(path: str, size: Optional[int], md5: Optional[str]) -> bool:
    if not os.path.isfile(path) or (size is not None and os.path.getsize(path) != int(size)):
        return False
    return md5 is None or _md5(path) == md5

def _remove(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.exists(path):
        os.remove(path)

def fetch_url(url: str, dest: str, size: Optional[int]=None, md5: Optional[str]=None, what: str='') -> str:
    what = what or os.path.basename(dest)
    if _matches(dest, size, md5):
        return dest
    _offline(what)
    from tqdm import tqdm
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = f'{dest}.{os.getpid()}.part'
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, 'wb') as f:
            total = int(r.headers.get('Content-Length') or 0) or None
            with tqdm(total=total, unit='B', unit_scale=True, desc=f'[fetch] {what}', leave=False) as bar:
                for block in iter(lambda: r.read(1 << 20), b''):
                    f.write(block)
                    bar.update(len(block))
    except OSError as e:
        _remove(part)
        raise MissingInput(f'[fetch] {what} could not be downloaded from {url} ({type(e).__name__}: {e}); run it on a machine with internet access') from e
    if not _matches(part, size, md5):
        got = os.path.getsize(part)
        _remove(part)
        raise RuntimeError(f'[fetch] {url} gave {got} bytes, which do not match the size {size} and md5 {md5} of {what}')
    os.replace(part, dest)
    return dest

def _stamp_ok(folder: str, stamp: Dict, required: Sequence[str]) -> bool:
    path = os.path.join(folder, STAMP)
    if not os.path.isfile(path):
        return False
    with open(path, encoding='utf-8') as f:
        if json.load(f) != stamp:
            return False
    return all((os.path.exists(os.path.join(folder, r)) for r in required))

def _refuse_other(folder: str, stamp: Dict) -> None:
    if os.path.exists(folder) and os.listdir(folder):
        raise MissingInput(f'[fetch] {folder} exists without the record of {stamp}; remove it, so that the fetch takes the pinned version')

def _into_place(partial: str, folder: str, stamp: Dict, required: Sequence[str]) -> str:
    missing = [r for r in required if not os.path.exists(os.path.join(partial, r))]
    if missing:
        _remove(partial)
        raise RuntimeError(f'[fetch] the fetch of {stamp} lacks {missing[:3]}')
    with open(os.path.join(partial, STAMP), 'w', encoding='utf-8') as f:
        json.dump(stamp, f, sort_keys=True)
    if os.path.isdir(folder) and (not os.listdir(folder)):
        os.rmdir(folder)
    try:
        os.replace(partial, folder)
    except OSError:
        _remove(partial)
        if not _stamp_ok(folder, stamp, required):
            raise
    return folder

def fetch_github(repo: str, commit: str, folder: str, required: Sequence[str]=()) -> str:
    stamp = {'github': repo, 'commit': commit}
    if _stamp_ok(folder, stamp, required):
        return folder
    _refuse_other(folder, stamp)
    _offline(f'{repo} at {commit[:12]}')
    parent = os.path.dirname(os.path.abspath(folder))
    archive = fetch_url(f'https://codeload.github.com/{repo}/zip/{commit}', os.path.join(parent, f'.{os.path.basename(folder)}.{commit[:12]}.{os.getpid()}.zip'), what=f'{repo} at {commit[:12]}')
    partial, unpacked = (f'{folder}.{os.getpid()}.partial', f'{folder}.{os.getpid()}.unpacked')
    _remove(partial)
    _remove(unpacked)
    with zipfile.ZipFile(archive) as z:
        tops = {n.split('/', 1)[0] for n in z.namelist()}
        if len(tops) != 1:
            raise RuntimeError(f'[fetch] the archive of {repo} at {commit[:12]} has {len(tops)} top folders, not 1')
        z.extractall(unpacked)
    os.replace(os.path.join(unpacked, tops.pop()), partial)
    _remove(unpacked)
    _remove(archive)
    return _into_place(partial, folder, stamp, required)

def fetch_hf_snapshot(repo_id: str, revision: str, folder: str, required: Sequence[str]=(), allow: Optional[List[str]]=None, token=None) -> str:
    stamp = {'huggingface': repo_id, 'revision': revision}
    if _stamp_ok(folder, stamp, required):
        return folder
    _refuse_other(folder, stamp)
    _offline(f'{repo_id} at {revision[:12]}')
    from huggingface_hub import snapshot_download
    partial = f'{folder}.{os.getpid()}.partial'
    _remove(partial)
    try:
        snapshot_download(repo_id, revision=revision, local_dir=partial, allow_patterns=allow, token=token)
    except Exception as e:
        _remove(partial)
        raise MissingInput(f'[fetch] {repo_id} at {revision[:12]} could not be downloaded ({type(e).__name__}: {e})') from e
    _remove(os.path.join(partial, '.cache'))
    return _into_place(partial, folder, stamp, required)

def fetch_hf_file(repo_id: str, filename: str, revision: str, token=None, cache_dir: Optional[str]=None) -> str:
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo_id, filename, revision=revision, token=token, cache_dir=cache_dir, local_files_only=True)
    except Exception:
        pass
    _offline(f'{repo_id}/{filename}')
    try:
        return hf_hub_download(repo_id, filename, revision=revision, token=token, cache_dir=cache_dir)
    except Exception as e:
        raise MissingInput(f'[fetch] {repo_id}/{filename} at {revision[:12]} could not be downloaded ({type(e).__name__}: {e})') from e

def fetch_gdrive_folder(url: str, folder: str, names: Sequence[str]) -> str:
    if all((os.path.isfile(os.path.join(folder, n)) for n in names)):
        return folder
    _offline(f'the files of {url}')
    try:
        import gdown
    except ImportError as e:
        raise MissingInput(f'[fetch] the Google Drive folder {url} needs the package gdown (pip install gdown)') from e
    partial = f'{folder}.{os.getpid()}.partial'
    _remove(partial)
    os.makedirs(partial)
    try:
        gdown.download_folder(url=url, output=partial, quiet=False)
    except (OSError, ValueError, gdown.exceptions.DownloadError, gdown.exceptions.FileURLRetrievalError) as e:
        _remove(partial)
        raise MissingInput(f'[fetch] the Google Drive folder {url} could not be downloaded ({type(e).__name__}: {e})') from e
    found: Dict[str, str] = {}
    for root, _, files in os.walk(partial):
        for f in files:
            found.setdefault(f, os.path.join(root, f))
    missing = [n for n in names if n not in found]
    if missing:
        _remove(partial)
        raise RuntimeError(f'[fetch] the Google Drive folder {url} lacks {missing}')
    os.makedirs(folder, exist_ok=True)
    for n in names:
        os.replace(found[n], os.path.join(folder, n))
    _remove(partial)
    return folder

def fetch_zip_member(url: str, md5: str, member: str, dest: str, size: Optional[int]=None, what: str='') -> str:
    if _matches(dest, size, None):
        return dest
    archive = fetch_url(url, f'{dest}.{os.getpid()}.zip', md5=md5, what=what or f'the archive of {os.path.basename(dest)}')
    part = f'{dest}.{os.getpid()}.part'
    with zipfile.ZipFile(archive) as z, z.open(member) as src, open(part, 'wb') as out:
        shutil.copyfileobj(src, out)
    _remove(archive)
    if not _matches(part, size, None):
        got = os.path.getsize(part)
        _remove(part)
        raise RuntimeError(f'[fetch] {member} of {url} has {got} bytes, not {size}')
    os.replace(part, dest)
    return dest
