"""
Inference/hub_utils.py
Created on October 30, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '30')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')

@contextmanager
def _offline_cache():
    from huggingface_hub import constants
    old_env, old_flag = (os.environ.get('HF_HUB_OFFLINE'), constants.HF_HUB_OFFLINE)
    os.environ['HF_HUB_OFFLINE'], constants.HF_HUB_OFFLINE = ('1', True)
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = old_flag
        if old_env is None:
            os.environ.pop('HF_HUB_OFFLINE', None)
        else:
            os.environ['HF_HUB_OFFLINE'] = old_env

def _bounded_cache(load, seconds):
    if threading.current_thread() is not threading.main_thread():
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(load)
        try:
            return future.result(timeout=seconds)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        raise TimeoutError(f'model cache loading exceeded {seconds:g} seconds')
    signal.signal(signal.SIGALRM, expired)
    timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return load()
    finally:
        signal.setitimer(signal.ITIMER_REAL, *timer)
        signal.signal(signal.SIGALRM, previous)

def hub_load(load, cache_timeout_s=90.0):
    try:
        with _offline_cache():
            return _bounded_cache(lambda: load(True), cache_timeout_s)
    except TimeoutError:
        raise
    except Exception:
        pass
    if os.environ.get('TANDEM_FETCH', '').lower() == 'off':
        from Inference.resume_utils import MissingInput
        raise MissingInput('model weights are absent from the local cache and TANDEM_FETCH=off')
    return load(False)
