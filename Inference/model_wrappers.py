"""
Inference/model_wrappers.py
Created on October 22, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

import base64
import hashlib
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple
from Inference.parser import classify, p_yes, parse_answer, parser_version
from Inference.resume_utils import GateFailure, MissingInput
from Inference.serving_utils import ProviderUnavailable, call_timeout_s, notice, require_packages, resolve_secret, retry_call
IMAGE_CHECK_QUESTION = 'Is there a white square in this image?'

class NoLogprobs(GateFailure):
    pass

def question(template: str, display: str, noun: str, instruction: str) -> str:
    return f'{template.format(display=display, noun=noun)} {instruction}'

def image_data_url(path: str) -> str:
    kind = 'png' if path.lower().endswith('.png') else 'jpeg'
    with open(path, 'rb') as f:
        return f'data:image/{kind};base64,' + base64.b64encode(f.read()).decode('ascii')

def write_test_image(path: str) -> None:
    import numpy as np
    from PIL import Image
    arr = np.full((512, 512, 3), 70, np.uint8)
    arr[192:320, 192:320] = 255
    Image.fromarray(arr).save(path)

def image_token_problem(with_image: Optional[int], without_image: Optional[int], minimum: int) -> Optional[str]:
    if with_image is None or without_image is None:
        return 'the server reports no prompt tokens, so whether the image reaches the model cannot be checked'
    added = int(with_image) - int(without_image)
    if added < int(minimum):
        return f'the 512 x 512 test image adds {added} prompt tokens, fewer than serving.min_image_tokens = {minimum}, so the server shrinks or drops the image; the server administrator has to check the image settings of this model'
    return None

def make_client(cfg: Dict, spec: Optional[Dict]=None):
    require_packages(['openai', 'httpx'], 'serving client')
    import httpx
    from openai import OpenAI
    spec = spec or {}
    base_url = spec.get('llm_api_base_url') or resolve_secret(cfg, 'llm_api_base_url')
    if not base_url:
        raise RuntimeError('no serving base URL: set llm_api_base_url in config.yaml or the variable named by llm_api_base_url_env')
    serving = cfg['serving']
    conc = max(1, int(serving['concurrency']))
    limits = httpx.Limits(max_connections=conc + 8, max_keepalive_connections=conc + 8)
    http = httpx.Client(verify=bool(serving['verify_ssl']), timeout=float(serving['timeout_s']), limits=limits)
    return (OpenAI(base_url=base_url, api_key=spec.get('llm_api_key') or resolve_secret(cfg, 'llm_api_key') or 'EMPTY', http_client=http, max_retries=0), base_url)

def served_ids(client, base_url: str, serving: Dict, budget_s: float=60.0) -> List[str]:
    short = dict(serving, connect_retry_max_s=min(float(budget_s), float(serving['connect_retry_max_s'])))

    def _list(timeout):
        return client.models.list(timeout=timeout) if timeout else client.models.list()
    try:
        listed = retry_call(_list, short, float(serving['timeout_s']), 'served models')
    except ProviderUnavailable as e:
        raise MissingInput(f'the serving system at {base_url} did not answer from this machine ({e}); run it again once it answers') from e
    return sorted((m.id for m in listed.data))

def _token_rows(resp) -> List[Tuple[str, List[Tuple[str, float]]]]:
    try:
        content = resp.choices[0].logprobs.content
    except AttributeError:
        return []
    return [(str(c.token), [(str(t.token), float(t.logprob)) for t in c.top_logprobs or []]) for c in content or []]

class ServedModel:

    def __init__(self, model_key: str, cfg: Dict):
        self.model_key, self.cfg = (model_key, cfg)
        self.spec = cfg['models'][model_key]
        self.serving, self.gen, self.pcfg = (cfg['serving'], cfg['generation'], cfg['parser'])
        extra = {}
        if 'enable_thinking' in self.spec:
            extra['chat_template_kwargs'] = {'enable_thinking': bool(self.spec['enable_thinking'])}
        if 'reasoning_effort' in self.spec:
            extra['reasoning_effort'] = str(self.spec['reasoning_effort'])
        if 'mm_processor_kwargs' in self.spec:
            extra['mm_processor_kwargs'] = dict(self.spec['mm_processor_kwargs'])
        self.extra_body = extra or None
        self._client, self._base_url = (None, None)
        self.concurrency = max(1, int(self.serving['concurrency']))

    def request_digest(self, prompt: str) -> str:
        blob = json.dumps({'prompt': prompt, 'served_name': self.spec['served_name'], 'extra_body': self.extra_body, 'temperature': float(self.gen['temperature']), 'budgets': [int(self.gen['max_new_tokens']), int(self.gen['regenerate_max_new_tokens'])], 'top_k': int(self.serving['logprobs_top_k'])}, sort_keys=True, ensure_ascii=True)
        return hashlib.blake2b(blob.encode('ascii'), digest_size=8).hexdigest()

    def _ensure_client(self):
        if self._client is None:
            self._client, self._base_url = make_client(self.cfg, self.spec)

    def require_served(self) -> None:
        self._ensure_client()
        ids = served_ids(self._client, self._base_url, self.serving)
        if self.spec['served_name'] not in ids:
            raise MissingInput(f"{self.model_key} ({self.spec['served_name']}) is not served now; load it on the server and run it again (served: {', '.join(ids) or 'none'})")

    def require_image_input(self) -> None:
        prompt = f"{IMAGE_CHECK_QUESTION} {self.cfg['vlm']['instruction']}"
        with tempfile.TemporaryDirectory(prefix='image_check_') as tmp:
            path = os.path.join(tmp, 'test.png')
            write_test_image(path)
            try:
                with_image = self._call(image_data_url(path), prompt, 1)['prompt_tokens']
                without_image = self._call(None, prompt, 1)['prompt_tokens']
            except ProviderUnavailable:
                return
        problem = image_token_problem(with_image, without_image, int(self.serving['min_image_tokens']))
        if problem:
            raise MissingInput(f"{self.model_key} ({self.spec['served_name']}): {problem}. Nothing is written")

    def _call(self, image_url: Optional[str], prompt: str, max_tokens: int) -> Dict:
        self._ensure_client()
        content = prompt if image_url is None else [{'type': 'image_url', 'image_url': {'url': image_url}}, {'type': 'text', 'text': prompt}]
        kwargs = dict(model=self.spec['served_name'], messages=[{'role': 'user', 'content': content}], max_tokens=int(max_tokens), temperature=float(self.gen['temperature']), logprobs=True, top_logprobs=int(self.serving['logprobs_top_k']))
        if self.extra_body:
            kwargs['extra_body'] = self.extra_body

        def _create(timeout):
            if timeout is not None:
                return self._client.chat.completions.create(timeout=timeout, **kwargs)
            return self._client.chat.completions.create(**kwargs)
        t0 = time.time()
        resp = retry_call(_create, self.serving, call_timeout_s(self.serving, max_tokens), self.model_key)
        choice = resp.choices[0]
        raw = choice.message.content or ''
        rows = _token_rows(resp)
        if raw and (not rows):
            raise NoLogprobs(f'[{self.model_key}] the server answered without log-probabilities; check this model with main_check_server')
        usage = getattr(resp, 'usage', None)
        return {'raw': raw, 'rows': rows, 'finish_reason': getattr(choice, 'finish_reason', None), 'prompt_tokens': getattr(usage, 'prompt_tokens', None), 'elapsed_s': round(time.time() - t0, 3), 'response_id': getattr(resp, 'id', None), 'served_model': getattr(resp, 'model', None)}

    def answer(self, image_path: Optional[str], prompt: str) -> Dict:
        url = None if image_path is None else image_data_url(image_path)
        first, second = (int(self.gen['max_new_tokens']), int(self.gen['regenerate_max_new_tokens']))
        out = self._call(url, prompt, first)
        parsed, first_raw = (parse_answer(out['raw'], self.pcfg), None)
        if parsed == -1 and second > first:
            first_raw = out['raw']
            out = self._call(url, prompt, second)
            parsed = parse_answer(out['raw'], self.pcfg)
        candidates = out['rows'][0][1] if out['rows'] else []
        prob, source = p_yes(candidates, self.pcfg)
        return {'raw_answer': out['raw'], 'first_raw_answer': first_raw, 'regenerated': first_raw is not None, 'parsed_answer': parsed, 'answer_class': classify(out['raw'], parsed, out['finish_reason'], self.pcfg), 'p_yes': prob, 'p_yes_source': source, 'answer_token': out['rows'][0][0] if out['rows'] else None, 'candidates': [[t, lp] for t, lp in candidates], 'parser_version': parser_version(self.pcfg), **{k: out[k] for k in ('finish_reason', 'prompt_tokens', 'elapsed_s', 'response_id', 'served_model')}}

    def answer_batch(self, items: List[Dict]) -> List[Optional[Dict]]:
        out: List[Optional[Dict]] = [None] * len(items)
        stop, errors = (threading.Event(), [])

        def _do(i):
            if stop.is_set():
                return (i, None)
            try:
                return (i, self.answer(items[i]['image_path'], items[i]['prompt']))
            except ProviderUnavailable as e:
                stop.set()
                notice(f'abandon:{self.model_key}', f'[ServedModel] {self.model_key}: a call was abandoned ({e}); the calls not yet started stop and the item stays open.')
                return (i, None)
            except Exception as e:
                stop.set()
                errors.append(e)
                return (i, None)
        with ThreadPoolExecutor(max_workers=max(1, int(self.concurrency))) as ex:
            for i, res in ex.map(_do, range(len(items))):
                out[i] = res
        if errors:
            raise errors[0]
        return out
