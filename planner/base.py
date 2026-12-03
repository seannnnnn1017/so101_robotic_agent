"""Planner plumbing shared by every harness version (stdlib only, so it runs inside RoboLab's venv).

PlannerBase holds the model endpoint and the request/retry logic; a concrete planner (goal_planner.GoalPlanner,
or the legacy v1-v3 planners under legacy/planners) adds the prompting strategy on top.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root (agent/planner/base.py -> ../../)
SECRETS = ROOT / '.secrets'


def _effective_url(url):
    """.secrets/.planner_url_override maps the local Qwen endpoint to the remote copy (same GGUF,
    same llama.cpp build); used to move a running batch to the faster remote GPU between episodes."""
    f = SECRETS / '.planner_url_override'
    if url.startswith('http://127.0.0.1:5591') and f.is_file():
        return f.read_text().strip()
    return url


def _api_key():
    """Planner API key: $PLANNER_API_KEY, else .secrets/.planner_api_key (never logged)."""
    k = os.environ.get('PLANNER_API_KEY')
    if k:
        return k.strip()
    f = SECRETS / '.planner_api_key'
    return f.read_text().strip() if f.is_file() else None


def encode_image(rgb, size=(448, 252), quality=90) -> str:
    """rgb: HxWx3 uint8 numpy array -> base64 JPEG."""
    from PIL import Image
    im = Image.fromarray(rgb[..., :3]).resize(size)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


@dataclass
class PlannerStep:
    policy_step: int
    sim_time: float
    observation: str
    progress: str
    reasoning: str
    action: str
    latency_s: float
    raw: str
    parse_ok: bool


@dataclass
class PlannerBase:
    task: str
    url: str = 'http://127.0.0.1:5591/v1'
    max_new_tokens: int = 400
    temperature: float = 0.0
    thinking: bool = False
    model: str = 'planner'                # model name sent to the endpoint (Ollama needs the real one, e.g. qwen3.8:27b)
    backend: str = 'openai'               # 'openai': /v1/chat/completions (llama.cpp); 'ollama': Ollama's own /api/chat
    steps: list[PlannerStep] = field(default_factory=list)
    keyframes: list[tuple[int, str]] = field(default_factory=list)  # (policy_step, b64) - used by legacy v1

    def _post(self, payload: dict, timeout=900) -> dict:
        """Two backends: llama.cpp / OpenAI-compatible (url ending in /v1) or the legacy gemma_server.py."""
        self.url = _effective_url(self.url)
        if self.backend == 'ollama':          # native API: thinking can be switched off, the model stays loaded
            body = dict(model=self.model, stream=False, think=bool(payload.get('thinking')), keep_alive='60m',
                        options=dict(temperature=payload['temperature'], num_predict=payload['max_new_tokens'], num_ctx=8192),   # the default context (262144) costs ~8 GB more
                       
                        messages=[{'role': 'user', 'content': payload['text'], 'images': list(payload['images'])}])
            req = urllib.request.Request(self.url.rstrip('/') + '/api/chat', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            last = None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=min(timeout, 300)) as r:
                        out = json.loads(r.read())
                    return dict(text=(out.get('message') or {}).get('content') or '', usage=None, timings=None)
                except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
                    last = exc
                    print(f'[planner] request failed (attempt {attempt + 1}/3): {exc!r}', flush=True)
                    time.sleep(2)
            raise RuntimeError(f'planner unreachable after 3 attempts: {last!r}')
        if self.url.rstrip('/').endswith('/v1'):
            content = [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b}}
                       for b in payload['images']]
            content.append({'type': 'text', 'text': payload['text']})
            body = dict(model=self.model, max_tokens=payload['max_new_tokens'],
                        temperature=payload['temperature'],
                        messages=[{'role': 'system', 'content': payload['system']},
                                  {'role': 'user', 'content': content}])
            if payload.get('thinking'):
                body['chat_template_kwargs'] = {'enable_thinking': True}
            url = self.url.rstrip('/') + '/chat/completions'
        else:
            body, url = payload, self.url + '/generate'
        headers = {'Content-Type': 'application/json'}
        key = _api_key()
        if key:
            headers['Authorization'] = f'Bearer {key}'
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        # Remote planner: a network blip must not kill a 3-minute episode. 120 s per attempt
        # (the model itself answers in ~2-20 s), 3 attempts; sim is paused meanwhile.
        last = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=min(timeout, 120)) as r:
                    out = json.loads(r.read())
                break
            except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
                last = exc
                print(f'[planner] request failed (attempt {attempt + 1}/3): {exc!r}', flush=True)
                time.sleep(2)
        else:
            raise RuntimeError(f'planner unreachable after 3 attempts: {last!r}')
        if 'choices' in out:
            msg = out['choices'][0]['message']
            return dict(text=msg.get('content') or '', usage=out.get('usage'), timings=out.get('timings'))
        return out

    @staticmethod
    def is_done(action: str) -> bool:
        return action.strip().strip('."').upper() == 'DONE'
