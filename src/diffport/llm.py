"""A chat client for OpenAI-compatible endpoints with an on-disk response cache.

Every response is stored under `cache/llm/` keyed by a hash of the model and the exact request, so
a study re-runs without network and CI replays it keylessly. API keys are read from environment
variables at call time and never written anywhere.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .toolchain import sha

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


class CacheMiss(RuntimeError):
    """Offline mode and the response is not cached."""


class QuotaExhausted(RuntimeError):
    """The provider refuses further requests for the day."""


@dataclass
class LLM:
    provider: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 2048
    cache_dir: Path = Path("cache/llm")
    offline: bool = False
    min_interval: float = 0.0  # seconds between requests, for per-minute limits
    extra: dict | None = None  # provider-specific request fields, part of the cache key

    def __post_init__(self):
        self._lock = threading.Lock()
        self._last = 0.0
        self.calls = 0  # requests actually sent
        self.used: set[Path] = set()  # cache files read or written

    @property
    def slug(self) -> str:
        return f"{self.provider}--{self.model.replace('/', '_').replace(':', '_')}"

    def key(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "extra": self.extra or {}}
        return sha(json.dumps(body, sort_keys=True))[:32]

    def chat(self, messages: list[dict]) -> str:
        path = self.cache_dir / self.slug / f"{self.key(messages)}.json"
        self.used.add(path)
        if path.exists():
            return json.loads(path.read_text())["response"]
        if self.offline:
            raise CacheMiss(f"no cached response {path.name}")
        text, usage, latency = self._send(messages)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"provider": self.provider, "model": self.model, "temperature": self.temperature,
                                   "max_tokens": self.max_tokens, "extra": self.extra or {}, "messages": messages,
                                   "response": text, "usage": usage, "latency_s": round(latency, 2),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
        tmp.replace(path)
        return text

    def server_info(self) -> dict | None:
        """For a local Ollama model: server version, model digest, weights blob and run parameters.

        Recorded with the results so the exact model can be named. Paths on this machine are left out.
        """
        if self.provider != "ollama" or self.offline:
            return None
        base = (os.environ.get("OLLAMA_BASE_URL") or PROVIDERS["ollama"][0]).rstrip("/").removesuffix("/v1")
        try:
            version = httpx.get(f"{base}/api/version", timeout=10).json().get("version")
            show = httpx.post(f"{base}/api/show", json={"name": self.model}, timeout=10).json()
            tags = httpx.get(f"{base}/api/tags", timeout=10).json().get("models", [])
        except (httpx.HTTPError, ValueError):
            return None
        name = self.model if ":" in self.model else f"{self.model}:latest"
        digest = next((m.get("digest") for m in tags if m.get("name") == name), None)
        weights = next((ln.split()[-1].rsplit("/", 1)[-1] for ln in show.get("modelfile", "").splitlines()
                        if ln.startswith("FROM ")), None)
        params = {}
        for ln in (show.get("parameters") or "").splitlines():
            k, _, v = ln.strip().partition(" ")
            params[k] = v.strip().strip('"')
        details = show.get("details") or {}
        return {"server": f"ollama {version}", "model": name, "model_digest": digest, "weights_blob": weights,
                "parameters": params, "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"), "family": details.get("family")}

    def _send(self, messages: list[dict]) -> tuple[str, dict, float]:
        base, key_env = PROVIDERS[self.provider]
        base = os.environ.get("OLLAMA_BASE_URL") or base if self.provider == "ollama" else base
        headers = {"Content-Type": "application/json"}
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise RuntimeError(f"{key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **(self.extra or {})}
        delay = 5.0
        for _attempt in range(8):
            with self._lock:
                wait = self._last + self.min_interval - time.time()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            t0 = time.time()
            try:
                r = httpx.post(f"{base.rstrip('/')}/chat/completions", json=body, headers=headers, timeout=600)
            except httpx.HTTPError:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code == 200:
                data = r.json()
                choice = (data.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content") or ""
                self.calls += 1
                return text, data.get("usage") or {}, time.time() - t0
            msg = r.text[:500]
            if r.status_code == 429 and any(s in msg for s in ("PerDay", "per day", "daily", "RPD", "TPD")):
                raise QuotaExhausted(f"{self.provider}/{self.model}: {msg}")
            if r.status_code in (429, 500, 502, 503, 504):
                ra = r.headers.get("retry-after")
                time.sleep(min(float(ra), 120) if ra and ra.replace(".", "").isdigit() else delay + random.random())
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(f"{self.provider} HTTP {r.status_code}: {msg}")
        raise RuntimeError(f"{self.provider}/{self.model}: gave up after repeated errors")
