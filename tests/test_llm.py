"""The response cache: replay without network, offline misses, quota detection, no key on disk."""

import json

import httpx
import pytest

from diffport.llm import LLM, CacheMiss, QuotaExhausted

MSGS = [{"role": "user", "content": "translate"}]


class FakeResponse:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


def _ok(text):
    return FakeResponse(200, {"choices": [{"message": {"content": text}}], "usage": {"total_tokens": 5}})


def test_cache_hit_skips_the_network(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    sent = []
    monkeypatch.setattr(httpx, "post", lambda *a, **k: sent.append(k) or _ok("```rust\nfn f_gold() {}\n```"))
    llm = LLM("groq", "m", cache_dir=tmp_path)
    first = llm.chat(MSGS)
    again = LLM("groq", "m", cache_dir=tmp_path, offline=True).chat(MSGS)
    assert first == again and len(sent) == 1 and llm.calls == 1
    stored = next(tmp_path.rglob("*.json")).read_text()
    assert "secret-value" not in stored and '"messages"' in stored


def test_offline_miss_raises(tmp_path):
    with pytest.raises(CacheMiss):
        LLM("groq", "m", cache_dir=tmp_path, offline=True).chat(MSGS)


def test_key_depends_on_request_and_model(tmp_path):
    a = LLM("groq", "m", cache_dir=tmp_path)
    assert a.key(MSGS) != LLM("groq", "other", cache_dir=tmp_path).key(MSGS)
    assert a.key(MSGS) != a.key(MSGS + [{"role": "user", "content": "more"}])
    assert a.key(MSGS) != LLM("groq", "m", cache_dir=tmp_path, extra={"seed": 1}).key(MSGS)


def test_daily_quota_stops_and_rate_limit_retries(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResponse(429, {"error": "Limit RPD reached"}))
    with pytest.raises(QuotaExhausted):
        LLM("groq", "m", cache_dir=tmp_path).chat(MSGS)
    replies = iter([FakeResponse(429, {"error": "slow down"}, {"retry-after": "1"}), _ok("done")])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: next(replies))
    assert LLM("groq", "m", cache_dir=tmp_path).chat(MSGS) == "done"


def test_missing_key_is_an_error_not_a_silent_skip(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        LLM("gemini", "m", cache_dir=tmp_path).chat(MSGS)
