"""LLM client tests with a fake Groq server (no network, no API key needed)."""
import json

import pytest

from nlp import llm


class FakeResp:
    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = text or json.dumps(body or {})

    def json(self):
        return self._body


def _ok(payload: dict):
    return FakeResp(200, {"choices": [{"message": {"content": json.dumps(payload)}}]})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_groq_defaults_and_request_shape(monkeypatch):
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, body=json)
        return _ok({"summary": "ok"})

    monkeypatch.setattr(llm.requests, "post", fake_post)
    c = llm.LLMClient("groq", "gsk_test")
    assert c.enabled and c.model == "openai/gpt-oss-20b"
    assert c.generate_json("sys", "user") == {"summary": "ok"}
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer gsk_test"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["reasoning_effort"] == "low"  # gpt-oss is a reasoning model: keep its thinking short


def test_rate_limit_is_retried_using_groq_wait_hint(monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    replies = [FakeResp(429, text="Rate limit reached. Please try again in 2.5s."), _ok({"x": 1})]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: calls.append(1) or replies.pop(0))
    assert llm.LLMClient("groq", "k").generate_json("s", "u") == {"x": 1}
    assert len(calls) == 2 and waits[0] == pytest.approx(3.0)


def test_bad_key_fails_fast_without_retrying(monkeypatch):
    calls = []
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: calls.append(1) or FakeResp(401, text="bad key"))
    with pytest.raises(llm.LLMError, match="rejected the API key"):
        llm.LLMClient("groq", "k").generate_json("s", "u")
    assert len(calls) == 1


def test_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(503, text="down"))
    with pytest.raises(llm.LLMError, match="after 4 attempts"):
        llm.LLMClient("groq", "k").generate_json("s", "u")


def test_disabled_without_key_and_for_none():
    assert not llm.LLMClient("groq", "").enabled
    assert not llm.LLMClient("none", "abc").enabled


def test_compare_gives_every_article_a_share_and_hides_quote_checks(monkeypatch):
    from types import SimpleNamespace as NS
    text = "The council voted on the new levy after a long debate. " * 8
    arts = [NS(id=f"A{i}", source=f"S{i}", title=f"T{i}", text=text, sentences=[text]) for i in (1, 2)]
    per = {a.id: {"summary": "s" * 50, "frames": [], "claims": [{"claim": "c", "evidence_quote": "q",
                                                                   "quote_check": {"status": "verified"}}]}
           for a in arts}
    prompts = []
    monkeypatch.setattr(llm.LLMClient, "generate_json",
                        lambda self, system, user, **k: prompts.append(user) or {"overall_comparison": "ok"})
    llm.compare(llm.LLMClient("groq", "k"), arts, per)
    assert '"A1"' in prompts[0] and '"A2"' in prompts[0] and "quote_check" not in prompts[0]


def test_missing_model_falls_back_to_one_the_key_can_use(monkeypatch):
    bodies = []
    replies = [FakeResp(404, text='{"error":{"code":"model_not_found"}}'), _ok({"x": 1})]
    monkeypatch.setattr(llm.requests, "post", lambda url, headers=None, json=None, timeout=None:
                        bodies.append(json["model"]) or replies.pop(0))
    monkeypatch.setattr(llm.requests, "get", lambda *a, **k: FakeResp(
        200, {"data": [{"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-20b"}, {"id": "some-new-model"}]}))
    c = llm.LLMClient("groq", "k", "llama-3.1-8b-instant")
    assert c.generate_json("s", "u") == {"x": 1}
    assert bodies == ["llama-3.1-8b-instant", "openai/gpt-oss-20b"] and c.model == "openai/gpt-oss-20b"


def test_missing_model_with_no_known_choice_lists_what_is_available(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(404, text="model_not_found"))
    monkeypatch.setattr(llm.requests, "get", lambda *a, **k: FakeResp(200, {"data": [{"id": "brand-new-model"}]}))
    with pytest.raises(llm.LLMError, match="brand-new-model"):
        llm.LLMClient("groq", "k", "old-model").generate_json("s", "u")
