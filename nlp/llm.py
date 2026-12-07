"""LLM layer (Gemini or OpenAI over plain REST). Output is always labelled 'LLM interpretation' and every
quoted evidence sentence is checked against the original article text."""
from __future__ import annotations

import difflib
import json
import re
import time

import requests

DEFAULT_MODELS = {"groq": "openai/gpt-oss-20b", "gemini": "gemini-2.5-flash", "openai": "gpt-4o-mini"}
ENV_KEYS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
# Groq and OpenAI share the same chat-completions format, so one code path serves both.
CHAT_URLS = {"groq": "https://api.groq.com/openai/v1/chat/completions",
             "openai": "https://api.openai.com/v1/chat/completions"}
# Groq's free tier has a small tokens-per-minute budget, so it gets a smaller slice of each article.
ARTICLE_CHARS = {"groq": 6000, "gemini": 12000, "openai": 12000}
COMPARE_CHARS = {"groq": 9000, "gemini": 20000, "openai": 20000}
RETRYABLE = (429, 500, 502, 503, 504)
# Groq renames / retires models often. If the chosen one is missing we ask the API which ones this key can use
# and take the first of these that exists (the fast default comes first).
GROQ_PREFERRED = ["openai/gpt-oss-20b", "llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant"]
_NOT_CHAT = ("whisper", "guard", "safeguard", "tts", "orpheus", "embed", "playai", "distil")

SYSTEM = (
    "You are a careful media-analysis assistant. Analyze ONLY the text provided. Never claim that an outlet is "
    "truthful, false or biased as a whole; describe observable language patterns and framing choices instead. "
    "Every 'evidence_quote' must be copied EXACTLY (verbatim) from the article. State uncertainty where relevant. "
    "Return valid JSON only, no markdown."
)

ARTICLE_PROMPT = """Article id: {id}
Source: {source}
Headline: {title}
Text:
{text}

Return JSON with this schema:
{{
 "summary": "2-3 neutral sentences",
 "frames": [{{"frame": "short label", "explanation": "why this is a frame in this article", "evidence_quote": "verbatim sentence"}}],
 "claims": [{{"claim": "one checkable statement", "attributed_to": "speaker or null", "evidence_quote": "verbatim sentence"}}],
 "portrayal": [{{"entity": "name", "portrayal": "how the article presents them", "evidence_quote": "verbatim sentence"}}],
 "emphasis_and_omissions": "what this article emphasises or leaves out (hedge if unsure)",
 "uncertainty": "limits of this analysis"
}}
Give 2-4 frames, 3-6 claims, and portrayal for the 2-4 most important entities."""

COMPARE_PROMPT = """You are comparing {n} articles about the same event. Per-article analyses (JSON) follow.
Headlines: {headlines}

{analyses}

Return JSON with this schema:
{{
 "common_claims": [{{"claim": "...", "articles": ["A1","A2"]}}],
 "conflicting_claims": [{{"topic": "...", "positions": [{{"article": "A1", "position": "...", "evidence_quote": "verbatim sentence from that article"}}]}}],
 "framing_differences": ["..."],
 "emphasis_differences": ["..."],
 "overall_comparison": "4-6 sentences, neutral tone, no verdict on truthfulness or bias of any outlet",
 "caveats": "limits and uncertainty"
}}"""


class LLMError(RuntimeError):
    pass


def _wait_seconds(resp, attempt: int) -> float:
    """How long to wait after a 429/5xx: Retry-After header, Groq's 'try again in 6.5s' text, else backoff."""
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return min(float(ra), 60.0)
        except ValueError:
            pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", resp.text or "")
    if m:
        secs = int(m.group(1) or 0) * 60 + float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
        return min(secs + 0.5, 60.0)
    return min(2.0 ** attempt, 30.0)


class LLMClient:
    def __init__(self, provider: str = "none", api_key: str = "", model: str = ""):
        self.provider = provider
        self.api_key = api_key.strip()
        self.model = model.strip() or DEFAULT_MODELS.get(provider, "")
        self.requested_model = self.model
        self._resolved = False

    @property
    def enabled(self) -> bool:
        return self.provider in DEFAULT_MODELS and bool(self.api_key)

    @property
    def article_chars(self) -> int:
        return ARTICLE_CHARS.get(self.provider, 12000)

    @property
    def compare_chars(self) -> int:
        return COMPARE_CHARS.get(self.provider, 20000)

    def _resolve_model(self) -> bool:
        """Groq said the model does not exist for this key: list what the key can use and switch to a good one."""
        self._resolved = True
        try:
            r = requests.get(CHAT_URLS[self.provider].replace("/chat/completions", "/models"),
                             headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
            ids = [m["id"] for m in r.json().get("data", []) if not any(t in m["id"].lower() for t in _NOT_CHAT)]
        except Exception:
            return False
        if not ids:
            return False
        pick = next((m for m in GROQ_PREFERRED if m in ids), None)
        if pick is None:
            raise LLMError(f"Model '{self.model}' is not available for this key. Models your key can use: "
                           f"{', '.join(sorted(ids))}. Type one of them in the Model box.")
        self.model = pick
        return True

    def _request(self, system: str, user: str, timeout: int, max_tokens: int):
        if self.provider == "gemini":
            return requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json={"systemInstruction": {"parts": [{"text": system}]},
                      "contents": [{"role": "user", "parts": [{"text": user}]}],
                      "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json",
                                           "maxOutputTokens": max_tokens}},
                timeout=timeout)
        body = {"model": self.model, "temperature": 0.2, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.provider == "groq" and "gpt-oss" in self.model:  # reasoning models: keep thinking short so JSON fits
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max_tokens + 1000
        return requests.post(CHAT_URLS[self.provider],
                             headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                             json=body, timeout=timeout)

    def generate_json(self, system: str, user: str, timeout: int = 120, max_tokens: int = 2000,
                      attempts: int = 4) -> dict:
        last = None
        for attempt in range(attempts):
            try:
                r = self._request(system, user, timeout, max_tokens)
            except (requests.Timeout, requests.ConnectionError) as e:
                last = e
                time.sleep(min(2.0 ** attempt, 15.0))
                continue
            if r.status_code in (401, 403):  # wrong / unauthorised key: retrying cannot help
                raise LLMError(f"{self.provider} rejected the API key (HTTP {r.status_code}). Check the key.")
            if r.status_code in RETRYABLE or (r.status_code == 400 and "json_validate_failed" in r.text):
                last = LLMError(f"HTTP {r.status_code}: {r.text[:160]}")
                time.sleep(_wait_seconds(r, attempt))
                continue
            if r.status_code == 404 and self.provider == "groq" and not self._resolved and self._resolve_model():
                continue  # switched to a model this key can use: try again
            if r.status_code >= 400:  # e.g. unknown model name: show the provider's message
                raise LLMError(f"{self.provider} error HTTP {r.status_code}: {r.text[:300]}")
            try:
                data = r.json()
                text = (data["candidates"][0]["content"]["parts"][0]["text"] if self.provider == "gemini"
                        else data["choices"][0]["message"]["content"])
                return parse_json(text)
            except (KeyError, IndexError, ValueError) as e:  # bad / empty / cut-off JSON: ask again
                last = e
                time.sleep(1.0)
        raise LLMError(f"LLM request failed after {attempts} attempts: {last}")


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        return json.loads(text[s:e + 1])


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'\u201c\u201d\u2018\u2019]", "", s.lower())).strip()


def verify_quote(quote: str, article) -> dict:
    """Is the LLM's 'evidence' really in the article? verified = exact substring, approximate = >=0.85 fuzzy match."""
    q = _norm(quote or "")
    if not q:
        return {"status": "missing", "ratio": 0.0}
    if q in _norm(article.text):
        return {"status": "verified", "ratio": 1.0}
    best = max((difflib.SequenceMatcher(None, q, _norm(s)).ratio() for s in article.sentences), default=0.0)
    return {"status": "approximate" if best >= 0.85 else "not found", "ratio": round(best, 2)}


def attach_verification(obj, articles_by_id: dict, article_id: str | None = None):
    """Walk the LLM JSON and add quote_check to every dict that has an evidence_quote."""
    if isinstance(obj, dict):
        aid = obj.get("article", article_id)
        if "evidence_quote" in obj:
            arts = [articles_by_id[aid]] if aid in articles_by_id else list(articles_by_id.values())
            checks = [verify_quote(obj["evidence_quote"], a) for a in arts]
            obj["quote_check"] = max(checks, key=lambda c: c["ratio"])
        for v in obj.values():
            attach_verification(v, articles_by_id, aid)
    elif isinstance(obj, list):
        for v in obj:
            attach_verification(v, articles_by_id, article_id)
    return obj


def analyze_article(client: LLMClient, article, max_chars: int | None = None) -> dict:
    limit = max_chars or client.article_chars
    out = client.generate_json(SYSTEM, ARTICLE_PROMPT.format(id=article.id, source=article.source,
                                                              title=article.title, text=article.text[:limit]))
    out = attach_verification(out, {article.id: article}, article.id)
    out["truncated"] = len(article.text) > limit  # the UI / pipeline can tell the user part of the text was not sent
    return out


def _strip_checks(o):
    """Remove our own quote_check / truncated fields so they do not waste prompt tokens."""
    if isinstance(o, dict):
        return {k: _strip_checks(v) for k, v in o.items() if k not in ("quote_check", "truncated")}
    if isinstance(o, list):
        return [_strip_checks(v) for v in o]
    return o


def compare(client: LLMClient, articles, per_article: dict) -> dict:
    slim = {aid: _strip_checks({k: v[k] for k in ("summary", "frames", "claims") if k in v})
            for aid, v in per_article.items()}
    budget = client.compare_chars // max(len(slim), 1)  # equal share per article, so none is silently dropped
    parts = [f'"{aid}": {json.dumps(v, ensure_ascii=False)[:budget]}' for aid, v in slim.items()]
    out = client.generate_json(SYSTEM, COMPARE_PROMPT.format(
        n=len(articles), headlines="; ".join(f"{a.id}={a.title}" for a in articles),
        analyses="{" + ", ".join(parts) + "}"))
    return attach_verification(out, {a.id: a for a in articles})
