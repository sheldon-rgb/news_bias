"""Offline smoke tests: run with fallback backends so no model download is needed."""
from nlp.extraction import make_article
from nlp.llm import parse_json, verify_quote
from nlp.pipeline import Config, ModelHub, run_analysis, to_jsonable
from nlp.report import build_markdown
from nlp.samples import SAMPLES
import json


def _articles():
    return [make_article(i + 1, s["source"], s["title"], s["text"]) for i, s in enumerate(SAMPLES)]


def test_full_pipeline_offline():
    cfg = Config(use_transformers=False, lime_samples=100)
    R = run_analysis(_articles(), cfg, ModelHub(False))
    assert len(R["sentiment"]) == 3
    # the Sentinel article is written with far more loaded language than the wire copy
    assert R["loaded_stats"]["A2"]["count"] > R["loaded_stats"]["A3"]["count"]
    # conflicting numbers ($38 vs $52, $42M vs $45M) should surface as discrepancies
    assert R["claim_comparison"]["conflicts"]
    assert any(it.get("lime", {}).get("weights") for a in R["xai"].values() for it in a["items"])
    pa = R["targets"]["per_article"]
    hale = {aid: next(x["polarity"] for x in lst if x["target"] == "Dana Hale") for aid, lst in pa.items()}
    assert hale["A1"] > 0 > hale["A2"]  # same person, opposite tone across outlets
    md = build_markdown(R)
    assert "Comparative News Narrative Report" in md
    json.dumps(to_jsonable(R))


def test_quote_verification_and_json_parsing():
    a = _articles()[0]
    assert verify_quote(a.sentences[1], a)["status"] == "verified"
    assert verify_quote("The mayor resigned in disgrace.", a)["status"] == "not found"
    assert parse_json('```json\n{"x": 1}\n```') == {"x": 1}


def test_ld_json_extraction_and_fetch_errors(monkeypatch):
    import json as _json
    import pytest
    from nlp import extraction
    body = " ".join(["The council voted on the new levy after a long public debate."] * 12)
    html = ('<html><head><script type="application/ld+json">' +
            _json.dumps({"@type": "NewsArticle", "headline": "Test headline", "articleBody": body}) +
            "</script></head><body><p>menu</p></body></html>")
    title, text = extraction.parse_html(html)
    assert title == "Test headline" and len(text.split()) > 60

    class R:
        status_code = 403
        text = ""
    monkeypatch.setattr(extraction.requests, "get", lambda *a, **k: R())
    with pytest.raises(extraction.FetchError) as e:
        extraction.fetch_article(1, "https://www.example.com/story")
    assert "blocks automatic reading" in str(e.value)
