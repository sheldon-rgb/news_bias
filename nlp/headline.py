"""Headline vs body analysis."""
from __future__ import annotations

import re

import numpy as np

from . import loaded_language
from .claims import numbers

CLICKBAIT = re.compile(r"(you won'?t believe|what happens next|this is why|here'?s why|shocking|\bwow\b)", re.I)


def analyze_headline(article, embedder, sentiment, body_summary: dict) -> dict:
    h = article.title
    sims = embedder.sim([h], article.sentences)[0] if article.sentences else np.zeros(1)
    best = int(np.argmax(sims))
    lead = " ".join(article.sentences[:3])
    lead_sim = float(embedder.sim([h], [lead])[0, 0])
    p = sentiment.predict_proba([h])[0]
    h_pol = float(p[2] - p[0])
    body_pol = body_summary["polarity"]
    hits = loaded_language.detect([h])

    body_low = article.text.lower()
    missing_nums = sorted(n for n in numbers(h) if n not in numbers(article.text))
    words = re.findall(r"[A-Za-z]+", h)
    title_case = sum(w[0].isupper() for w in words) > 0.6 * max(len(words), 1)  # Title Case makes every word look like a name
    caps = [] if title_case else re.findall(r"\b[A-Z][a-z]{2,}\b", h)
    missing_caps = sorted({c for c in caps[1:] if c.lower() not in body_low})
    flags = []
    if abs(h_pol - body_pol) >= 0.35:
        flags.append(f"Headline tone differs from body tone (headline {h_pol:+.2f} vs body {body_pol:+.2f}) [model]")
    if hits:
        flags.append("Headline contains loaded language: " + ", ".join(sorted({x['matched'] for x in hits})) + " [observed]")
    if missing_nums:
        flags.append(f"Number(s) in headline not found in body: {missing_nums} [observed]")
    if missing_caps:
        flags.append(f"Name(s) in headline not found in body: {missing_caps} [observed]")
    if h.strip().endswith("?") or "!" in h or CLICKBAIT.search(h):
        flags.append("Headline uses question / exclamation / clickbait cue [observed]")
    if lead_sim < embedder.sent_thr:
        flags.append(f"Headline is only weakly similar to the lead (cos={lead_sim:.2f}) [model]")
    return {"headline": h, "headline_polarity": h_pol, "body_polarity": body_pol,
            "tone_gap": h_pol - body_pol, "similarity_to_lead": lead_sim,
            "best_support_sentence": article.sentences[best] if article.sentences else "",
            "best_support_score": float(sims[best]), "loaded_terms": [x["matched"] for x in hits],
            "flags": flags}


def headline_similarity(embedder, articles) -> np.ndarray:
    E = embedder.encode([a.title for a in articles])
    return np.clip(E @ E.T, 0, 1)
