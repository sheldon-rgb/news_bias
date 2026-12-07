"""Lexicon-based loaded-language detector. Every hit is directly observable text, not a model guess."""
from __future__ import annotations

from collections import Counter

from .lexicons import LOADED_PATTERNS


def detect(sentences: list[str]) -> list[dict]:
    hits = []
    for idx, sent in enumerate(sentences):
        found = []
        for cat, term, pat in LOADED_PATTERNS:
            for m in pat.finditer(sent):
                found.append((m.start(), m.end(), cat, term, m.group(0)))
        found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        last_end = -1
        for start, end, cat, term, surface in found:  # drop overlaps, keep the longest match first
            if start >= last_end:
                hits.append({"sentence_idx": idx, "sentence": sent, "term": term, "matched": surface,
                             "category": cat, "start": start, "end": end})
                last_end = end
    return hits


def stats(hits: list[dict], word_count: int) -> dict:
    by_cat = Counter(h["category"] for h in hits)
    terms = Counter(h["matched"].lower() for h in hits)
    return {"count": len(hits), "density_per_1000_words": round(1000 * len(hits) / max(word_count, 1), 2),
            "by_category": dict(by_cat), "top_terms": terms.most_common(8),
            "sentences_with_hits": len({h["sentence_idx"] for h in hits})}
