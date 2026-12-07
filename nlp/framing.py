"""Transparent frame detection: which generic news frames does the vocabulary point to?"""
from __future__ import annotations

import re

from .lexicons import FRAME_LEXICON

_WORD = re.compile(r"[a-z][a-z'\-]*")


def _hits(sentence: str) -> dict[str, list[str]]:
    toks = _WORD.findall(sentence.lower())
    return {f: [t for t in toks if t in set(words)] for f, words in FRAME_LEXICON.items()}


def frame_profile(sentences: list[str], lead_n: int = 3) -> dict:
    totals = {f: 0 for f in FRAME_LEXICON}
    lead = {f: 0 for f in FRAME_LEXICON}
    per_sentence = []
    for i, s in enumerate(sentences):
        h = _hits(s)
        for f, ws in h.items():
            totals[f] += len(ws)
            if i < lead_n:
                lead[f] += len(ws)
        per_sentence.append(h)

    def share(d):
        t = sum(d.values())
        return {f: (v / t if t else 0.0) for f, v in d.items()}

    shares = share(totals)
    top = sorted(shares, key=shares.get, reverse=True)
    evidence = {}
    for f in top[:3]:
        if totals[f] == 0:
            continue
        ranked = sorted(range(len(sentences)), key=lambda i: len(per_sentence[i][f]), reverse=True)
        evidence[f] = [{"sentence_idx": i, "sentence": sentences[i], "keywords": sorted(set(per_sentence[i][f]))}
                       for i in ranked[:2] if per_sentence[i][f]]
    return {"counts": totals, "share": shares, "lead_share": share(lead),
            "top_frame": top[0] if totals[top[0]] else "none detected", "evidence": evidence}
