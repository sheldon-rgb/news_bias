"""Rule-based claim extraction + cross-article comparison (heuristic discrepancy flags, human-checkable)."""
from __future__ import annotations

import re

ATTRIB = re.compile(r"\b(said|says|according to|told|announced|claimed|claims|alleged|stated|argued|argues|confirmed|"
                    r"denied|warned|reported|estimated|projected|voted|approved|rejected|added|noted|accused)\b", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)*")
NEG = re.compile(r"\b(not|no|never|denied|denies|rejected|refused|without|won't|didn't|doesn't|isn't|wasn't|"
                 r"fail(?:ed|s)?\s+to)\b", re.I)
SPEAKER = re.compile(r"([A-Z][\w.'\-]*(?:\s+[A-Z][\w.'\-]*){0,3})\s+(?:said|says|told|announced|claimed|stated|argued|"
                     r"warned|confirmed|denied|added|noted|accused)|according to\s+([A-Z][\w.'\- ]{2,40})")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUM.findall(text)}


def extract_claims(sentences: list[str], top_n: int = 5) -> list[dict]:
    scored = []
    for i, s in enumerate(sentences):
        n_words = len(s.split())
        if n_words < 8 or n_words > 60 or s.rstrip().endswith("?"):
            continue
        att, num = bool(ATTRIB.search(s)), bool(NUM.search(s))
        named = bool(re.search(r"\b[A-Z][a-z]{2,}\b", s[1:]))
        quote = '"' in s or "\u201c" in s
        score = 1.0 * att + 1.0 * num + 0.5 * named + 0.5 * quote + (0.3 if i < 5 else 0.0)
        if score >= 1.0:
            m = SPEAKER.search(s)
            who = (m.group(1) or m.group(2)).strip() if m else None
            kind = "attributed statement" if att else "numeric / factual" if num else "assertion"
            scored.append((score, i, {"sentence_idx": i, "claim": s, "type": kind, "attributed_to": who,
                                      "numbers": sorted(numbers(s)), "has_negation": bool(NEG.search(s)),
                                      "score": round(score, 2)}))
    top = sorted(scored, key=lambda x: -x[0])[:top_n]
    return [c for _, _, c in sorted(top, key=lambda x: x[1])]


def compare_claims(claims_by_article: dict[str, list[dict]], embedder) -> dict:
    ids = list(claims_by_article)
    matched, shared, conflicts = set(), [], []
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            a, b = ids[x], ids[y]
            ca, cb = claims_by_article[a], claims_by_article[b]
            if not ca or not cb:
                continue
            M = embedder.sim([c["claim"] for c in ca], [c["claim"] for c in cb])
            for i, row in enumerate(M):
                j = int(row.argmax())
                score = float(row[j])
                if score < embedder.claim_thr:
                    continue
                matched.update({(a, i), (b, j)})
                na, nb = set(ca[i]["numbers"]), set(cb[j]["numbers"])
                reasons = []
                if na and nb and not na <= nb and not nb <= na:
                    reasons.append(f"numbers differ: {sorted(na - nb)} vs {sorted(nb - na)}")
                if ca[i]["has_negation"] != cb[j]["has_negation"]:
                    reasons.append("one claim contains negation, the other does not")
                rec = {"a": a, "b": b, "claim_a": ca[i]["claim"], "claim_b": cb[j]["claim"],
                       "similarity": round(score, 3)}
                if reasons:
                    conflicts.append({**rec, "reason": "; ".join(reasons)})
                else:
                    shared.append(rec)
    unique = {aid: [c["claim"] for i, c in enumerate(cl) if (aid, i) not in matched]
              for aid, cl in claims_by_article.items()}
    return {"shared": shared, "conflicts": conflicts, "unique": unique}
