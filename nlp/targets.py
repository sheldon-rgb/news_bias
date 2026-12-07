"""Targeted tone: what is each article positive / negative TOWARD?

For each target (a shared person/organisation or a shared topic word) we find the sentences that mention it,
cut out the clause around the mention, and score the tone of just that clause. Evidence is the original sentence.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .lexicons import FRAME_LEXICON, LOADED_LEXICON, NEGATIVE, POSITIVE
from .preprocess import STOPWORDS, tokens

SPLIT = re.compile(r",|;|:|—|–|\s-\s|\bbut\b|\bwhile\b|\bdespite\b|\bwho\b|\bwhich\b|\bthough\b|\balthough\b", re.I)
GENERIC = set("""monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december people year years week month months time first last next also more most some many
several according told says say made make takes take like just over under than into onto still even much very
three four five six seven eight nine ten about each average""".split())
_FRAME_WORDS = {w for ws in FRAME_LEXICON.values() for w in ws if w not in {"levy", "tax", "taxes", "council", "vote"}}
_LOADED_WORDS = {w.lower() for ts in LOADED_LEXICON.values() for t in ts for w in t.split()}
SENTIMENT_WORDS = POSITIVE | NEGATIVE | _LOADED_WORDS


def _pattern(term: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z])" + re.escape(term) + r"(?:s|es)?(?![A-Za-z])", re.I)


def _segments(sentence: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    for m in SPLIT.finditer(sentence):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(sentence)))
    return [(a, b) for a, b in out if sentence[a:b].strip()]


def _topic_terms(articles, entity_tokens: set[str], max_terms: int = 4) -> list[str]:
    """Words that most articles use: the shared subject matter of the event."""
    docs = [Counter(t.lower() for t in tokens(a.text) if len(t) >= 4) for a in articles]
    need = max(2, math.ceil(0.6 * len(articles)))
    total = Counter()
    for d in docs:
        total.update(d)
    cand = [w for w in total
            if sum(w in d for d in docs) >= need and total[w] >= 3
            and w not in STOPWORDS and w not in GENERIC and w not in entity_tokens
            and w not in SENTIMENT_WORDS and not w.endswith("ed") and not w.endswith("ing")]
    cand.sort(key=lambda w: -total[w])
    out = []
    for w in cand:  # drop plural/singular duplicates
        if not any(w.rstrip("s") == o.rstrip("s") for o in out):
            out.append(w)
    return out[:max_terms]


def _entity_targets(ent: dict, max_n: int = 4) -> list[dict]:
    df = ent["table"]
    if df.empty:
        return []
    names = ent["shared_entities"] or list(df.groupby("entity")["mentions"].sum().sort_values(ascending=False).index[:3])
    out = []
    for name in names[:max_n]:
        words = name.split()
        last = words[-1]
        alts = [re.escape(name)] + ([re.escape(last)] if len(last) >= 3 and last.lower() not in GENERIC else [])
        out.append({"target": name, "kind": "person / organisation",
                    "pattern": re.compile(r"(?<![A-Za-z])(?:" + "|".join(alts) + r")(?![A-Za-z])", re.I)})
    return out


def analyze_targets(articles, scored: dict, ent: dict, sentiment, label_thr: float = 0.15) -> dict:
    ents = _entity_targets(ent)
    ent_tokens = {t.lower() for e in ents for t in e["target"].split()}
    for df_name in (ent["table"]["entity"].unique() if not ent["table"].empty else []):
        ent_tokens.update(t.lower() for t in str(df_name).split())
    topics = [{"target": t, "kind": "topic", "pattern": _pattern(t)} for t in _topic_terms(articles, ent_tokens)]
    targets = ents + topics

    rows = []  # one row per (article, target, mention segment)
    for a in articles:
        for tg in targets:
            for idx, sent in enumerate(a.sentences):
                m = tg["pattern"].search(sent)
                if not m:
                    continue
                seg = next(((s, e) for s, e in _segments(sent) if s <= m.start() < e), (0, len(sent)))
                if len(sent[seg[0]:seg[1]].split()) < 4:
                    seg = (0, len(sent))
                rows.append({"article": a.id, "target": tg["target"], "kind": tg["kind"], "sent_idx": idx,
                             "sentence": sent, "seg": seg, "match": (m.start(), m.end())})
    if rows:
        P = sentiment.predict_proba([r["sentence"][r["seg"][0]:r["seg"][1]] for r in rows])
        for r, p in zip(rows, P):
            r["polarity"] = float(p[2] - p[0])

    per_article = {a.id: [] for a in articles}
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["article"], r["target"])].append(r)
    for (aid, target), rs in grouped.items():
        pol = sum(r["polarity"] for r in rs) / len(rs)
        best = max(rs, key=lambda r: abs(r["polarity"]))
        per_article[aid].append({
            "target": target, "kind": rs[0]["kind"], "mentions": len(rs), "polarity": pol,
            "label": "positive" if pol > label_thr else "negative" if pol < -label_thr else "neutral",
            "sentence": best["sentence"], "seg_start": best["seg"][0], "seg_end": best["seg"][1],
            "match_start": best["match"][0], "match_end": best["match"][1], "evidence_polarity": best["polarity"]})
    for lst in per_article.values():
        lst.sort(key=lambda x: -abs(x["polarity"]))
    matrix = defaultdict(dict)
    for aid, lst in per_article.items():
        for x in lst:
            matrix[x["target"]][aid] = x["polarity"]
    return {"per_article": per_article, "matrix": dict(matrix), "targets": [t["target"] for t in targets]}


def biggest_differences(matrix: dict, n: int = 2) -> list[tuple[str, str, float, str, float]]:
    """Targets where two articles disagree most: (target, hi_article, hi_pol, lo_article, lo_pol)."""
    out = []
    for target, d in matrix.items():
        if len(d) >= 2:
            hi, lo = max(d, key=d.get), min(d, key=d.get)
            out.append((target, hi, d[hi], lo, d[lo]))
    out.sort(key=lambda x: -(x[2] - x[4]))
    return [x for x in out if x[2] - x[4] >= 0.3][:n]
