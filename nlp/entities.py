"""Named-entity portrayal: who is mentioned, in what sentences, with what tone, verbs and nearby loaded words."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import pandas as pd

from . import loaded_language
from .preprocess import get_nlp

KEEP = {"PERSON", "ORG", "GPE", "NORP", "EVENT", "LOC", "FAC", "LAW"}
CAPS = re.compile(r"\b[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)*")
SKIP_SINGLE = {"The", "A", "An", "In", "On", "At", "He", "She", "They", "It", "But", "And", "However", "This", "That",
               "These", "Those", "Several", "Dozens", "About", "Over", "Monday", "Tuesday", "Wednesday", "Thursday",
               "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December", "Supporters", "Critics", "Residents"}
TITLES = {"mr", "mrs", "ms", "dr", "mayor", "president", "councilmember", "senator", "minister", "prime", "the"}


def _extract(article) -> list[dict]:
    nlp, full = get_nlp()
    loaded = loaded_language.detect(article.sentences)
    by_sent = defaultdict(list)
    for h in loaded:
        by_sent[h["sentence_idx"]].append(h)
    out = []
    if full:
        for idx, doc in enumerate(nlp.pipe(article.sentences)):
            for ent in doc.ents:
                if ent.label_ not in KEEP:
                    continue
                root, role = ent.root, None
                if root.dep_ in ("nsubj", "nsubjpass") and root.head.pos_ == "VERB":
                    role = f"subject of '{root.head.lemma_}'"
                elif root.dep_ == "dobj" and root.head.pos_ == "VERB":
                    role = f"object of '{root.head.lemma_}'"
                adjs = [t.text.lower() for t in doc if t.pos_ == "ADJ" and abs(t.i - ent.start) <= 4
                        and not (ent.start <= t.i < ent.end)]
                near = [h["matched"].lower() for h in by_sent[idx]
                        if abs(h["start"] - ent.end_char) <= 60 or abs(ent.start_char - h["end"]) <= 60]
                out.append({"surface": ent.text, "label": ent.label_, "sent_idx": idx, "role": role,
                            "adjs": adjs, "near_loaded": near})
    else:  # fallback: capitalised phrases (no NER model installed)
        for idx, s in enumerate(article.sentences):
            for m in CAPS.finditer(s):
                txt = m.group(0)
                if (len(txt.split()) == 1 and (m.start() == 0 or txt in SKIP_SINGLE)) or txt in SKIP_SINGLE:
                    continue
                near = [h["matched"].lower() for h in by_sent[idx]
                        if abs(h["start"] - m.end()) <= 60 or abs(m.start() - h["end"]) <= 60]
                out.append({"surface": txt, "label": "ENTITY", "sent_idx": idx, "role": None, "adjs": [],
                            "near_loaded": near})
    return out


def _norm(s: str) -> tuple:
    toks = [t for t in re.findall(r"[a-z][a-z'\-]*", s.lower()) if t not in TITLES]
    return tuple(toks)


def analyze_entities(articles, scored: dict[str, list[dict]]) -> dict:
    raw = {a.id: _extract(a) for a in articles}
    forms = Counter(_norm(e["surface"]) for es in raw.values() for e in es if _norm(e["surface"]))
    alias = {}
    for f in forms:  # merge "Hale" into "Dana Hale" when it is a suffix of a longer form
        longer = [g for g in forms if len(g) > len(f) and g[-len(f):] == f]
        alias[f] = max(longer, key=lambda g: forms[g]) if longer else f
    rows = []
    for a in articles:
        groups = defaultdict(list)
        for e in raw[a.id]:
            k = _norm(e["surface"])
            if k:
                groups[alias[k]].append(e)
        for key, es in groups.items():
            sents = sorted({e["sent_idx"] for e in es})
            pols = [scored[a.id][i]["polarity"] for i in sents]
            best = max(sents, key=lambda i: abs(scored[a.id][i]["polarity"]))
            rows.append({"entity": " ".join(key).title(), "type": Counter(e["label"] for e in es).most_common(1)[0][0],
                         "article": a.id, "source": a.source, "mentions": len(es),
                         "avg_sentence_polarity": round(sum(pols) / len(pols), 3),
                         "roles": ", ".join(x for x, _ in Counter(e["role"] for e in es if e["role"]).most_common(3)),
                         "adjectives": ", ".join(x for x, _ in Counter(w for e in es for w in e["adjs"]).most_common(4)),
                         "nearby_loaded_terms": ", ".join(x for x, _ in Counter(w for e in es for w in e["near_loaded"]).most_common(4)),
                         "example_sentence": a.sentences[best]})
    df = pd.DataFrame(rows)
    shared = []
    if not df.empty:
        n_art = df.groupby("entity")["article"].nunique()
        tot = df.groupby("entity")["mentions"].sum()
        shared = [e for e in tot.sort_values(ascending=False).index if n_art[e] >= 2][:15]
    return {"table": df, "shared_entities": shared}
