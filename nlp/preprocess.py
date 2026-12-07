"""Text cleaning, sentence splitting and the shared spaCy pipeline."""
from __future__ import annotations

import functools
import re

import spacy

STOPWORDS = set(
    "a an the and or but of to in on at for with by from is are was were be been being it its this "
    "that these those as he she they we you i his her their our your not no will would has have had "
    "said also than then there which who whom whose what when where while about after before over".split()
)


@functools.lru_cache(maxsize=1)
def get_nlp():
    """Return (nlp, has_full_pipeline).

    Uses en_core_web_sm when installed (NER + parser + tagger). Otherwise falls back to a blank
    English pipeline with a rule-based sentence splitter, and the app says so in the UI.
    """
    try:
        return spacy.load("en_core_web_sm"), True
    except Exception:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp, False


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str, min_chars: int = 20) -> list[str]:
    nlp, _ = get_nlp()
    sents = [s.text.strip() for s in nlp(text).sents if s.text.strip()]
    merged: list[str] = []
    for s in sents:  # glue tiny fragments ("Mr.", "Yes.") onto the previous sentence
        if merged and len(s) < min_chars:
            merged[-1] += " " + s
        else:
            merged.append(s)
    return merged


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'\-]*", text)