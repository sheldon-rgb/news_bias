"""Sentiment + emotion. Transformer models when available, transparent lexicon fallback otherwise."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .lexicons import EMOTION_LEXICON, INTENSIFIERS, NEGATIVE, NEGATORS, POSITIVE

LABELS = ["negative", "neutral", "positive"]
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DEFAULT_EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
_IDX = {"negative": 0, "neg": 0, "label_0": 0, "neutral": 1, "neu": 1, "label_1": 1,
        "positive": 2, "pos": 2, "label_2": 2}


def _lex_score(text: str) -> float:
    toks = re.findall(r"[a-z][a-z'\-]*", text.lower())
    s = 0.0
    for i, t in enumerate(toks):
        v = 1.0 if t in POSITIVE else -1.0 if t in NEGATIVE else 0.0
        if not v:
            continue
        if i > 0 and toks[i - 1] in INTENSIFIERS:
            v *= 1.5
        if any(x in NEGATORS for x in toks[max(0, i - 3):i]):
            v *= -0.8
        s += v
    return s


def _lex_proba(text: str) -> list[float]:
    s = _lex_score(text)
    logits = np.array([-0.9 * s, 1.0, 0.9 * s])
    e = np.exp(logits - logits.max())
    return list(e / e.sum())


class SentimentAnalyzer:
    def __init__(self, use_transformer: bool = True, model_name: str = DEFAULT_SENTIMENT_MODEL):
        self.pipe = None
        self.backend = "lexicon (rule-based fallback)"
        self.load_error = None
        if use_transformer:
            try:
                from transformers import pipeline
                self.pipe = pipeline("text-classification", model=model_name)
                self.backend = model_name
            except Exception as e:  # offline, not installed, etc.
                self.load_error = f"{type(e).__name__}: {e}"

    def predict_proba(self, texts) -> np.ndarray:
        """Return an (n, 3) array of [negative, neutral, positive]. This is the function LIME/SHAP call."""
        texts = [t if t and t.strip() else "." for t in texts]
        if self.pipe is None:
            return np.array([_lex_proba(t) for t in texts])
        out = self.pipe(texts, batch_size=16, truncation=True, max_length=256, top_k=None)
        arr = np.zeros((len(texts), 3))
        for i, scores in enumerate(out):
            for d in scores:
                arr[i, _IDX[d["label"].lower()]] = d["score"]
        return arr

    def score_sentences(self, sentences: list[str]) -> list[dict]:
        P = self.predict_proba(sentences)
        rows = []
        for i, (s, p) in enumerate(zip(sentences, P)):
            rows.append({"idx": i, "sentence": s, "negative": float(p[0]), "neutral": float(p[1]),
                         "positive": float(p[2]), "label": LABELS[int(p.argmax())],
                         "polarity": float(p[2] - p[0]), "confidence": float(p.max())})
        return rows

    @staticmethod
    def summarize(scored: list[dict]) -> dict:
        P = np.array([[r["negative"], r["neutral"], r["positive"]] for r in scored])
        w = np.array([max(len(r["sentence"].split()), 1) for r in scored], float)
        mean = (P * w[:, None]).sum(0) / w.sum()
        pol = float(mean[2] - mean[0])
        label = "positive" if pol > 0.10 else "negative" if pol < -0.10 else "neutral / mixed"
        return {"mean_probs": dict(zip(LABELS, map(float, mean))), "polarity": pol, "label": label,
                "label_counts": dict(Counter(r["label"] for r in scored))}


class EmotionAnalyzer:
    def __init__(self, use_transformer: bool = True, model_name: str = DEFAULT_EMOTION_MODEL):
        self.pipe = None
        self.backend = "lexicon (rule-based fallback)"
        self.load_error = None
        if use_transformer:
            try:
                from transformers import pipeline
                self.pipe = pipeline("text-classification", model=model_name)
                self.backend = model_name
            except Exception as e:
                self.load_error = f"{type(e).__name__}: {e}"

    def predict_proba(self, texts) -> np.ndarray:
        texts = [t if t and t.strip() else "." for t in texts]
        arr = np.zeros((len(texts), len(EMOTIONS)))
        if self.pipe is not None:
            out = self.pipe(texts, batch_size=16, truncation=True, max_length=256, top_k=None)
            for i, scores in enumerate(out):
                for d in scores:
                    if d["label"].lower() in EMOTIONS:
                        arr[i, EMOTIONS.index(d["label"].lower())] = d["score"]
            return arr
        for i, t in enumerate(texts):
            toks = re.findall(r"[a-z][a-z'\-]*", t.lower())
            hits = {e: sum(tok in words for tok in toks) for e, words in EMOTION_LEXICON.items()}
            total = sum(hits.values())
            if total == 0:
                arr[i, EMOTIONS.index("neutral")] = 1.0
            else:
                for e, h in hits.items():
                    arr[i, EMOTIONS.index(e)] = h / total
        return arr

    def profile(self, sentences: list[str]) -> dict:
        """Length-weighted mean emotion distribution over the article's sentences."""
        P = self.predict_proba(sentences)
        w = np.array([max(len(s.split()), 1) for s in sentences], float)
        mean = (P * w[:, None]).sum(0) / w.sum()
        return dict(zip(EMOTIONS, map(float, mean)))
