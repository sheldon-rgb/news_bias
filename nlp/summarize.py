"""Extractive summary: sentences closest to the article centroid (TF-IDF), lightly favouring the lead."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def extractive_summary(sentences: list[str], k: int = 3) -> dict:
    if len(sentences) <= k:
        return {"indices": list(range(len(sentences))), "sentences": list(sentences)}
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(sentences).toarray()
    centroid = X.mean(axis=0)
    norm = np.linalg.norm(centroid) or 1.0
    score = X @ centroid / norm
    score = score + 0.15 * np.linspace(1, 0, len(sentences))  # lead bias (news is inverted-pyramid)
    idx = sorted(np.argsort(-score)[:k].tolist())
    return {"indices": idx, "sentences": [sentences[i] for i in idx]}
