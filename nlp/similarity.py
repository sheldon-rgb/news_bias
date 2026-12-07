"""Semantic similarity: Sentence Transformers when available, TF-IDF cosine otherwise."""
from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, use_transformer: bool = True, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = None
        self.vectorizer = None
        self.backend = "TF-IDF cosine (fallback)"
        self.load_error = None
        self.sent_thr, self.claim_thr = 0.25, 0.25
        if use_transformer:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(model_name)
                self.backend = model_name
                self.sent_thr, self.claim_thr = 0.55, 0.60
            except Exception as e:
                self.load_error = f"{type(e).__name__}: {e}"

    def fit(self, corpus: list[str]) -> "Embedder":
        """Only needed for the TF-IDF fallback (learns vocabulary/IDF from all submitted text)."""
        if self.model is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
            self.vectorizer.fit(corpus)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1))
        if self.model is not None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))
        return self.vectorizer.transform(texts).toarray()  # rows are L2-normalised

    def sim(self, a: list[str], b: list[str]) -> np.ndarray:
        if not a or not b:
            return np.zeros((len(a), len(b)))
        return self.encode(a) @ self.encode(b).T


def article_similarity(embedder: Embedder, articles) -> np.ndarray:
    E = embedder.encode([a.text for a in articles])
    return np.clip(E @ E.T, 0, 1)


def coverage_and_unique(embedder: Embedder, articles, top_n: int = 4):
    """For every ordered pair (A->B): share of A's sentences that B also covers.
    Also returns, per article, the sentences that no other article matches (emphasis differences)."""
    sims = {}
    for a in articles:
        for b in articles:
            if a.id != b.id:
                sims[(a.id, b.id)] = embedder.sim(a.sentences, b.sentences)
    cov = {}
    for (aid, bid), M in sims.items():
        cov[(aid, bid)] = float((M.max(axis=1) >= embedder.sent_thr).mean()) if M.size else 0.0
    unique = {}
    for a in articles:
        mats = [sims[(a.id, b.id)] for b in articles if b.id != a.id]
        best_other = np.max([M.max(axis=1) for M in mats], axis=0)  # best match in ANY other article
        order = np.argsort(best_other)
        unique[a.id] = [{"sentence_idx": int(i), "sentence": a.sentences[i], "best_match_in_others": float(best_other[i])}
                        for i in order[:top_n] if best_other[i] < embedder.sent_thr]
    return cov, unique, sims


def best_alignments(embedder: Embedder, a, b, top_n: int = 5):
    """Closest sentence pairs between two articles (shared content, shown side by side)."""
    M = embedder.sim(a.sentences, b.sentences)
    if M.size == 0:
        return []
    pairs = [(int(i), int(M[i].argmax()), float(M[i].max())) for i in range(M.shape[0])]
    pairs.sort(key=lambda x: -x[2])
    return [{"a_idx": i, "b_idx": j, "score": s, "a_sentence": a.sentences[i], "b_sentence": b.sentences[j]}
            for i, j, s in pairs[:top_n]]
