"""Orchestrates every module and returns one results dict that the UI and the report builder both read."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import claims as claims_mod
from . import entities, framing, headline, llm, loaded_language, similarity, targets, xai
from .lexicons import NEGATIVE, POSITIVE
from .preprocess import get_nlp
from .sentiment import EmotionAnalyzer, SentimentAnalyzer
from .summarize import extractive_summary


@dataclass
class Config:
    use_transformers: bool = True
    llm_provider: str = "none"          # "none" | "groq" | "gemini" | "openai"
    llm_api_key: str = ""
    llm_model: str = ""
    run_lime: bool = True
    run_shap: bool = False
    xai_sentences: int = 3
    lime_samples: int = 300
    claims_per_article: int = 5


class ModelHub:
    """Loads the heavy models once (the Streamlit app caches one instance)."""

    def __init__(self, use_transformers: bool = True):
        self.sentiment = SentimentAnalyzer(use_transformers)
        self.emotion = EmotionAnalyzer(use_transformers)
        self.embedder = _make_embedder(use_transformers)

    def backends(self) -> dict:
        _, full = get_nlp()
        return {"sentiment": self.sentiment.backend, "emotion": self.emotion.backend,
                "similarity": self.embedder.backend,
                "spaCy": "en_core_web_sm (NER + parser)" if full else "blank pipeline + regex entities (fallback)"}


def _make_embedder(flag):
    return similarity.Embedder(flag)


def run_analysis(articles, cfg: Config, hub: ModelHub | None = None, progress=None) -> dict:
    step = progress or (lambda f, m: None)
    hub = hub or ModelHub(cfg.use_transformers)
    R: dict = {"articles": articles, "backends": hub.backends(), "warnings": []}
    for name, comp in (("sentiment", hub.sentiment), ("emotion", hub.emotion), ("similarity", hub.embedder)):
        if comp.load_error:
            R["warnings"].append(f"{name} model unavailable, using fallback — {comp.load_error[:160]}")
    if not get_nlp()[1]:
        R["warnings"].append("spaCy model en_core_web_sm not installed: entity analysis uses a regex fallback. "
                             "Run: python -m spacy download en_core_web_sm")

    step(0.05, "Sentiment & emotion")
    scored = {a.id: hub.sentiment.score_sentences(a.sentences) for a in articles}
    R["sentence_scores"] = scored
    R["sentiment"] = {a.id: hub.sentiment.summarize(scored[a.id]) for a in articles}
    R["emotion"] = {a.id: hub.emotion.profile(a.sentences) for a in articles}

    step(0.20, "Loaded language & framing")
    R["loaded_hits"] = {a.id: loaded_language.detect(a.sentences) for a in articles}
    R["loaded_stats"] = {a.id: loaded_language.stats(R["loaded_hits"][a.id], a.word_count) for a in articles}
    R["polarized_sentences"] = {a.id: [r for r in scored[a.id] if r["label"] != "neutral" and r["confidence"] >= 0.80][:5]
                                for a in articles}
    R["framing"] = {a.id: framing.frame_profile(a.sentences) for a in articles}
    R["extractive_summary"] = {a.id: extractive_summary(a.sentences) for a in articles}

    step(0.35, "Semantic comparison")
    emb = hub.embedder.fit([s for a in articles for s in a.sentences] + [a.title for a in articles])
    R["similarity_matrix"] = similarity.article_similarity(emb, articles)
    cov, unique, _ = similarity.coverage_and_unique(emb, articles)
    R["coverage"], R["unique_sentences"] = cov, unique
    R["alignments"] = {f"{a.id}|{b.id}": similarity.best_alignments(emb, a, b)
                       for i, a in enumerate(articles) for b in articles[i + 1:]}

    step(0.50, "Claims")
    R["claims"] = {a.id: claims_mod.extract_claims(a.sentences, cfg.claims_per_article) for a in articles}
    R["claim_comparison"] = claims_mod.compare_claims(R["claims"], emb)

    step(0.60, "Headlines")
    R["headlines"] = {a.id: headline.analyze_headline(a, emb, hub.sentiment, R["sentiment"][a.id]) for a in articles}
    R["headline_similarity"] = headline.headline_similarity(emb, articles)

    step(0.68, "Entities")
    R["entities"] = entities.analyze_entities(articles, scored)

    step(0.72, "What each article is positive / negative toward")
    R["targets"] = targets.analyze_targets(articles, scored, R["entities"], hub.sentiment)

    step(0.75, "Explainable AI (LIME / SHAP)")
    R["xai"] = {}
    for a in articles:
        items = []
        for r in xai.pick_sentences(scored[a.id], cfg.xai_sentences):
            item = {"sentence_idx": r["idx"], "sentence": r["sentence"],
                    "probs": {k: r[k] for k in ("negative", "neutral", "positive")}, "label": r["label"]}
            if cfg.run_lime:
                item["lime"] = xai.lime_explain(hub.sentiment, r["sentence"], num_samples=cfg.lime_samples)
            if cfg.run_shap:
                item["shap"] = xai.shap_explain(hub.sentiment, r["sentence"])
            items.append(item)
        expl = [i[k] for i in items for k in ("lime", "shap") if k in i and "weights" in i[k]]
        R["xai"][a.id] = {"items": items, "influential_words": xai.aggregate_influence(expl)}

    step(0.84, "Finding the statements behind each tone")
    R["tone_evidence"] = {}
    for a in articles:
        rows = scored[a.id]
        picks = {"negative": sorted([r for r in rows if r["polarity"] < -0.20], key=lambda r: r["polarity"])[:2],
                 "positive": sorted([r for r in rows if r["polarity"] > 0.20], key=lambda r: -r["polarity"])[:2]}
        ev = {"negative": [], "positive": []}
        for kind, lst in picks.items():
            lex = NEGATIVE if kind == "negative" else POSITIVE
            for r in lst:
                if cfg.run_lime:
                    w = xai.lime_explain(hub.sentiment, r["sentence"], num_samples=min(cfg.lime_samples, 150),
                                         target=kind)["weights"]
                else:  # fallback: lexicon words
                    w = [(t, 1.0) for t in set(re.findall(r"[A-Za-z][A-Za-z'\-]*", r["sentence"])) if t.lower() in lex]
                ev[kind].append({"sentence_idx": r["idx"], "sentence": r["sentence"], "polarity": r["polarity"],
                                 "weights": w})
        R["tone_evidence"][a.id] = ev

    R["llm"] = {"enabled": False}
    client = llm.LLMClient(cfg.llm_provider, cfg.llm_api_key, cfg.llm_model)
    if client.enabled:
        step(0.88, f"LLM analysis ({client.provider}:{client.model})")
        try:
            per = {a.id: llm.analyze_article(client, a) for a in articles}
            if client.model != client.requested_model:
                R["warnings"].append(f"Model '{client.requested_model}' was not available for your key, so "
                                     f"'{client.model}' was used instead.")
            cut = [a.source for a in articles if per[a.id].get("truncated")]
            if cut:
                R["warnings"].append(f"The AI assistant only read the first {client.article_chars} characters of: "
                                     f"{', '.join(cut)} (keeps the free tier within its limits).")
            step(0.96, "LLM comparison")
            R["llm"] = {"enabled": True, "model": f"{client.provider}:{client.model}", "per_article": per,
                        "comparison": llm.compare(client, articles, per)}
        except Exception as e:
            R["llm"] = {"enabled": False, "error": str(e)}
            R["warnings"].append(f"LLM layer failed: {e}")

    R["overall"] = overall_findings(R)
    step(1.0, "Done")
    return R


def overall_findings(R: dict) -> list[str]:
    """Rule-based, directly computed observations (no LLM). Each line states what it was computed from."""
    arts, out = R["articles"], []
    pol = {a.id: R["sentiment"][a.id]["polarity"] for a in arts}
    hi, lo = max(pol, key=pol.get), min(pol, key=pol.get)
    by_id = {a.id: a for a in arts}
    if hi != lo:
        out.append(f"Most positive overall tone: {by_id[hi].source} ({pol[hi]:+.2f}); most negative: "
                   f"{by_id[lo].source} ({pol[lo]:+.2f}) [model: sentence-level sentiment].")
    dens = {a.id: R["loaded_stats"][a.id]["density_per_1000_words"] for a in arts}
    d = max(dens, key=dens.get)
    out.append(f"Highest loaded-language density: {by_id[d].source} ({dens[d]} per 1000 words) "
               f"vs lowest {min(dens.values())} [observed: lexicon matches].")
    S = R["similarity_matrix"]
    iu = np.triu_indices(len(arts), 1)
    if len(iu[0]):
        k = int(np.argmin(S[iu]))
        i, j = iu[0][k], iu[1][k]
        out.append(f"Least similar pair: {arts[i].source} vs {arts[j].source} (cosine {S[i, j]:.2f}) [model: {R['backends']['similarity']}].")
    frames = {a.source: R["framing"][a.id]["top_frame"] for a in arts}
    out.append("Dominant frame per source: " + "; ".join(f"{s}: {f}" for s, f in frames.items()) + " [observed: frame keywords].")
    cc = R["claim_comparison"]
    out.append(f"Claim comparison: {len(cc['shared'])} shared, {len(cc['conflicts'])} possible discrepancies "
               f"(heuristic — verify manually), {sum(len(v) for v in cc['unique'].values())} unmatched [rule-based + similarity].")
    return out


def to_jsonable(o):
    import pandas as pd
    from .types import Article
    if isinstance(o, Article):
        return {"id": o.id, "source": o.source, "title": o.title, "url": o.url, "words": o.word_count}
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, dict):
        return {(k if isinstance(k, (str, int, float, bool)) or k is None else "|".join(map(str, k))): to_jsonable(v)
                for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.round(4).tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o
