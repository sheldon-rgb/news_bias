"""Explainability: LIME / SHAP on the sentiment classifier + HTML highlighting helpers."""
from __future__ import annotations

import html
import re
from collections import defaultdict

import numpy as np

from .sentiment import LABELS


def pick_sentences(scored: list[dict], k: int = 3) -> list[dict]:
    """Sentences the classifier is most confidently polarised about (most informative to explain)."""
    non_neutral = [r for r in scored if r["label"] != "neutral"] or scored
    return sorted(non_neutral, key=lambda r: abs(r["polarity"]) * r["confidence"], reverse=True)[:k]


def lime_explain(analyzer, sentence: str, num_features: int = 8, num_samples: int = 300, target: str | None = None) -> dict:
    """target: explain a specific label ('negative'/'neutral'/'positive') instead of the predicted one."""
    from lime.lime_text import LimeTextExplainer
    probs = analyzer.predict_proba([sentence])[0]
    cls = LABELS.index(target) if target in LABELS else int(np.argmax(probs))
    exp = LimeTextExplainer(class_names=LABELS, random_state=42).explain_instance(
        sentence, analyzer.predict_proba, labels=(cls,), num_features=num_features, num_samples=num_samples)
    return {"method": "LIME", "predicted_label": LABELS[int(np.argmax(probs))], "explained_label": LABELS[cls],
            "probability": float(probs[cls]),
            "weights": [(str(w), float(v)) for w, v in exp.as_list(label=cls)], "num_samples": num_samples}


def shap_explain(analyzer, sentence: str, max_evals: int = 200) -> dict:
    try:
        import shap
        probs = analyzer.predict_proba([sentence])[0]
        cls = int(np.argmax(probs))
        explainer = shap.Explainer(analyzer.predict_proba, shap.maskers.Text(r"\W+"), output_names=LABELS)
        sv = explainer([sentence], max_evals=max_evals)
        weights = [(str(t).strip(), float(v[cls])) for t, v in zip(sv.data[0], sv.values[0]) if str(t).strip()]
        return {"method": "SHAP", "predicted_label": LABELS[cls], "probability": float(probs[cls]),
                "weights": weights}
    except Exception as e:  # SHAP is optional and version-sensitive; never break the app
        return {"method": "SHAP", "error": f"{type(e).__name__}: {e}"}


def aggregate_influence(explanations: list[dict], top_n: int = 10) -> list[tuple[str, float]]:
    """Which words most often drive the classifier's decisions across the explained sentences?"""
    agg = defaultdict(float)
    for ex in explanations:
        for w, v in ex.get("weights", []):
            agg[w.lower()] += abs(v)
    return sorted(agg.items(), key=lambda x: -x[1])[:top_n]


def highlight_weights(sentence: str, weights: list[tuple[str, float]]) -> str:
    """Blue = pushes towards the predicted label, orange = pushes against it. Hover shows the weight."""
    wmap = {w.lower(): v for w, v in weights}
    mx = max((abs(v) for v in wmap.values()), default=1.0) or 1.0
    out = []
    for part in re.split(r"(\W+)", sentence):
        v = wmap.get(part.lower())
        if v is None or not part.strip():
            out.append(html.escape(part))
            continue
        a = min(0.85, 0.15 + 0.7 * abs(v) / mx)
        color = f"rgba(33,150,243,{a:.2f})" if v > 0 else f"rgba(255,152,0,{a:.2f})"
        out.append(f'<span title="{v:+.3f}" style="background:{color};padding:1px 3px;border-radius:3px">'
                   f"{html.escape(part)}</span>")
    return "".join(out).replace("$", "&#36;")


def highlight_spans(sentence: str, spans: list[tuple[int, int, str]]) -> str:
    """Highlight character spans (start, end, tooltip) — used for loaded-language hits."""
    out, pos = [], 0
    for s, e, tip in sorted(spans):
        if s < pos:
            continue
        out.append(html.escape(sentence[pos:s]))
        out.append(f'<span title="{html.escape(tip)}" style="background:rgba(244,67,54,0.30);padding:1px 3px;'
                   f'border-radius:3px">{html.escape(sentence[s:e])}</span>')
        pos = e
    out.append(html.escape(sentence[pos:]))
    return "".join(out).replace("$", "&#36;")


def highlight_tone(sentence: str, weights: list[tuple[str, float]], kind: str) -> str:
    """Highlight only the words that pushed the sentence towards `kind` (red = negative, green = positive)."""
    wmap = {w.lower(): v for w, v in weights if v > 0}
    mx = max(wmap.values(), default=1.0) or 1.0
    rgb = "244,67,54" if kind == "negative" else "76,175,80"
    out = []
    for part in re.split(r"(\W+)", sentence):
        v = wmap.get(part.lower())
        if v is None or not part.strip() or v < 0.2 * mx:
            out.append(html.escape(part))
        else:
            a = min(0.55, 0.20 + 0.40 * v / mx)
            out.append(f'<span style="background:rgba({rgb},{a:.2f});padding:1px 3px;border-radius:3px;'
                       f'font-weight:600">{html.escape(part)}</span>')
    return "".join(out).replace("$", "&#36;")


def highlight_target(sentence: str, seg_start: int, seg_end: int, m_start: int, m_end: int, label: str) -> str:
    """Bold the target, and tint the clause whose tone was scored (red / green / grey)."""
    if not (seg_start <= m_start and m_end <= seg_end):
        seg_start, seg_end = 0, len(sentence)
    rgb = {"negative": "244,67,54", "positive": "76,175,80"}.get(label, "158,158,158")
    e = html.escape
    out = (e(sentence[:seg_start]) +
           f'<span style="background:rgba({rgb},0.22);padding:1px 3px;border-radius:3px">'
           f"{e(sentence[seg_start:m_start])}<b>{e(sentence[m_start:m_end])}</b>{e(sentence[m_end:seg_end])}</span>" +
           e(sentence[seg_end:]))
    return out.replace("$", "&#36;")
