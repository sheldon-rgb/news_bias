"""Markdown report: every statement is tagged OBSERVED / MODEL / LLM so the evidence type is never ambiguous."""
from __future__ import annotations

from datetime import date

LEGEND = ("**Evidence labels:** `[OBSERVED]` = directly visible in the text (lexicon match, number, sentence) · "
          "`[MODEL]` = prediction from an ML model · `[LLM]` = LLM interpretation (quotes verified against the article).")


def build_markdown(R: dict) -> str:
    arts = R["articles"]
    L = [f"# Comparative News Narrative Report\n_Generated {date.today().isoformat()}_\n", LEGEND, "",
         "> This report describes observable language patterns. It does **not** label any source as truthful, false or biased.\n",
         "## 1. Overall comparison"]
    L += [f"- {x}" for x in R["overall"]]
    if R["llm"].get("enabled"):
        c = R["llm"]["comparison"]
        L += ["", f"**[LLM] Overall ({R['llm']['model']}):** {c.get('overall_comparison', '')}",
              f"_Caveats: {c.get('caveats', '')}_"]

    L += ["", "## 2. Individual articles"]
    for a in arts:
        s, ls, fr = R["sentiment"][a.id], R["loaded_stats"][a.id], R["framing"][a.id]
        L += [f"### {a.label} — {a.title}",
              f"- Words: {a.word_count} · Sentences: {len(a.sentences)}",
              f"- [MODEL] Tone: **{s['label']}** (polarity {s['polarity']:+.2f}); sentence labels {s['label_counts']}",
              f"- [OBSERVED] Loaded language: {ls['count']} hits ({ls['density_per_1000_words']}/1000 words); top terms {ls['top_terms'][:5]}",
              f"- [OBSERVED] Dominant frame: **{fr['top_frame']}**; shares " + ", ".join(f"{k} {v:.0%}" for k, v in fr["share"].items() if v),
              "- [OBSERVED] Extractive summary: " + " ".join(R["extractive_summary"][a.id]["sentences"])]
        if R["llm"].get("enabled"):
            L.append(f"- [LLM] Summary: {R['llm']['per_article'][a.id].get('summary', '')}")
        L.append("")

    L += ["## 3. Claims"]
    cc = R["claim_comparison"]
    L.append("**Shared claims**")
    L += [f"- {x['a']}/{x['b']} (sim {x['similarity']}): “{x['claim_a']}” ≈ “{x['claim_b']}”" for x in cc["shared"]] or ["- none matched"]
    L.append("**Possible discrepancies** (heuristic; verify against the sources)")
    L += [f"- {x['a']} vs {x['b']}: {x['reason']}\n  - {x['a']}: “{x['claim_a']}”\n  - {x['b']}: “{x['claim_b']}”" for x in cc["conflicts"]] or ["- none flagged"]

    L += ["", "## 4. Headlines"]
    for a in arts:
        h = R["headlines"][a.id]
        L.append(f"- **{a.source}:** “{h['headline']}” — tone gap {h['tone_gap']:+.2f}; lead similarity {h['similarity_to_lead']:.2f}")
        L += [f"  - {f}" for f in h["flags"]]

    L += ["", "## 5. Entities shared across articles"]
    df = R["entities"]["table"]
    for e in R["entities"]["shared_entities"][:8]:
        for _, r in df[df["entity"] == e].iterrows():
            L.append(f"- **{e}** in {r['source']}: {r['mentions']} mention(s), sentence polarity {r['avg_sentence_polarity']:+.2f}"
                     + (f", roles: {r['roles']}" if r["roles"] else "") + (f", nearby loaded terms: {r['nearby_loaded_terms']}" if r["nearby_loaded_terms"] else ""))

    L += ["", "## 5b. Tone toward people and topics [MODEL: sentiment of the clause around each mention]"]
    for a in arts:
        parts = [f"{x['target']} ({x['polarity']:+.2f})" for x in R["targets"]["per_article"][a.id] if x["label"] != "neutral"][:6]
        L.append(f"- **{a.source}:** " + (", ".join(parts) or "no clear tone toward any target"))

    L += ["", "## 6. Explainable-AI evidence (LIME / SHAP on the sentiment classifier)"]
    for a in arts:
        for it in R["xai"][a.id]["items"]:
            L.append(f"- **{a.source}**, “{it['sentence']}” → [MODEL] {it['label']}")
            for m in ("lime", "shap"):
                if m in it and "weights" in it[m]:
                    top = sorted(it[m]["weights"], key=lambda x: -abs(x[1]))[:5]
                    L.append(f"  - {it[m]['method']}: " + ", ".join(f"{w} ({v:+.2f})" for w, v in top))
    L += ["", "## 7. Limitations",
          "Lexicons and heuristics have limited coverage; sentiment models can misread sarcasm and quoted speech; "
          "claim discrepancy flags are heuristic; LLM output can be wrong even when quotes verify. Use this as a guide to "
          "read the articles, not as a verdict."]
    return "\n".join(L)
