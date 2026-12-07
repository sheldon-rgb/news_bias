"""Detailed (expert) view: all the analysis tabs."""
import json

import pandas as pd
import streamlit as st

from nlp.lexicons import FRAME_LEXICON
from nlp.pipeline import to_jsonable
from nlp.report import build_markdown
from nlp.xai import highlight_spans, highlight_weights

OBS, MOD, LLM = "🟦 **Observed text evidence**", "🟧 **Model prediction**", "🟪 **LLM interpretation**"



def tone_word(p: float) -> str:
    return "Positive" if p > 0.10 else "Negative" if p < -0.10 else "Neutral"


def portrayal_text(p: float) -> str:
    icon = {"Positive": "🟢", "Negative": "🔴", "Neutral": "⚪"}[tone_word(p)]
    return f"{icon} {tone_word(p)} ({p:+.2f})"


def render_details(R):
    arts = R["articles"]
    by_id = {a.id: a for a in arts}
    name = {a.id: a.source for a in arts}


    def quote_badge(obj):
        qc = obj.get("quote_check", {})
        return {"verified": "✅ quote verified", "approximate": "🟡 approximate match",
                "not found": "❌ quote NOT found in article", "missing": "⚪ no quote"}.get(qc.get("status"), "")


    with st.expander("Backends & warnings", expanded=bool(R["warnings"])):
        st.json(R["backends"])
        for w in R["warnings"]:
            st.warning(w)

    T = st.tabs(["Overview", "Summaries", "Sentiment & tone", "Loaded language", "Framing", "Claims",
                 "Headlines", "Entities", "XAI evidence", "Report"])

    # ───────────────────────── Overview ─────────────────────────
    with T[0]:
        st.subheader("Overall comparison")
        for line in R["overall"]:
            st.markdown(f"- {line}")
        rows = [{"Article": a.id, "Source": a.source, "Headline": a.title, "Words": a.word_count,
                 "Tone": R["sentiment"][a.id]["label"], "Polarity": round(R["sentiment"][a.id]["polarity"], 2),
                 "Loaded / 1000 words": R["loaded_stats"][a.id]["density_per_1000_words"],
                 "Top frame": R["framing"][a.id]["top_frame"]} for a in arts]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(MOD + f" — article-level semantic similarity ({R['backends']['similarity']})")
        ids = [a.id for a in arts]
        st.dataframe(pd.DataFrame(R["similarity_matrix"], index=ids, columns=ids).round(2), width="stretch")
        st.markdown("**Sentence coverage** — share of the row article's sentences that the column article also reports")
        cov = pd.DataFrame([[float("nan") if r == c else R["coverage"][(r, c)] for c in ids] for r in ids], index=ids, columns=ids)
        st.dataframe(cov.round(2), width="stretch")
        if R["llm"].get("enabled"):
            c = R["llm"]["comparison"]
            st.markdown(LLM + f" ({R['llm']['model']})")
            st.write(c.get("overall_comparison", ""))
            st.caption(c.get("caveats", ""))
        elif R["llm"].get("error"):
            st.error(R["llm"]["error"])

    # ───────────────────────── Summaries ─────────────────────────
    with T[1]:
        for a in arts:
            with st.container(border=True):
                st.markdown(f"**{a.label}** — {a.title}")
                st.markdown(OBS + " (extractive: sentences copied from the article)")
                st.write(" ".join(R["extractive_summary"][a.id]["sentences"]))
                if R["llm"].get("enabled"):
                    st.markdown(LLM)
                    st.write(R["llm"]["per_article"][a.id].get("summary", ""))

    # ───────────────────────── Sentiment ─────────────────────────
    with T[2]:
        st.markdown(MOD + f" — {R['backends']['sentiment']}")
        probs = pd.DataFrame({name[a.id]: R["sentiment"][a.id]["mean_probs"] for a in arts}).T
        st.bar_chart(probs[["negative", "neutral", "positive"]])
        traj = pd.concat({name[a.id]: pd.Series([r["polarity"] for r in R["sentence_scores"][a.id]]) for a in arts}, axis=1)
        st.markdown("**Sentence-by-sentence polarity** (positive − negative probability; x = sentence number)")
        st.line_chart(traj)
        st.markdown(MOD + f" — emotion profile ({R['backends']['emotion']})")
        st.dataframe(pd.DataFrame({name[a.id]: R["emotion"][a.id] for a in arts}).T.round(3), width="stretch")
        pick = st.selectbox("Inspect sentences of", ids, format_func=lambda i: by_id[i].label)
        st.dataframe(pd.DataFrame(R["sentence_scores"][pick])[["idx", "sentence", "label", "negative", "neutral", "positive"]]
                     .round(3), hide_index=True, width="stretch")

    # ───────────────────────── Loaded language ─────────────────────────
    with T[3]:
        st.markdown(OBS + " — every highlighted word is a lexicon match you can inspect in `nlp/lexicons.py`.")
        for a in arts:
            st_ = R["loaded_stats"][a.id]
            with st.expander(f"{a.label} — {st_['count']} hits · {st_['density_per_1000_words']} per 1000 words",
                             expanded=True):
                if st_["by_category"]:
                    st.bar_chart(pd.Series(st_["by_category"], name="hits"))
                hits = R["loaded_hits"][a.id]
                for idx in sorted({h["sentence_idx"] for h in hits}):
                    hs = [h for h in hits if h["sentence_idx"] == idx]
                    st.markdown(highlight_spans(hs[0]["sentence"], [(h["start"], h["end"], h["category"]) for h in hs]),
                                unsafe_allow_html=True)
                    st.caption(", ".join(f"“{h['matched']}” → {h['category']}" for h in hs))
                if not hits:
                    st.write("No lexicon matches found.")
                pol = R["polarized_sentences"][a.id]
                if pol:
                    st.markdown(MOD + " — strongly polarised sentences (classifier confidence ≥ 0.80)")
                    for r in pol:
                        st.markdown(f"- *{r['label']}* ({r['confidence']:.2f}): {r['sentence']}")

    # ───────────────────────── Framing ─────────────────────────
    with T[4]:
        st.markdown(OBS + " — frame = share of frame keywords in the article. Keyword lists: " +
                    "; ".join(f"**{k}** ({len(v)} words)" for k, v in FRAME_LEXICON.items()))
        fr = pd.DataFrame({name[a.id]: R["framing"][a.id]["share"] for a in arts}).T
        st.bar_chart(fr)
        lead = pd.DataFrame({name[a.id]: R["framing"][a.id]["lead_share"] for a in arts}).T
        with st.expander("Frame emphasis in the first 3 sentences (lead)"):
            st.dataframe(lead.round(2), width="stretch")
        for a in arts:
            with st.expander(f"{a.label} — dominant frame: {R['framing'][a.id]['top_frame']}"):
                for f, evs in R["framing"][a.id]["evidence"].items():
                    st.markdown(f"**{f}** ({R['framing'][a.id]['share'][f]:.0%})")
                    for e in evs:
                        st.markdown(f"> {e['sentence']}  \n> _keywords: {', '.join(e['keywords'])}_")
                if R["llm"].get("enabled"):
                    st.markdown(LLM)
                    for fm in R["llm"]["per_article"][a.id].get("frames", []):
                        st.markdown(f"**{fm.get('frame')}** — {fm.get('explanation')}  \n> {fm.get('evidence_quote')}  \n{quote_badge(fm)}")
                    st.caption(R["llm"]["per_article"][a.id].get("emphasis_and_omissions", ""))
        st.markdown("**Sentences only one article reports** " + MOD + " (no sentence in any other article is semantically close)")
        for a in arts:
            for u in R["unique_sentences"][a.id]:
                st.markdown(f"- **{a.source}:** {u['sentence']}  _(best match elsewhere: {u['best_match_in_others']:.2f})_")

    # ───────────────────────── Claims ─────────────────────────
    with T[5]:
        cc = R["claim_comparison"]
        st.markdown(OBS + " — claims are sentences selected by rules (attribution verbs, numbers, names, quotes).")
        for a in arts:
            with st.expander(f"{a.label} — {len(R['claims'][a.id])} claims"):
                st.dataframe(pd.DataFrame(R["claims"][a.id])[["claim", "type", "attributed_to", "numbers"]]
                             if R["claims"][a.id] else pd.DataFrame(), hide_index=True, width="stretch")
                if R["llm"].get("enabled"):
                    st.markdown(LLM)
                    for c in R["llm"]["per_article"][a.id].get("claims", []):
                        st.markdown(f"- {c.get('claim')} _(by {c.get('attributed_to')})_ · {quote_badge(c)}")
        st.subheader("Possible discrepancies")
        st.caption("Heuristic: two similar claims whose numbers or negation differ. Always check the original articles.")
        for c in cc["conflicts"]:
            st.warning(f"**{name[c['a']]} vs {name[c['b']]}** — {c['reason']}\n\n"
                       f"{name[c['a']]}: {c['claim_a']}\n\n{name[c['b']]}: {c['claim_b']}")
        if not cc["conflicts"]:
            st.write("None flagged.")
        st.subheader("Shared claims")
        for c in cc["shared"]:
            st.markdown(f"- **{name[c['a']]} ↔ {name[c['b']]}** (sim {c['similarity']}): {c['claim_a']}")
        if not cc["shared"]:
            st.write("None matched.")
        if R["llm"].get("enabled"):
            comp = R["llm"]["comparison"]
            st.subheader("LLM comparison")
            st.markdown(LLM)
            for c in comp.get("common_claims", []):
                st.markdown(f"- **Common:** {c.get('claim')} ({', '.join(c.get('articles', []))})")
            for c in comp.get("conflicting_claims", []):
                st.markdown(f"- **Conflict — {c.get('topic')}**")
                for p in c.get("positions", []):
                    st.markdown(f"  - {p.get('article')}: {p.get('position')} · {quote_badge(p)}")

    # ───────────────────────── Headlines ─────────────────────────
    with T[6]:
        for a in arts:
            h = R["headlines"][a.id]
            with st.container(border=True):
                st.markdown(f"**{a.source}:** “{h['headline']}”")
                m1, m2, m3 = st.columns(3)
                m1.metric("Headline polarity", f"{h['headline_polarity']:+.2f}")
                m2.metric("Body polarity", f"{h['body_polarity']:+.2f}")
                m3.metric("Similarity to lead", f"{h['similarity_to_lead']:.2f}")
                st.markdown(f"Closest supporting sentence ({h['best_support_score']:.2f}): _{h['best_support_sentence']}_")
                for f in h["flags"]:
                    st.markdown(f"- ⚠️ {f}")
                if not h["flags"]:
                    st.markdown("- No flags raised.")
        st.markdown("**Headline-to-headline similarity**")
        st.dataframe(pd.DataFrame(R["headline_similarity"], index=ids, columns=ids).round(2), width="stretch")

    # ───────────────────────── Entities ─────────────────────────
    with T[7]:
        df = R["entities"]["table"]
        if df.empty:
            st.write("No entities found.")
        else:
            df = df.copy()
            df["portrayal"] = df["avg_sentence_polarity"].map(portrayal_text)
            st.markdown(OBS + " (mentions, nearby words) + " + MOD + " (tone of the sentences that mention them)")
            st.caption("🟢 Positive = the sentences mentioning them are mostly positive (above +0.10) · 🔴 Negative = mostly "
                       "negative (below −0.10) · ⚪ Neutral = in between. A quoted critic can make a sentence negative, so "
                       "always read the evidence sentence.")
            shared = R["entities"]["shared_entities"]

            st.subheader("Who is shown positively or negatively, article by article")
            cols = st.columns(len(arts))
            for col, a in zip(cols, arts):
                sub = df[df["article"] == a.id].sort_values("avg_sentence_polarity")
                neg, pos = sub[sub["avg_sentence_polarity"] < -0.10], sub[sub["avg_sentence_polarity"] > 0.10].iloc[::-1]
                fmt = lambda t: ", ".join(f"{r['entity']} ({r['avg_sentence_polarity']:+.2f})" for _, r in t.head(6).iterrows())
                with col:
                    st.markdown(f"**{a.source}**")
                    st.markdown("🔴 **Negative toward:** " + (fmt(neg) or "nothing clear"))
                    st.markdown("🟢 **Positive toward:** " + (fmt(pos) or "nothing clear"))

            if shared:
                st.subheader("Same person / group, compared across articles")
                st.dataframe(df[df["entity"].isin(shared)].pivot_table(index="entity", columns="source", values="portrayal",
                                                                      aggfunc="first"), width="stretch")
                for k, ent in enumerate(shared):
                    sub = df[df["entity"] == ent]
                    differs = len({tone_word(p) for p in sub["avg_sentence_polarity"]}) > 1
                    with st.expander(f"{'⚠️ ' if differs else ''}{ent}" + (" — portrayed differently" if differs else ""),
                                     expanded=differs and k < 3):
                        for _, r in sub.iterrows():
                            st.markdown(f"**{r['source']}** — {r['portrayal']} · {r['mentions']} mention(s)")
                            st.markdown("> " + r["example_sentence"])
                            extra = [f"{lbl}: {r[k_]}" for lbl, k_ in (("role", "roles"), ("described as", "adjectives"),
                                                                        ("nearby loaded words", "nearby_loaded_terms")) if r[k_]]
                            if extra:
                                st.caption(" · ".join(extra))
            with st.expander("All entities"):
                st.dataframe(df[["entity", "type", "source", "portrayal", "mentions", "roles", "adjectives",
                                 "nearby_loaded_terms", "example_sentence"]], hide_index=True, width="stretch")

    # ───────────────────────── XAI ─────────────────────────
    with T[8]:
        st.markdown("**How to read this.** The classifier gives a label; LIME/SHAP then perturb the sentence to show which words "
                    "pushed the prediction. 🔵 blue = towards the predicted label · 🟠 orange = against it. Hover for the weight.")
        for a in arts:
            st.subheader(a.label)
            X = R["xai"][a.id]
            if X["influential_words"]:
                st.markdown("Most influential words across explained sentences: " +
                            ", ".join(f"`{w}` ({v:.2f})" for w, v in X["influential_words"][:8]))
            for it in X["items"]:
                with st.container(border=True):
                    st.markdown(MOD + f" — **{it['label']}** (neg {it['probs']['negative']:.2f} / neu {it['probs']['neutral']:.2f} / "
                                f"pos {it['probs']['positive']:.2f})")
                    for key in ("lime", "shap"):
                        ex = it.get(key)
                        if not ex:
                            continue
                        if "error" in ex:
                            st.caption(f"{ex['method']} unavailable: {ex['error']}")
                            continue
                        st.markdown(f"**{ex['method']}**")
                        st.markdown(highlight_weights(it["sentence"], ex["weights"]), unsafe_allow_html=True)
                        st.dataframe(pd.DataFrame(ex["weights"], columns=["word", "weight"]).round(3), hide_index=True, width="stretch")
            if not X["items"]:
                st.write("XAI was disabled.")
        st.caption("LIME/SHAP explain the *sentiment classifier*. They do not explain LLM output; for the LLM layer, evidence is "
                   "shown as verbatim quotes that are programmatically checked against the article.")

    # ───────────────────────── Report ─────────────────────────
    with T[9]:
        md = build_markdown(R)
        d1, d2 = st.columns(2)
        d1.download_button("Download report (.md)", md, file_name="news_comparison_report.md", mime="text/markdown")
        d2.download_button("Download full results (.json)", json.dumps(to_jsonable({k: v for k, v in R.items()}), indent=2, default=str),
                           file_name="news_comparison_results.json", mime="application/json")
        st.markdown(md)

