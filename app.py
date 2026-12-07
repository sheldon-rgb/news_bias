"""Simple, friendly Streamlit UI. Detailed expert tabs live in detail_view.py."""
import os

import pandas as pd

import streamlit as st

from detail_view import render_details
from nlp.extraction import FetchError, fetch_article, make_article
from nlp.env import load_env
from nlp.llm import DEFAULT_MODELS, ENV_KEYS
from nlp.pipeline import Config, ModelHub, run_analysis
from nlp.report import build_markdown
from nlp.samples import SAMPLES
from nlp.targets import biggest_differences
from nlp.xai import highlight_target, highlight_tone

load_env()  # reads GROQ_API_KEY etc. from the .env file next to app.py (real environment variables win)

st.set_page_config(page_title="News Compare", page_icon="📰", layout="wide")

ANGLE = {"economic": "💰 Money & costs", "conflict": "⚔️ Conflict & criticism", "human interest": "👥 People's stories",
         "morality": "⚖️ Right vs wrong", "responsibility": "👉 Who is to blame", "procedural": "🏛️ Votes & process",
         "none detected": "—"}


def _safe(fn):
    """Streamlit treats $...$ as maths; escape it so prices like $38 and $52 display correctly."""
    def inner(body, *args, **kwargs):
        if isinstance(body, str) and not kwargs.get("unsafe_allow_html"):
            body = body.replace("\\$", "$").replace("$", "\\$")
        return fn(body, *args, **kwargs)
    inner._safe = True
    return inner


for _n in ("markdown", "caption", "warning", "error", "info", "write"):
    if not getattr(getattr(st, _n), "_safe", False):
        setattr(st, _n, _safe(getattr(st, _n)))


@st.cache_resource(show_spinner="Loading AI models (first time only)…")
def get_hub(use_transformers: bool) -> ModelHub:
    return ModelHub(use_transformers)


def load_samples():
    st.session_state["n_articles"] = len(SAMPLES)
    for i, s in enumerate(SAMPLES):
        st.session_state.update({f"src_{i}": s["source"], f"title_{i}": s["title"], f"text_{i}": s["text"]})
    st.session_state["auto_run"] = True


def reset_all():
    for k in ("R", "auto_run"):
        st.session_state.pop(k, None)
    for i in range(5):
        for pre in ("src_", "title_", "text_"):
            st.session_state[f"{pre}{i}"] = ""
    st.session_state["n_articles"] = 2


def tone(p):
    return ("😊 Positive", "green") if p > 0.10 else ("😠 Negative", "red") if p < -0.10 else ("😐 Neutral", "gray")


def level(d):
    return "Low" if d < 5 else "Medium" if d < 20 else "High"


# ───────────── sidebar (kept minimal) ─────────────
with st.sidebar:
    st.header("Settings")
    fast = st.toggle("Fast mode", value=True, help="On = no big model downloads, runs in seconds. "
                                                   "Off = smarter AI models (first run downloads ~1 GB).")
    with st.expander("Advanced"):
        run_lime = st.checkbox("Explain with LIME", value=True)
        run_shap = st.checkbox("Explain with SHAP (slower)", value=False)
        provider = st.selectbox("Optional AI assistant", ["none", "groq", "gemini", "openai"], index=1,
                                help="Groq is free and fast. Get a key at console.groq.com/keys")
        api_key = model = ""
        if provider != "none":
            api_key = os.environ.get(ENV_KEYS[provider], "")
            if api_key:
                st.success("🔑 API key loaded from the .env file", icon="✅")
            else:
                api_key = st.text_input("API key", type="password")
                st.caption(f"Tip: put it in the `.env` file as `{ENV_KEYS[provider]}=...` and you never type it again.")
            model = st.text_input("Model", value=DEFAULT_MODELS[provider])
            if provider == "groq":
                st.caption("Free tier is rate-limited, so the AI step can take a little longer. "
                           "If a model name is rejected, the app picks one your key can use.")
            st.caption("The article text is sent to this provider when you press Compare.")

# ───────────── header ─────────────
st.title("📰 News Compare")
st.markdown("See how different news sites tell **the same story** differently. "
            "Add 2 or more articles about one event and click **Compare**.")
st.caption("It shows evidence, not verdicts. It never says who is right or biased.")

c1, c2, c3 = st.columns([1, 1, 1])
c1.button("▶ Try with sample articles", on_click=load_samples, type="primary", width="stretch")
c2.button("🔄 Start new comparison", on_click=reset_all, width="stretch", help="Clears everything so you can paste new articles.")
n = c3.number_input("How many articles?", 2, 5, 2, key="n_articles")

specs = []
cols = st.columns(int(n))
for i, col in enumerate(cols):
    with col:
        st.markdown(f"**Article {i + 1}**")
        src = st.text_input("Website name", key=f"src_{i}", placeholder="e.g. BBC")
        txt = st.text_area("Paste the article text (or a link)", key=f"text_{i}", height=180)
        ttl = st.text_input("Headline (skip if you pasted a link)", key=f"title_{i}")
        specs.append((src, ttl, txt))

go = st.button("🔍 Compare", type="primary", width="stretch") or st.session_state.pop("auto_run", False)

if go:
    articles, errors = [], []
    for i, (src, ttl, txt) in enumerate(specs, start=1):
        t = txt.strip()
        try:
            if t.startswith("http") and " " not in t and "\n" not in t:
                articles.append(fetch_article(i, t, src))
            else:
                articles.append(make_article(i, src, ttl, t))
        except FetchError as e:
            errors.append(f"Article {i}: {e}")
        except Exception as e:
            errors.append(f"Article {i}: {e}  (If this was a link, paste the article text instead.)")
    for e in errors:
        st.error(e)
    if not errors:
        bar = st.progress(0.0, text="Starting…")
        cfg = Config(use_transformers=not fast, llm_provider=provider, llm_api_key=api_key, llm_model=model,
                     run_lime=run_lime, run_shap=run_shap)
        st.session_state["R"] = run_analysis(articles, cfg, get_hub(not fast),
                                             progress=lambda f, m: bar.progress(f, text=m))
        bar.empty()

R = st.session_state.get("R")
if not R:
    st.stop()

arts = R["articles"]
name = {a.id: a.source for a in arts}
st.divider()

# ───────────── 1. what stands out ─────────────
st.header("What stands out")
pol = {a.id: R["sentiment"][a.id]["polarity"] for a in arts}
dens = {a.id: R["loaded_stats"][a.id]["density_per_1000_words"] for a in arts}
finds = []
hi, lo = max(pol, key=pol.get), min(pol, key=pol.get)
if pol[hi] - pol[lo] > 0.15:
    finds.append(f"**Tone differs:** {name[hi]} sounds the most positive, {name[lo]} the most negative.")
else:
    finds.append("**Tone is similar** across the articles.")
d = max(dens, key=dens.get)
if dens[d] >= 5:
    finds.append(f"**Emotional words:** {name[d]} uses the most (about {dens[d]:.0f} per 1000 words).")
angles = {R["framing"][a.id]["top_frame"] for a in arts}
if len(angles) > 1:
    finds.append("**Different angles:** " + "; ".join(f"{name[a.id]} focuses on {ANGLE.get(R['framing'][a.id]['top_frame'])}"
                                                      for a in arts))
cc = R["claim_comparison"]
for c in cc["conflicts"][:2]:
    finds.append(f"**Facts don't match:** {name[c['a']]} and {name[c['b']]} — {c['reason']}.")
odd = [name[a.id] for a in arts if R["headlines"][a.id]["flags"]]
if odd:
    finds.append("**Headline check:** " + ", ".join(odd) + " — the headline may not match the article (see details).")
for tgt, hi_a, hi_p, lo_a, lo_p in biggest_differences(R["targets"]["matrix"]):
    finds.append(f"**Different view of {tgt}:** {name[hi_a]} sounds positive ({hi_p:+.2f}), "
                 f"{name[lo_a]} sounds negative ({lo_p:+.2f}).")
for f in finds:
    st.markdown(f"- {f}")

# ───────────── 2. article cards ─────────────
st.header("Side by side")
cards = st.columns(len(arts))
for col, a in zip(cards, arts):
    with col, st.container(border=True):
        label, color = tone(pol[a.id])
        st.markdown(f"### {a.source}")
        st.caption(f"“{a.title}”")
        st.markdown(f"**Tone:** :{color}[{label}]")
        st.progress((pol[a.id] + 1) / 2, text="negative  ←→  positive")
        st.markdown(f"**Emotional words:** {level(dens[a.id])} ({R['loaded_stats'][a.id]['count']})")
        st.markdown(f"**Main angle:** {ANGLE.get(R['framing'][a.id]['top_frame'])}")
        terms = [t for t, _ in R["loaded_stats"][a.id]["top_terms"][:5]]
        st.markdown("**Words to notice:** " + (" ".join(f"`{t}`" for t in terms) if terms else "none found"))

# ───────────── 2b. statements behind the tone ─────────────
st.header("Why does each one sound positive or negative?")
st.caption("These are real statements from each article. The highlighted words are what pushed the tone.")
tcols = st.columns(len(arts))
for col, a in zip(tcols, arts):
    ev = R["tone_evidence"][a.id]
    with col, st.container(border=True):
        st.markdown(f"### {a.source}")
        for kind, title in (("negative", "🔴 Sounds negative"), ("positive", "🟢 Sounds positive")):
            st.markdown(f"**{title}**")
            if ev[kind]:
                for it in ev[kind]:
                    st.markdown("> " + highlight_tone(it["sentence"], it["weights"], kind), unsafe_allow_html=True)
            else:
                st.caption("No clearly " + kind + " statements found.")

# ───────────── 2c. toward what? ─────────────
st.header("What is each article positive or negative toward?")
st.caption("Tone of the statements around each person or topic. It shows how they are talked about, not whether the "
           "article agrees with them. For example, a quoted critic can make the sentences around their name sound negative.")
TG = R["targets"]


def cell(v):
    return "—" if v is None else f"{'🟢' if v > 0.15 else '🔴' if v < -0.15 else '⚪'} {v:+.2f}"


if TG["matrix"]:
    order = sorted(TG["matrix"], key=lambda t: -(max(TG["matrix"][t].values()) - min(TG["matrix"][t].values())))
    st.dataframe(pd.DataFrame([{"Person / topic": t, **{name[a.id]: cell(TG["matrix"][t].get(a.id)) for a in arts}}
                               for t in order]), hide_index=True, width="stretch")
gcols = st.columns(len(arts))
for col, a in zip(gcols, arts):
    lst = TG["per_article"][a.id]
    with col, st.container(border=True):
        st.markdown(f"### {a.source}")
        for kind, title in (("negative", "🔴 Negative toward"), ("positive", "🟢 Positive toward")):
            items = [x for x in lst if x["label"] == kind][:2]
            st.markdown(f"**{title}**")
            if not items:
                st.caption("Nothing clear.")
            for x in items:
                st.markdown(f"**{x['target']}** · {x['polarity']:+.2f} · {x['mentions']} mention(s)")
                st.markdown("> " + highlight_target(x["sentence"], x["seg_start"], x["seg_end"], x["match_start"],
                                                    x["match_end"], kind), unsafe_allow_html=True)
        if R["llm"].get("enabled"):
            por = R["llm"]["per_article"][a.id].get("portrayal", [])[:2]
            if por:
                st.markdown("🟪 **AI assistant's reading**")
                for p_ in por:
                    ok = {"verified": "✅", "approximate": "🟡"}.get(p_.get("quote_check", {}).get("status"), "❌")
                    st.markdown(f"- **{p_.get('entity')}:** {p_.get('portrayal')} {ok}")

# ───────────── 3. numbers that disagree ─────────────
if cc["conflicts"]:
    st.header("Things that don't match")
    st.caption("Same claim, different numbers. Check the original articles.")
    for c in cc["conflicts"]:
        st.warning(f"**{name[c['a']]}:** {c['claim_a']}\n\n**{name[c['b']]}:** {c['claim_b']}")

# ───────────── 5. more ─────────────
st.divider()
st.download_button("⬇ Download full report", build_markdown(R), file_name="news_comparison_report.md")
if st.toggle("Show detailed analysis (for experts)"):
    render_details(R)
