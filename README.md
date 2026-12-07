# AI-Powered News Narrative & Bias Analysis System (with Explainable AI)

Compare how different outlets report the same event: tone, loaded language, framing, claims, headlines and entity
portrayal, with the **evidence shown next to every conclusion**. The system never labels a source as truthful, false or
biased; it reports observable language patterns and lets the reader judge.

## Quick start
**Easiest (Windows):** double-click `run.bat`. It sets everything up on the first run, then starts the app and opens your browser. For the smarter AI models use `run.bat full` from a terminal. Mac/Linux: `./run.sh`.

Manual way:
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm                   # NER + parser
streamlit run app.py
```
Click **Load sample articles** then **Analyze articles**. The first run downloads the Hugging Face models (~1 GB total).
Untick *Use transformer models* in the sidebar for a fast offline fallback (lexicon sentiment + TF-IDF similarity).
Optional LLM layer: pick **Groq** (free, default `openai/gpt-oss-20b`; if a model name is rejected the app picks one your key can use), Gemini or OpenAI in the sidebar under Advanced and paste a key (or set `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY`). Free Groq key: console.groq.com/keys. **Easiest:** open the `.env` file in Notepad, paste the key after `GROQ_API_KEY=`, save, restart the app. The app reads it automatically, so you never type it in the browser.
Run tests: `pytest -q` (offline, no downloads).

## The three evidence layers (core XAI design)
| Layer | What it is | Examples | How it is made checkable |
|---|---|---|---|
| 🟦 Observed text | Facts visible in the text | loaded-word matches, numbers, frame keywords, copied sentences | highlighted in the original sentence; lexicons are in `nlp/lexicons.py` |
| 🟧 Model prediction | Output of a trained ML model | sentiment, emotion, semantic similarity | **LIME / SHAP** show which words drove the prediction |
| 🟪 LLM interpretation | Groq/Gemini/OpenAI reasoning | framing, claim comparison, overall summary | every `evidence_quote` is verified against the article (✅ / 🟡 / ❌) |

LIME and SHAP explain a *trained classifier*, so they are applied to the sentiment model, not to LLM text.
The LLM layer is made transparent a different way: quotes must be verbatim and are checked programmatically.

## Pipeline
```
URL / pasted text → extraction (requests + BeautifulSoup) → sentence split (spaCy)
   ├─ sentiment + emotion (HF Transformers)      → LIME / SHAP explanations
   ├─ loaded-language lexicon matcher            → highlighted spans
   ├─ frame profile (6 generic news frames)      → keyword evidence
   ├─ embeddings (Sentence-Transformers)         → article similarity, shared / unique sentences
   ├─ claim extraction + cross-article matching  → shared claims, numeric / negation discrepancies
   ├─ headline vs body analysis                  → tone gap, unsupported names/numbers, clickbait cues
   ├─ NER portrayal (spaCy)                      → per-entity tone, roles, nearby loaded words
   └─ LLM (optional) → per-article analysis + comparison → quote verification
                         ↓
                Streamlit dashboard + Markdown / JSON report
```

## Project layout
```
app.py                  Simple Streamlit UI (summary, side-by-side cards)
detail_view.py          Expert view with all 10 analysis tabs (toggle in the app)
nlp/extraction.py       URL / text → Article
nlp/preprocess.py       spaCy loading, sentence splitting
nlp/lexicons.py         sentiment, emotion, loaded-language and frame lexicons
nlp/sentiment.py        SentimentAnalyzer + EmotionAnalyzer (transformer or lexicon fallback)
nlp/loaded_language.py  loaded-language detection
nlp/framing.py          frame profiles
nlp/similarity.py       embeddings, coverage, unique sentences, alignments
nlp/claims.py           claim extraction and comparison
nlp/headline.py         headline analysis
nlp/targets.py          tone toward each person / topic (what is the article positive or negative TOWARD)
nlp/entities.py         named-entity portrayal
nlp/xai.py              LIME, SHAP, HTML highlighting
nlp/llm.py              Groq / Gemini / OpenAI client, prompts, quote verification
nlp/pipeline.py         orchestration (Config, ModelHub, run_analysis)
nlp/report.py           Markdown report
nlp/samples.py          3 fictional sample articles
tests/                  offline smoke tests
```

## Requirement coverage
| Required feature | Where |
|---|---|
| Article extraction (URL / text) | `extraction.py`, input tabs |
| News comparison | Overview tab, `similarity.py` |
| Sentiment analysis | Sentiment & tone tab |
| Narrative and framing analysis | Framing tab (`framing.py` + LLM) |
| Loaded language detection | Loaded language tab |
| Claim extraction and comparison | Claims tab |
| Headline analysis | Headlines tab |
| Named entity analysis | Entities tab |
| XAI (highlights, LIME/SHAP, evidence, layer separation) | XAI evidence tab + labels everywhere |
| Comparative report | Report tab (download .md / .json) |

## Known limitations (state these in your viva)
- Lexicons are finite; they miss new slang, sarcasm and domain terms. Add words in `lexicons.py`.
- Sentiment models misread quoted speech (a quoted critic makes a sentence negative, not the outlet).
- Claim discrepancy flags are heuristic (number or negation mismatch) and need human checking.
- Scraping is best-effort; paywalled or JS-heavy sites fail, so paste the text instead.
- Frame lexicons follow generic news-frame research (Semetko & Valkenburg style) and are not domain-tuned.
- LLM output can be wrong even when its quotes verify; it is shown separately for that reason.
- Sample articles are fictional so that no real outlet is characterised.

## Likely viva questions
1. **Why not just ask an LLM to detect bias?** Opaque and unverifiable. This design separates observed text, model output and LLM output.
2. **What do LIME and SHAP do here?** They perturb a sentence and measure how the sentiment classifier's probability changes, giving a weight per word. Applied only to the classifier.
3. **How do you stop the LLM hallucinating evidence?** Quotes must be verbatim; `verify_quote` checks them against the article text.
4. **How do you find differing emphasis?** Sentence embeddings: a sentence with no close match in any other article is unique coverage.
5. **Why no "bias score" per outlet?** One event is not enough evidence, and the brief forbids verdicts; we report patterns and uncertainty.
6. **Fallbacks?** Missing models degrade to lexicon sentiment, TF-IDF similarity and regex entities, and the UI says so.
