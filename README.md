# 🔍 Product Intelligence System
AI system that reads thousands of Amazon Electronics reviews (Amazon Reviews 2023, UCSD McAuley Lab) and reports what customers really think.

## Run it
```bash
pip install -r requirements.txt
python pipeline.py            # streams the real data, samples 30,000 reviews, trains models (~5-10 min)
streamlit run app.py          # opens the dashboard (dark, sidebar navigation, review feed)
```
Options: `--n 30000`, `--pool 200000` (leading lines to sample from), `--file Electronics.jsonl.gz` (use a downloaded copy), `--demo` (synthetic smoke test only).

## What each step does
| Step | Where | Method |
|---|---|---|
| 1 Investigate | `pipeline.py: clean/eda`, Data tab | rating, length, year distributions, missing values |
| 2 Preprocess | `clean()` | merge title+text, strip HTML, drop empty/<3-word/duplicate reviews. Stop-words and negations are kept for the models |
| 3 Sentiment | `clean()`, `add_vader()` | star labels: 1-2 negative, 3 neutral, 4-5 positive; independent text sentiment via VADER |
| 4 NLP | `aspects()`, `top_terms()` | sentence-level aspect sentiment (12 aspects) + log-odds terms for complaints vs praise |
| 5 ML | `train_eval()` | TF-IDF (1-2 grams) with Logistic Regression, Linear SVM, Complement NB; baselines: majority class and VADER |
| 6 Evaluate | `train_eval()`, Models and Mistakes tabs | stratified 80/20 split, macro-F1, per-class F1, confusion matrix, confident-error review |
| 7 Visualise | `app.py` | interactive Streamlit + Plotly dashboard, live review analyser |

## Research questions -> where to look
1. **Do stars match words?** Stars vs text tab (agreement, Spearman, contradictions).
2. **Common complaints?** Complaints & strengths tab (aspect negatives, complaint words, example sentences).
3. **Most appreciated features?** Same tab, positive side.
4. **Can ML predict sentiment on unseen reviews?** Models and Mistakes tabs.

## Deploy online (Streamlit Community Cloud, free)
1. Run the pipeline locally so the `artifacts/` folder exists (about 10 MB; keep it in the repo).
2. Push this folder to a GitHub repo.
3. At share.streamlit.io choose "New app", select the repo and set the main file to `app.py`.
4. Pin the scikit-learn version used to train, so the saved model loads: add `scikit-learn==1.9.1` to `requirements.txt` (or use the version printed by `pip show scikit-learn` on your machine).

## Honest limitations
- Sampling takes 30,000 from the first 200,000 lines of the file, so it is not a perfectly uniform sample of all Electronics reviews. Raise `--pool` for wider coverage.
- Labels come from stars, which are noisy (that is research question 1). The 3-star "neutral" class will be the hardest.
- Aspects use a keyword lexicon, so they miss synonyms and can mis-assign mixed sentences. VADER is built for short informal text and misses sarcasm.
- Natural next step: fine-tune a transformer (for example DistilBERT) and compare it with the TF-IDF models.
