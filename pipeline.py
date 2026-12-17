"""Product Intelligence System: investigate -> clean -> label -> NLP -> models -> evaluate.
Usage:  python pipeline.py                 # downloads real Amazon Reviews 2023 (Electronics)
        python pipeline.py --file Electronics.jsonl.gz
        python pipeline.py --demo          # synthetic smoke test only (results are meaningless)
"""
import argparse, gzip, io, itertools, json, random, re, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, requests
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from common import LABELS, aspect_hits, confidence, sia

OUT = Path("artifacts")
URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz"
KEEP = ["rating", "title", "text", "parent_asin", "user_id", "timestamp", "helpful_vote", "verified_purchase"]


# ---------- 1. data loading ----------
def load_reviews(n, pool, file, seed):
    def read(fh):
        rows = []
        for line in itertools.islice(fh, pool):
            d = json.loads(line)
            rows.append({k: d.get(k) for k in KEEP})
        return rows
    if file:
        op = gzip.open if str(file).endswith(".gz") else open
        with op(file, "rt", encoding="utf-8") as fh:
            rows = read(fh)
    else:
        print(f"Streaming first {pool:,} reviews from McAuley Lab ...")
        with requests.get(URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with gzip.GzipFile(fileobj=r.raw) as gz:
                rows = read(io.TextIOWrapper(gz, encoding="utf-8"))
    df = pd.DataFrame(rows)
    return df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)


def demo(n, seed):
    rng = random.Random(seed)
    POS = ["Battery life is great and charging is fast.", "Sound quality is excellent with deep bass.", "Great value for the price.",
           "Very easy to set up and use.", "Sturdy build, feels durable.", "The screen is bright and sharp.", "Comfortable fit, I love it."]
    NEG = ["Battery died after two days.", "Terrible sound, very tinny.", "Overpriced for what you get.",
           "Setup was confusing and the instructions are useless.", "Feels flimsy and it broke in a week.",
           "The screen is dim and blurry.", "Bluetooth keeps disconnecting.", "Customer service never replied."]
    NEU = ["It works as described.", "Does the job, nothing special.", "Average product."]
    rows = []
    for i in range(n):
        r = rng.choices([1, 2, 3, 4, 5], [.08, .05, .08, .2, .59])[0]
        pool = POS if r >= 4 else NEG if r <= 2 else NEU + POS[:2] + NEG[:2]
        txt = " ".join(rng.sample(pool, rng.randint(1, 3)))
        if rng.random() < .08:
            txt += " " + rng.choice(POS if r <= 2 else NEG)
        rows.append(dict(rating=float(r), title=rng.choice(["Good", "Bad", "OK", ""]), text=txt, parent_asin=f"B{i%300:05d}",
                         user_id=f"U{i}", timestamp=rng.randint(1420000000000, 1690000000000), helpful_vote=rng.randint(0, 5), verified_purchase=True))
    return pd.DataFrame(rows)


# ---------- 2. preprocessing ----------
def clean(raw):
    log = {"raw_rows": len(raw), "missing_text": int((raw.text.fillna("").str.strip() == "").sum()),
           "missing_title": int((raw.title.fillna("").str.strip() == "").sum())}
    df = raw.copy()
    df["full_text"] = (df.title.fillna("") + ". " + df.text.fillna("")).str.replace(r"<[^>]+>", " ", regex=True)
    df["full_text"] = df.full_text.str.replace(r"\s+", " ", regex=True).str.strip(" .")
    df = df[df.rating.between(1, 5) & df.rating.notna()]
    df["n_words"] = df.full_text.str.split().str.len()
    log["too_short(<3 words)"] = int((df.n_words < 3).sum())
    df = df[df.n_words >= 3]
    before = len(df)
    df = df.drop_duplicates("full_text").reset_index(drop=True)
    log["duplicates_removed"] = before - len(df)
    log["clean_rows"] = len(df)
    df["rating"] = df.rating.astype(int)
    df["label"] = np.select([df.rating <= 2, df.rating == 3], ["negative", "neutral"], "positive")
    df["year"] = pd.to_datetime(df.timestamp, unit="ms", errors="coerce").dt.year
    return df, log


def add_vader(df):
    df["vader"] = df.full_text.map(lambda t: sia.polarity_scores(t[:3000])["compound"])
    df["vader_label"] = np.select([df.vader >= .05, df.vader <= -.05], ["positive", "negative"], "neutral")
    return df


# ---------- 3/4. stars vs text, aspects, terms ----------
def stars_vs_text(df):
    ct = pd.crosstab(df.rating, df.vader_label, normalize="index").reindex(columns=LABELS, fill_value=0)
    mism = df[((df.rating >= 4) & (df.vader <= -.3)) | ((df.rating <= 2) & (df.vader >= .3))]
    mism[["rating", "vader", "full_text"]].head(500).to_csv(OUT / "mismatch.csv", index=False)
    return {"label_agreement": float((df.label == df.vader_label).mean()),
            "spearman": float(df.rating.corr(df.vader, method="spearman")),
            "mismatch_rows": len(mism), "mismatch_share": len(mism) / len(df),
            "crosstab": {str(k): {c: float(v) for c, v in r.items()} for k, r in ct.iterrows()}}


def aspects(df):
    rows = [(i, a, s, c) for i, t in df.full_text.items() for a, s, c in aspect_hits(t)]
    h = pd.DataFrame(rows, columns=["review", "aspect", "sentence", "compound"])
    g = h.groupby("aspect").agg(mentions=("review", "size"), reviews=("review", "nunique"), mean_sentiment=("compound", "mean"),
                                pct_neg=("compound", lambda x: (x <= -.05).mean()), pct_pos=("compound", lambda x: (x >= .05).mean())).reset_index()
    g.round(4).to_csv(OUT / "aspects.csv", index=False)
    ex = h[h.sentence.str.len().between(40, 300)]
    parts = []
    for a, d in ex.groupby("aspect"):
        parts += [d.nsmallest(15, "compound").assign(kind="negative"), d.nlargest(15, "compound").assign(kind="positive")]
    pd.concat(parts)[["aspect", "kind", "compound", "sentence"]].to_csv(OUT / "aspect_examples.csv", index=False)


def top_terms(df, k=25):
    cv = CountVectorizer(ngram_range=(1, 2), stop_words="english", min_df=10, binary=True)
    X = cv.fit_transform(df.full_text)
    neg, pos = (df.label == "negative").values, (df.label == "positive").values
    cn, cp = np.asarray(X[neg].sum(0)).ravel(), np.asarray(X[pos].sum(0)).ravel()
    a = .5  # smoothed log-odds ratio z-score (Monroe et al.)
    z = (np.log((cn + a) / (neg.sum() - cn + a)) - np.log((cp + a) / (pos.sum() - cp + a))) / np.sqrt(1 / (cn + a) + 1 / (cp + a))
    t = pd.DataFrame({"term": cv.get_feature_names_out(), "z": z, "neg_docs": cn, "pos_docs": cp})
    comp = t[t.neg_docs >= 10].nlargest(k, "z").assign(side="complaint")
    praise = t[t.pos_docs >= 10].nsmallest(k, "z").assign(side="praise")
    pd.concat([comp, praise]).round(3).to_csv(OUT / "top_terms.csv", index=False)


# ---------- 5/6. models + evaluation ----------
def score(y, p):
    f = f1_score(y, p, labels=LABELS, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=LABELS, average="macro", zero_division=0),
            **{f"f1_{l}": v for l, v in zip(LABELS, f)}}


def train_eval(df, seed):
    tr, te = train_test_split(df, test_size=.2, stratify=df.label, random_state=seed)
    tf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, strip_accents="unicode")
    models = {"Logistic Regression": LogisticRegression(max_iter=1000, C=4, class_weight="balanced"),
              "Linear SVM": LinearSVC(C=.5, class_weight="balanced"),
              "Complement Naive Bayes": ComplementNB(alpha=.3)}
    res, fitted = [], {}
    for name, clf in models.items():
        t0 = time.time()
        pipe = Pipeline([("tfidf", tf()), ("clf", clf)]).fit(tr.full_text, tr.label)
        res.append({"model": name, **score(te.label, pipe.predict(te.full_text)), "seconds": round(time.time() - t0, 1)})
        fitted[name] = pipe
        print(f"  {name}: macro-F1 {res[-1]['macro_f1']:.3f}")
    base = DummyClassifier(strategy="most_frequent").fit(tr.full_text, tr.label)
    res.append({"model": "Baseline: majority class", **score(te.label, base.predict(te.full_text)), "seconds": 0})
    res.append({"model": "Baseline: VADER rules (no training)", **score(te.label, te.vader_label), "seconds": 0})
    best = max(models, key=lambda m: next(r["macro_f1"] for r in res if r["model"] == m))
    pipe = fitted[best]
    te = te.assign(pred=pipe.predict(te.full_text), conf=confidence(pipe, te.full_text))
    cm = pd.crosstab(te.label, te.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
    err = te[te.label != te.pred]
    err.assign(text=err.full_text.str[:500]).sort_values("conf", ascending=False).head(400)[
        ["rating", "label", "pred", "conf", "vader_label", "text"]].round(3).to_csv(OUT / "errors.csv", index=False)
    joblib.dump(pipe, OUT / "model.joblib", compress=3)
    return {"models": res, "best": best, "test_rows": len(te), "confusion": {"labels": LABELS, "matrix": cm.values.tolist()},
            "error_rate": len(err) / len(te), "high_conf_errors": int((err.conf > .8).sum()),
            "errors_where_vader_agrees_with_model": float((err.pred == err.vader_label).mean()) if len(err) else 0.0}


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--pool", type=int, default=200000, help="read this many leading lines, then sample --n")
    ap.add_argument("--file"), ap.add_argument("--demo", action="store_true"), ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    raw = demo(a.n, a.seed) if a.demo else load_reviews(a.n, a.pool, a.file, a.seed)
    print("1/6 investigate + clean"); df, log = clean(raw)
    print("2/6 VADER text sentiment"); df = add_vader(df)
    f = lambda s: {str(k): float(v) for k, v in s.items()}
    eda = {"cleaning": log, "n": len(df), "avg_rating": float(df.rating.mean()), "demo": a.demo,
           "rating_counts": f(df.rating.value_counts().sort_index()), "label_counts": f(df.label.value_counts()),
           "words_by_rating": f(df.groupby("rating").n_words.mean().round(1)),
           "missing_raw": {k: int(v) for k, v in raw.isna().sum().items()}}
    (OUT / "eda.json").write_text(json.dumps(eda, indent=1))
    (OUT / "stars_vs_text.json").write_text(json.dumps(stars_vs_text(df), indent=1))
    print("3/6 aspects"); aspects(df)
    print("4/6 complaint / praise terms"); top_terms(df)
    print("5/6 train + evaluate models"); m = train_eval(df, a.seed)
    (OUT / "metrics.json").write_text(json.dumps(m, indent=1))
    df[["rating", "label", "vader", "vader_label", "year", "n_words", "full_text"]].assign(full_text=df.full_text.str[:1500]).round(4).to_csv(
        OUT / "reviews_sample.csv.gz", index=False)
    print(f"6/6 done. Best model: {m['best']}. Now run: streamlit run app.py")


if __name__ == "__main__":
    main()
