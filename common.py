"""Shared helpers: labels, aspect lexicon, sentence-level aspect sentiment."""
import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABELS = ["negative", "neutral", "positive"]
sia = SentimentIntensityAnalyzer()

# Lexicon-based product aspects (prefix-matched on word boundaries).
ASPECTS = {
    "Battery & charging": r"batter|charg|mah\b|runtime|power bank",
    "Sound quality": r"sound|audio|bass|treble|volume|speaker|noise cancel|microphone|\bmic\b",
    "Price & value": r"price|cheap|expensive|value|worth|money|\bcost|afford|overpriced",
    "Build & durability": r"durab|build quality|sturdy|flimsy|broke|cracked|plastic|stopped working|fell apart",
    "Setup & ease of use": r"easy to (?:use|install|set)|set ?up|install|instructions|user.friendly|intuitive|pairing|plug and play",
    "Connectivity": r"bluetooth|wi-?fi|connect|signal|\busb|hdmi|cable|wireless|disconnect",
    "Screen & display": r"screen|display|resolution|brightness|picture|monitor|\b4k|touch",
    "Fit & comfort": r"comfort|\bfit|ear ?buds?|ear cups|tight|heavy|lightweight|ergonomic",
    "Performance & speed": r"\bfast|\bslow|speed|\blag|perform|freez|crash|storage|memory|processor",
    "Shipping & packaging": r"shipping|delivery|arrived|packag|\bbox\b",
    "Customer service & warranty": r"customer (?:service|support)|warranty|refund|\breturn|replace|seller",
    "Camera & video": r"camera|photo|video|\blens|image quality",
}
_RX = {k: re.compile(r"\b(?:%s)" % v, re.I) for k, v in ASPECTS.items()}
_SPLIT = re.compile(r"(?<=[.!?])\s+")


def aspect_hits(text):
    """Return [(aspect, sentence, vader_compound)] for sentences that mention an aspect."""
    out = []
    for s in _SPLIT.split(text):
        if len(s) < 8:
            continue
        hit = [a for a, rx in _RX.items() if rx.search(s)]
        if hit:
            c = sia.polarity_scores(s)["compound"]
            out += [(a, s.strip(), c) for a in hit]
    return out


def confidence(pipe, texts):
    """Max class probability (softmax of margins for models without predict_proba)."""
    X, clf = pipe[:-1].transform(texts), pipe[-1]
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)
    else:
        d = clf.decision_function(X)
        e = np.exp(d - d.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
    return p.max(1)
