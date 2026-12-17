import html, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from common import LABELS, aspect_hits, confidence, sia

st.set_page_config(page_title="Product Intelligence", page_icon="🔍", layout="wide")
A = Path("artifacts")
COL = {"negative": "#e5484d", "neutral": "#f5a524", "positive": "#30a46c"}
FILL = {"negative": "rgba(229,72,77,.55)", "neutral": "rgba(245,165,36,.45)", "positive": "rgba(48,164,108,.55)"}
ICON = {"negative": "😠", "neutral": "😐", "positive": "😊"}

st.markdown("""<style>
.stApp{background:#0e1830;color:#e8ecf6}[data-testid="stHeader"]{background:transparent}
.block-container{padding:1.4rem 2rem 2rem;max-width:1600px}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#112046 0%,#0b1530 100%);border-right:1px solid #1f2d57;width:275px!important}
[data-testid="stSidebarHeader"]{padding:8px 12px 0}[data-testid="stSidebarUserContent"]{padding:0 16px 16px}
.sb-brand{display:flex;align-items:center;gap:12px;padding:4px 4px 18px;border-bottom:1px solid #1f2d57;margin-bottom:18px}
.sb-logo{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,#2f6bff,#7c5cff);display:flex;align-items:center;justify-content:center;font-size:21px;box-shadow:0 6px 18px rgba(47,107,255,.45);flex:none}
.sb-name{font-weight:700;font-size:16px;line-height:1.2}.sb-tag{font-size:12px;color:#8fa0c9}
.sb-sec{font-size:11px;letter-spacing:1.4px;color:#6f81ad;font-weight:700;margin:20px 4px 8px}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]{padding:11px 14px;border-radius:12px;width:100%;margin:0 0 4px;cursor:pointer;color:#a9b8de;transition:all .15s}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]>div>div:first-child{display:none}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p{color:inherit;margin:0;font-size:15px;font-weight:500}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover{background:#1a2a58;color:#fff;transform:translateX(3px)}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]{background:linear-gradient(135deg,#2f6bff,#4d8bff);color:#fff;box-shadow:0 6px 16px rgba(47,107,255,.38);transform:none}
.sb-card{background:#16244a;border:1px solid #22305a;border-radius:14px;padding:12px 14px;font-size:13px;color:#a9b8de}
.sb-card b{color:#fff}.sb-row{display:flex;justify-content:space-between;margin:6px 0}
.dot{width:8px;height:8px;border-radius:50%;background:#30a46c;display:inline-block;margin-right:7px;box-shadow:0 0 8px #30a46c}
[data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid #22305a;border-radius:12px;background:#16244a}
[class*="st-key-card"]{background:#16244a;border:1px solid #22305a;border-radius:16px;padding:18px 20px}
.ttl{font-size:30px;font-weight:700;margin:0;padding:0}.sub{color:#8fa0c9;font-size:14px;margin-bottom:6px}
.kpi span{display:block;color:#8fa0c9;font-size:13px}.kpi b{font-size:30px}
.kw{background:#fff;color:#14203f;border-radius:16px;padding:18px 22px}
.kw h4{margin:0 0 8px;color:#14203f;font-size:20px}
.kwr{display:flex;justify-content:space-between;padding:10px 0;border-bottom:1px solid #e8ecf4;font-size:15px}
.kwr i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:10px}
.rv{display:flex;gap:12px;background:#fff;color:#14203f;border-radius:14px;padding:13px 15px;margin-bottom:11px}
.av{width:38px;height:38px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:18px;flex:none}
.rb p{margin:4px 0;font-size:14.5px;line-height:1.4;color:#14203f}
.stars{color:#f5a524;letter-spacing:2px;font-size:14px}
.pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;margin-left:6px}
.flag{font-size:11px;background:#fff3d6;color:#9a6700;padding:2px 8px;border-radius:99px;margin-left:6px;font-weight:600}
.meta{color:#7b88a8;font-size:12px}.chip{display:inline-block;padding:3px 10px;border-radius:99px;margin:3px 4px 0 0;font-size:12.5px;font-weight:600}
button[kind="primary"]{background:#2f6bff!important;border:0!important;border-radius:10px!important}
</style>""", unsafe_allow_html=True)

if not (A / "metrics.json").exists():
    st.error("No results found. Run `python pipeline.py` first, then reload this page.")
    st.stop()


@st.cache_data
def J(n): return json.loads((A / n).read_text())
@st.cache_data
def C(n): return pd.read_csv(A / n)
@st.cache_resource
def model(): return joblib.load(A / "model.joblib")


eda, svt, M = J("eda.json"), J("stars_vs_text.json"), J("metrics.json")
rev, asp, terms, ex = C("reviews_sample.csv.gz"), C("aspects.csv"), C("top_terms.csv"), C("aspect_examples.csv")
best = next(m for m in M["models"] if m["model"] == M["best"])


# ---------- helpers ----------
def card(key): return st.container(key=f"card_{key}")
def style(f, h=320):
    f.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c9d3ee"), height=h,
                    margin=dict(l=10, r=10, t=36, b=10), legend=dict(orientation="h", y=-.22))
    f.update_xaxes(gridcolor="#243462", zeroline=False); f.update_yaxes(gridcolor="#243462", zeroline=False)
    return f
def show(f, h=320): st.plotly_chart(style(f, h))
def kpi(label, value): return f"<div class='kpi'><span>{label}</span><b>{value}</b></div>"
def stars(n): return "★" * int(n) + "☆" * (5 - int(n))

def review_html(r):
    col, txt = COL[r.vader_label], html.escape(r.full_text[:170]) + ("…" if len(r.full_text) > 170 else "")
    flag = "<span class='flag'>stars ≠ text</span>" if r.label != r.vader_label else ""
    yr = f" · {int(r.year)}" if pd.notna(r.year) else ""
    return (f"<div class='rv'><div class='av' style='background:{col}33'>{ICON[r.vader_label]}</div><div class='rb'>"
            f"<div><b>Customer review</b><span class='pill' style='background:{col}22;color:{col}'>{r.vader_label.title()}</span>{flag}</div>"
            f"<div class='stars'>{stars(r.rating)}</div><p>{txt}</p><div class='meta'>Text score {r.vader:+.2f}{yr}</div></div></div>")

def feed(d, n, key, only_mismatch=False):
    c1, c2 = st.columns([4, 1])
    sel = c1.segmented_control("Text sentiment", ["All", "Pos", "Neu", "Neg"], default="All", key=key + "f", label_visibility="collapsed")
    if c2.button("🔄", key=key + "s", help="Shuffle reviews"):
        st.session_state.seed = st.session_state.get("seed", 1) + 1
    q = st.session_state.get("q", "").strip().lower()
    if q: d = d[d.full_text.str.lower().str.contains(q, regex=False)]
    if sel and sel != "All": d = d[d.vader_label == {"Pos": "positive", "Neu": "neutral", "Neg": "negative"}[sel]]
    if only_mismatch: d = d[d.label != d.vader_label]
    if d.empty:
        st.info("No reviews match these filters."); return
    d = d.sample(min(n, len(d)), random_state=st.session_state.get("seed", 1))
    st.markdown("".join(review_html(r) for r in d.itertuples()), unsafe_allow_html=True)

def analyze_box(key):
    txt = st.text_area("Review", placeholder="Paste a review to analyse…", height=90, key=key + "t", label_visibility="collapsed")
    if st.button("Analyze Sentiment", type="primary", key=key + "b") and txt.strip():
        pipe = model(); lab = pipe.predict([txt])[0]; conf = confidence(pipe, [txt])[0]; v = sia.polarity_scores(txt)["compound"]
        st.markdown(f"<span class='pill' style='background:{COL[lab]};color:#fff;font-size:14px;padding:4px 12px;margin:0'>{lab.title()}</span> "
                    f"&nbsp;confidence <b>{conf:.0%}</b> · text score <b>{v:+.2f}</b>", unsafe_allow_html=True)
        chips = "".join(f"<span class='chip' style='background:{COL['positive' if c > .05 else 'negative' if c < -.05 else 'neutral']}33'>"
                        f"{html.escape(a)} {c:+.1f}</span>" for a, s, c in aspect_hits(txt))
        st.markdown(chips or "<span class='meta'>No product aspects detected.</span>", unsafe_allow_html=True)

def kw_html():
    col = lambda m: COL["positive"] if m > .05 else COL["negative"] if m < -.05 else COL["neutral"]
    rows = "".join(f"<div class='kwr'><span><i style='background:{col(r.mean_sentiment)}'></i>{html.escape(r.aspect)}</span><b>{int(r.mentions):,}</b></div>"
                   for r in asp.sort_values("mentions", ascending=False).head(6).itertuples())
    return f"<div class='kw'><h4>Top Keywords</h4>{rows}</div>"

def area(d):
    edges = np.linspace(-1, 1, 61); x = (edges[:-1] + edges[1:]) / 2; ker = np.array([1, 2, 3, 2, 1]) / 9
    f = go.Figure()
    for l in LABELS:
        y = np.convolve(np.histogram(d[d.label == l].vader, bins=edges)[0], ker, mode="same")
        f.add_trace(go.Scatter(x=x, y=y, name=l.title(), mode="lines", fill="tozeroy", fillcolor=FILL[l], line=dict(color=COL[l], width=2, shape="spline")))
    f.update_xaxes(title="Text sentiment score (−1 negative → +1 positive)"); f.update_yaxes(title="Reviews")
    return f

def donut(d):
    c = d.label.value_counts().reindex(LABELS, fill_value=0)
    f = go.Figure(go.Pie(labels=[l.title() for l in LABELS], values=c.values, hole=.72, sort=False, textinfo="none", marker_colors=[COL[l] for l in LABELS]))
    f.add_annotation(text=f"<b>{c['positive'] / max(c.sum(), 1):.0%}</b><br><span style='font-size:12px'>positive</span>", showarrow=False, font=dict(size=30, color="#fff"))
    return f


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("<div class='sb-brand'><div class='sb-logo'>🔍</div><div><div class='sb-name'>Product Intelligence</div>"
                "<div class='sb-tag'>Review analytics</div></div></div><div class='sb-sec' style='margin-top:0'>MENU</div>", unsafe_allow_html=True)
    page = st.radio("Navigate", ["🏠  Dashboard", "💬  Reviews", "📈  Analytics", "🤖  Models", "❓  Help"], label_visibility="collapsed").split()[-1]
    st.markdown("<div class='sb-sec'>WORKSPACE</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='sb-card'><div class='sb-row'><span>Dataset</span><b>{'Demo data' if eda.get('demo') else 'Electronics'}</b></div>"
                f"<div class='sb-row'><span>Reviews</span><b>{eda['n']:,}</b></div>"
                f"<div class='sb-row'><span>Best model</span><b>{M['best'].replace('Logistic Regression', 'Log. Reg.')}</b></div>"
                f"<div class='sb-row'><span>Macro-F1</span><b>{best['macro_f1']:.2f}</b></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='sb-sec'>PREFERENCES</div>", unsafe_allow_html=True)
    with st.expander("⚙️  Settings"):
        lo, hi = st.slider("Star ratings", 1, 5, (1, 5))
    st.markdown("<div class='sb-sec'>STATUS</div><div class='sb-card'><span class='dot'></span><b>Pipeline ready</b>"
                "<div style='font-size:12px;color:#6f81ad;margin-top:4px'>Amazon Reviews 2023 · UCSD McAuley Lab</div></div>", unsafe_allow_html=True)
d = rev[rev.rating.between(lo, hi)]

# ---------- header ----------
TITLES = {"Dashboard": ("Product Intelligence", "What customers actually think"), "Reviews": ("Reviews Feed", "Browse, filter and analyse reviews"),
          "Analytics": ("Analytics", "Do stars match words? What do people complain about?"), "Models": ("Models", "Can machine learning read sentiment?"),
          "Help": ("Help", "How to read this dashboard")}
h1, h2 = st.columns([3, 1.3])
h1.markdown(f"<div class='ttl'>{TITLES[page][0]}</div><div class='sub'>{TITLES[page][1]}</div>", unsafe_allow_html=True)
h2.text_input("Search", key="q", placeholder="🔎  Search review text", label_visibility="collapsed")
if eda.get("demo"):
    st.warning("Demo mode: synthetic data. Run the pipeline on the real dataset for real findings.")

# ---------- pages ----------
if page == "Dashboard":
    left, right = st.columns([2.1, 1], gap="large")
    with left:
        with card("sent"):
            st.markdown("#### Sentiment Analysis")
            k = st.columns(4)
            k[0].markdown(kpi("Average rating", f"{d.rating.mean():.2f} ★"), unsafe_allow_html=True)
            k[1].markdown(kpi("Total reviews", f"{len(d):,}"), unsafe_allow_html=True)
            k[2].markdown(kpi("Positive text", f"{(d.vader_label == 'positive').mean():.0%}"), unsafe_allow_html=True)
            k[3].markdown(kpi("Model macro-F1", f"{best['macro_f1']:.2f}"), unsafe_allow_html=True)
            show(area(d), 330)
        b1, b2 = st.columns([1, 1.1], gap="large")
        with b1, card("mix"):
            st.markdown("#### Sentiment Mix"); show(donut(d), 290)
        b2.markdown(kw_html(), unsafe_allow_html=True)
    with right:
        feed(d, 5, "dash")
        with card("an"):
            st.markdown("#### Analyze a review"); analyze_box("dash")

elif page == "Reviews":
    left, right = st.columns([2, 1], gap="large")
    with left:
        mm = st.toggle("Only reviews where the stars disagree with the text")
        feed(d, 10, "rev", mm)
    with right, card("an2"):
        st.markdown("#### Analyze Sentiment"); analyze_box("rev")

elif page == "Analytics":
    t1, t2, t3 = st.tabs(["⭐ Stars vs text", "🧩 Complaints & strengths", "📊 Data"])
    with t1:
        a, b, c = st.columns(3)
        a.metric("Stars-label vs text-label agreement", f"{svt['label_agreement']:.0%}")
        b.metric("Spearman (stars vs text score)", f"{svt['spearman']:.2f}")
        c.metric("Clear contradictions", f"{svt['mismatch_share']:.1%}", help="4–5★ with clearly negative text, or 1–2★ with clearly positive text")
        st.info(f"Stars and text sentiment are {'strongly' if svt['spearman'] > .6 else 'moderately' if svt['spearman'] > .4 else 'weakly'} related "
                f"(ρ = {svt['spearman']:.2f}). About {svt['mismatch_share']:.1%} of reviews clearly contradict their own star rating.")
        c1, c2 = st.columns(2)
        ct = pd.crosstab(d.rating, d.vader_label, normalize="index").reindex(columns=LABELS, fill_value=0) * 100
        with c1, card("s1"):
            show(px.imshow(ct, text_auto=".0f", color_continuous_scale="Blues", aspect="auto", title="What each star level's text says (%)",
                           labels=dict(x="Text sentiment", y="Stars", color="%")), 340)
        with c2, card("s2"):
            show(px.violin(d.sample(min(6000, len(d)), random_state=1), x="rating", y="vader", box=True, title="Text score by stars"), 340)
        st.markdown("##### Examples where stars and words disagree"); st.dataframe(C("mismatch.csv").head(50), hide_index=True)
    with t2:
        asp["neg_m"], asp["pos_m"] = (asp.mentions * asp.pct_neg).round(), (asp.mentions * asp.pct_pos).round()
        a = asp.sort_values("mentions")
        c1, c2 = st.columns(2)
        with c1, card("c1"):
            show(px.bar(a, x="mentions", y="aspect", orientation="h", color="mean_sentiment", color_continuous_scale="RdYlGn", range_color=[-.5, .5],
                        title="Most discussed aspects (colour = sentiment)"), 420)
        with c2, card("c2"):
            f = go.Figure([go.Bar(y=a.aspect, x=-a.pct_neg * 100, orientation="h", name="Negative", marker_color=COL["negative"]),
                           go.Bar(y=a.aspect, x=a.pct_pos * 100, orientation="h", name="Positive", marker_color=COL["positive"])])
            f.update_layout(barmode="relative", title="Negative vs positive mentions (%)"); show(f, 420)
        c1, c2 = st.columns(2)
        c1.markdown("##### Top complaint areas"); c1.dataframe(asp.nlargest(5, "neg_m")[["aspect", "neg_m", "pct_neg"]], hide_index=True)
        c2.markdown("##### Most appreciated areas"); c2.dataframe(asp.nlargest(5, "pos_m")[["aspect", "pos_m", "pct_pos"]], hide_index=True)
        c1, c2 = st.columns(2)
        for col, side, ttl, key in [(c1, "complaint", "Words that signal complaints", "w1"), (c2, "praise", "Words that signal praise", "w2")]:
            t = terms[terms.side == side].assign(strength=lambda x: x.z.abs()).sort_values("strength")
            with col, card(key):
                show(px.bar(t, x="strength", y="term", orientation="h", title=ttl, color_discrete_sequence=[COL["negative" if side == "complaint" else "positive"]]), 480)
        pick = st.selectbox("Read the evidence for an aspect", sorted(asp.aspect)); e = ex[ex.aspect == pick]
        c1, c2 = st.columns(2)
        c1.markdown("**Most negative sentences**"); [c1.write("• " + s) for s in e[e.kind == "negative"].sentence.head(6)]
        c2.markdown("**Most positive sentences**"); [c2.write("• " + s) for s in e[e.kind == "positive"].sentence.head(6)]
    with t3:
        c1, c2 = st.columns(2)
        with c1, card("d1"):
            show(px.histogram(d, x="rating", color="label", color_discrete_map=COL, title="Star-rating distribution"))
        with c2, card("d2"):
            show(px.bar(d.groupby("rating").n_words.mean().reset_index(), x="rating", y="n_words", title="Average review length (words)"))
        if d.year.notna().any():
            with c1, card("d3"):
                show(px.bar(d.groupby("year").size().reset_index(name="reviews"), x="year", y="reviews", title="Reviews per year"))
        c2.markdown("##### Cleaning log"); c2.dataframe(pd.Series(eda["cleaning"], name="rows").to_frame())

elif page == "Models":
    mt = pd.DataFrame(M["models"]).round(3)
    st.dataframe(mt, hide_index=True)
    c1, c2 = st.columns(2)
    with c1, card("m1"):
        show(px.bar(mt.sort_values("macro_f1"), x="macro_f1", y="model", orientation="h", title="Macro-F1 on held-out 20%"), 340)
    pc = mt.melt(id_vars="model", value_vars=[f"f1_{l}" for l in LABELS], var_name="class", value_name="F1").assign(**{"class": lambda x: x["class"].str[3:]})
    with c2, card("m2"):
        show(px.bar(pc, x="model", y="F1", color="class", barmode="group", color_discrete_map=COL, title="F1 per class"), 340)
    c1, c2 = st.columns([1, 1.2])
    with c1, card("m3"):
        show(px.imshow(pd.DataFrame(M["confusion"]["matrix"], index=LABELS, columns=LABELS), text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="True (stars)"), title=f"Confusion matrix – {M['best']}"), 360)
    with c2:
        a, b, c = st.columns(3)
        a.metric("Error rate", f"{M['error_rate']:.1%}"); b.metric("Confident mistakes", M["high_conf_errors"])
        c.metric("Mistakes where text sides with model", f"{M['errors_where_vader_agrees_with_model']:.0%}", help="High values suggest the star label is wrong, not the model.")
        err = C("errors.csv"); tl = st.multiselect("True label", LABELS, LABELS); pl = st.multiselect("Model predicted", LABELS, LABELS)
        st.dataframe(err[err.label.isin(tl) & err.pred.isin(pl)], hide_index=True, height=220)

else:
    st.markdown("""
**Dashboard** – headline numbers, the sentiment curve (how positive or negative the *words* are), the star-based sentiment mix, the most discussed aspects and a live review feed.

**Reviews** – browse and filter reviews. A yellow *stars ≠ text* tag marks reviews whose star rating disagrees with what they say. Use the box on the right to analyse any review you paste.

**Analytics** – answers the research questions: do stars match words, what do customers complain about, which features do they praise.

**Models** – compares the machine-learning models on reviews they never saw and shows where they go wrong.

**Settings** (sidebar) – limit all views to a range of star ratings. The search box in the header filters the review feed.
""")
