"""
Exoplanet Finder: the demo app (slide 9: ranked candidates + human-checkable evidence).

Run:  python -m streamlit run app.py
"""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)                                   # works from any start folder
sys.path.insert(0, os.path.join(ROOT, "src"))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_utils import FEATURES, load_labelled, prep_X

INK, MUTED, GRID = "#17202e", "#5a6678", "#e4e9f0"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"       # checked for colour-blind readers
DUAL, SLIDE5, BLS = "CNN – dual view", "CNN – slide 5", "BLS SNR (baseline)"
COLOUR = {DUAL: BLUE, SLIDE5: ORANGE, BLS: AQUA}
NAME = {DUAL: "Dual-view CNN", SLIDE5: "Slide-5 CNN", BLS: "BLS baseline"}
MEANING = {"PC": "planet candidate", "AFP": "astrophysical false positive", "NTP": "noise, not a transit"}
SPLITS = {"Test stars": "test", "Validation stars": "val", "Training stars": "train"}

st.set_page_config(page_title="Exoplanet Finder", page_icon=":material/planet:", layout="wide")
st.html("""<style>
.block-container { max-width: 1320px; padding-top: 4.5rem; padding-bottom: 3rem }
h1 { font-size: 2rem !important; letter-spacing: -.015em; text-wrap: balance; padding-bottom: .25rem !important }
h2 { font-size: 1.35rem !important; text-wrap: balance }
h3 { font-size: 1.05rem !important }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { max-width: 72ch }
[data-testid="stMetricValue"] { font-size: 1.35rem }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #5a6678 !important; opacity: 1 }
.st-key-list [data-testid="stElementToolbar"] { display: none }   /* it covered the filter buttons */
::selection { background: #cce3fd }
</style>""")
# name + mark: a planet crossing its star
st.logo("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 196 32" width="196" height="32">
<circle cx="16" cy="16" r="12" fill="#f2a600"/><circle cx="21" cy="18" r="4" fill="#17202e"/>
<text x="38" y="22" font-family="Segoe UI, Source Sans Pro, sans-serif" font-size="18" font-weight="600"
 fill="#17202e">Exoplanet Finder</text></svg>""", size="large")


# ------------------------------------------------------------------ data and models
@st.cache_resource(show_spinner="Loading the trained models. The first start can take up to a minute…")
def models():
    from tensorflow import keras
    return (keras.models.load_model("models/cnn_dual_view.keras"),
            keras.models.load_model("models/cnn_slide5.keras"),
            keras.models.load_model("models/tce_mlp.keras"),
            joblib.load("models/tce_preprocessor.joblib"))


@st.cache_data(show_spinner="Reading the Kepler catalogue…")
def data():
    cat = load_labelled()
    lc = pd.read_csv("data/lc_index.csv").merge(
        cat[["kepid", "tce_plnt_num", "tce_time0bk", "tce_prad"]], on=["kepid", "tce_plnt_num"], how="left")
    # only offer signals whose light-curve file is on this computer
    have = [os.path.exists(f"data/lightcurves/{k}_{n}.npz") for k, n in zip(lc.kepid, lc.tce_plnt_num)]
    with open("screenshots/metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    return lc[have].reset_index(drop=True), cat, metrics


def load_lc(kepid, n):
    return np.load(f"data/lightcurves/{kepid}_{n}.npz")


@st.cache_data(show_spinner="Scoring the light curves…")
def scored(split):
    """Every signal of one split, scored by both CNNs and ranked by the dual-view score."""
    lc, _, metrics = data()
    d = lc[lc.split == split].copy()
    if d.empty:
        return d
    curves = [load_lc(k, n) for k, n in zip(d.kepid, d.tce_plnt_num)]
    g = np.stack([z["global_view"] for z in curves])[..., None]
    l = np.stack([z["local_view"] for z in curves])[..., None]
    dual, slide5, _, _ = models()
    d[DUAL], d[SLIDE5], d[BLS] = dual.predict([g, l], verbose=0)[:, 0], slide5.predict(g, verbose=0)[:, 0], d.bls_snr
    d["flagged"] = d[DUAL] >= metrics["lightcurve"]["threshold"][DUAL]
    d["correct"] = d.flagged == (d.label == 1)
    d = d.sort_values(DUAL, ascending=False).reset_index(drop=True)
    d.insert(0, "rank", d.index + 1)
    return d


# ------------------------------------------------------------------ charts
def style(fig, height, x=None, y=None):
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED, size=13),
                title_font=dict(color=MUTED, size=13), title_standoff=12, automargin=True)
    fig.update_layout(height=height, margin=dict(l=8, r=16, t=28, b=8), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font=dict(color=INK, size=14), hoverlabel=dict(bgcolor="#fff", font_color=INK),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text="", itemsizing="constant"))
    fig.update_xaxes(**axis, title_text=x)
    fig.update_yaxes(**axis, title_text=y)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def folded_chart(z, r):
    """All orbits laid on top of each other, zoomed in on the transit."""
    hours, ppm = z["phase"] * 24, (z["flux"] - 1) * 1e6
    half = min(3 * r.duration, r.period * 12)
    m = np.abs(hours) <= half
    hours, ppm = hours[m], ppm[m]
    edges = np.linspace(-half, half, 42)
    bins = np.digitize(hours, edges) - 1
    mids, med = zip(*[((edges[b] + edges[b + 1]) / 2, np.median(ppm[bins == b]))
                      for b in range(41) if (bins == b).sum() >= 3]) if m.any() else ((), ())
    fig = go.Figure()
    fig.add_scatter(x=hours, y=ppm, mode="markers", name="Each brightness reading",
                    marker=dict(size=3, color="#9aa6b6", opacity=.45), hoverinfo="skip")
    fig.add_scatter(x=mids, y=med, mode="lines", name="Typical brightness (median)", line=dict(color=BLUE, width=3),
                    hovertemplate="%{x:.1f} h from mid-transit<br>%{y:,.0f} ppm<extra></extra>")
    if len(ppm):                                 # a few stray points must not flatten the dip
        lo, hi = np.percentile(ppm, [1, 99])
        lo = min(lo, min(med, default=lo))
        fig.update_yaxes(range=[lo - .1 * (hi - lo), hi + .1 * (hi - lo)])
    return style(fig, 340, "Hours from the middle of the transit", "Brightness change (ppm)")


def series_chart(z, r):
    t, ppm = z["raw_t"], (z["raw_f"] - 1) * 1e6
    fig = go.Figure(go.Scatter(x=t, y=ppm, mode="markers", marker=dict(size=3, color="#7d8a9c"), showlegend=False,
                               hovertemplate="Day %{x:.1f}<br>%{y:,.0f} ppm<extra></extra>"))
    if pd.notna(r.tce_time0bk):
        first = np.ceil((t.min() - r.tce_time0bk) / r.period)
        for when in np.arange(r.tce_time0bk + first * r.period, t.max(), r.period):
            fig.add_vline(x=when, line=dict(color=BLUE, width=1), opacity=.45, layer="below")
    return style(fig, 260, "Time (days, Kepler calendar)", "Brightness change (ppm)")


def view_chart(values, what):
    fig = go.Figure(go.Scatter(y=values, mode="lines", line=dict(color=BLUE, width=2), showlegend=False,
                               hovertemplate="Bin %{x}<br>%{y:.2f}<extra></extra>"))
    return style(fig, 240, what, "Scaled brightness")


# ------------------------------------------------------------------ page 1: candidates
def candidates():
    metrics = data()[2]
    st.title("Which of these signals look like planets?")
    st.markdown("Each row is a repeating dip in a star's brightness, ranked by our CNN. Pick one to see the evidence. "
                "A score helps decide what to check first; it does **not** confirm a planet.")

    a, b, c = st.columns([2, 4, 2], vertical_alignment="bottom")
    split = SPLITS[a.selectbox("Stars", list(SPLITS))]
    hide = c.toggle("Hide NASA's answer", help="Judge the light curve yourself first, then switch this off.")
    options = ["All", "Flagged as planets", "False alarms", "Missed planets"]
    kind = b.segmented_control("Show", options, default="All", disabled=hide, key="kind") or "All"
    d = scored(split)
    if d.empty:
        st.warning("No light curves for these stars are on this computer. "
                   "Run `python src/fetch_lightcurves.py` to download them.")
        return
    if split == "train":
        st.info("The CNN learned from these stars, so its scores here look better than they really are.",
                icon=":material/info:")
    if not hide:
        d = {"All": d, "Flagged as planets": d[d.flagged], "False alarms": d[d.flagged & (d.label == 0)],
             "Missed planets": d[~d.flagged & (d.label == 1)]}[kind].reset_index(drop=True)
        if d.empty:
            st.info("No signals of this kind among these stars.", icon=":material/check:")
            return

    left, right = st.columns([5, 8], gap="large")
    with left.container(key="list"):
        table = pd.DataFrame({"Rank": d["rank"], "Star": d.kepid.astype(str), "Score": d[DUAL]})
        if not hide:
            table["NASA label"] = d.av
        event = st.dataframe(
            table, hide_index=True, height=min(560, 38 + 35 * len(table)), on_select="rerun", selection_mode="single-row",
            selection_default={"selection": {"rows": [0]}},
            key=f"list-{split}-{hide}-{kind}",
            column_config={"Rank": st.column_config.NumberColumn(width=55),
                           "Star": st.column_config.TextColumn("Star (KIC)", width=95),
                           "Score": st.column_config.ProgressColumn("Planet score", format="%.3f",
                                                                    min_value=0, max_value=1)})
        note = f"{len(d)} signals. Tick the box beside a row to open it."
        st.caption(note if hide else note + " PC: planet candidate. AFP: astrophysical false positive, mostly two "
                                            "stars eclipsing each other. NTP: noise.")
    chosen = [i for i in event.selection.rows if i < len(d)]
    with right:
        evidence(d.iloc[chosen[0] if chosen else 0], hide, metrics["lightcurve"]["threshold"])


def evidence(r, hide, limits):
    z = load_lc(r.kepid, r.tce_plnt_num)
    st.header(f"KIC {r.kepid}, signal {r.tce_plnt_num}", anchor=False)
    with st.container(horizontal=True):
        if r.flagged:
            st.badge("Model: planet-like", icon=":material/check_circle:", color="blue")
        else:
            st.badge("Model: likely false alarm", icon=":material/cancel:", color="gray")
        if not hide:
            st.badge(f"NASA: {MEANING[r.av]}", icon=":material/verified:", color="gray")
            if r.correct:
                st.badge("Model agrees", icon=":material/done_all:", color="green")
            else:
                st.badge("Model is wrong here", icon=":material/error:", color="red")

    f = st.columns(4)
    f[0].metric("Orbit", f"{r.period:.2f} days")
    f[1].metric("Dip", f"{r.depth:,.0f} ppm", help="Parts per million: 10,000 ppm means the star looks 1% dimmer.")
    f[2].metric("Dip lasts", f"{r.duration:.1f} h")
    f[3].metric("Size if a planet", f"{r.tce_prad:,.1f} × Earth" if pd.notna(r.tce_prad) else "unknown",
                help="Radius from NASA's transit fit.")

    fold, time, views = st.tabs(["Folded dip", "Light curve", "What the CNN sees"])
    with fold:
        show(folded_chart(z, r), "fold")
        st.caption("Every orbit laid on top of the others. A planet usually gives a flat-bottomed dip; "
                   "a deep V shape often means two stars eclipsing.")
    with time:
        show(series_chart(z, r), "time")
        st.caption("Part of the cleaned recording. Blue lines mark when each dip is expected.")
    with views:
        show(view_chart(z["global_view"], "Whole orbit (201 bins)"), "global")
        show(view_chart(z["local_view"], "Close-up of the dip (61 bins)"), "local")
        st.caption("The dual-view CNN reads both curves. The slide-5 CNN reads only the first.")

    st.subheader("How each method scored it", anchor=False)
    st.dataframe(pd.DataFrame([{"Method": NAME[m], "Score": f"{r[m]:.3f}" if m != BLS else f"{r[m]:.1f}",
                                "Needed to flag": f"{limits[m]:.3f}" if m != BLS else f"{limits[m]:.1f}",
                                "Decision": "Planet-like" if r[m] >= limits[m] else "Likely false alarm"}
                               for m in (DUAL, SLIDE5, BLS)]), hide_index=True)
    st.caption("CNN scores run from 0 to 1. The BLS score is a signal-to-noise ratio. "
               "The cut-offs were chosen on the validation stars.")


# ------------------------------------------------------------------ page 2: catalogue model
FIELDS = [("tce_period", "Orbit (days)", "%.3f"), ("tce_depth", "Dip depth (ppm)", "%.1f"),
          ("tce_duration", "Dip duration (hours)", "%.2f"), ("tce_model_snr", "Signal-to-noise ratio", "%.1f"),
          ("tce_prad", "Planet radius (× Earth)", "%.2f"), ("tce_impact", "Impact parameter (0 = central)", "%.3f"),
          ("tce_steff", "Star temperature (K)", "%.0f"), ("tce_sradius", "Star radius (× Sun)", "%.3f")]


def mlp_score(row):
    _, _, mlp, prep = models()
    # apply the saved training medians / means / scales directly: this is what the scikit-learn objects
    # do, but it also works when Colab and this computer have different scikit-learn versions
    X = prep_X(row)
    X = np.where(np.isnan(X), prep["imputer"].statistics_, X)
    X = ((X - prep["scaler"].mean_) / prep["scaler"].scale_).astype("float32")
    return float(mlp(X, training=False)[0, 0])       # one row: much quicker than predict()


def what_if():
    cat = data()[1]
    st.title("What makes a signal look like a planet?")
    st.markdown("This model reads NASA's measurements instead of the light curve. Start from a real signal, "
                "change a value, and see how the score moves.")
    left, right = st.columns([8, 5], gap="large")
    with left:
        pick = st.selectbox("Start from", cat.index[:3000], index=int(np.argmax(cat.label.values[:3000])),
                            format_func=lambda k: f"KIC {cat.kepid[k]}, signal {cat.tce_plnt_num[k]} "
                                                  f"({MEANING[cat.av_training_set[k]]})")
        original = cat.loc[[pick], FEATURES]
        row = original.copy().astype(float)
        cols = st.columns(2)
        for j, (f, label, fmt) in enumerate(FIELDS):
            real = original[f].iloc[0]
            start = float(real) if pd.notna(real) else 0.0
            value = cols[j % 2].number_input(label, value=start, format=fmt, key=f"{f}-{pick}",
                                             help=None if pd.notna(real) else "Missing in the catalogue.")
            if value != start:                   # untouched missing values stay missing
                row[f] = value
    before, now = mlp_score(original.astype(float)), mlp_score(row)
    with right:
        st.metric("Planet score (0 to 1)", f"{now:.3f}", border=True,
                  delta=f"{now - before:+.3f} from the real signal" if abs(now - before) >= .0005 else None)
        st.progress(now)
        if now >= .5:
            st.badge("Planet-like", icon=":material/check_circle:", color="blue")
        else:
            st.badge("Likely false alarm", icon=":material/cancel:", color="gray")
        st.markdown(f"NASA calls the original signal a **{MEANING[cat.av_training_set[pick]]}**. "
                    "The model flags a planet from 0.5 upwards.")
        st.caption("The model uses 21 values. The 13 not shown here, such as measurement errors, keep their original "
                   "values. The list may include signals the model was trained on.")


# ------------------------------------------------------------------ page 3: results
def results():
    metrics = data()[2]
    lcm, d = pd.DataFrame(metrics["lightcurve"]), scored("test")
    neg = d[d.label == 0]
    alarms = {m: int(lcm.loc[m, "False alarms"]) for m in (BLS, SLIDE5, DUAL)}
    st.title(f"The dual-view CNN cuts false alarms from {alarms[BLS]} to {alarms[DUAL]}")
    st.markdown(f"Tested on {len(d)} signals from stars the models never saw: {int(d.label.sum())} planet candidates "
                f"and {len(neg)} false positives. BLS is the classical method we compare against.")

    a, b = st.columns(2, gap="large")
    with a:
        st.header("False alarms, by cause", anchor=False)
        fig = go.Figure()
        groups = [("AFP", "Eclipsing binaries<br>and similar"), ("NTP", "Noise")]
        for m in (BLS, SLIDE5, DUAL):
            n = [int((neg[neg.av == g][m] >= lcm.loc[m, "threshold"]).sum()) for g, _ in groups]
            fig.add_bar(x=[t for _, t in groups], y=n, name=NAME[m], marker=dict(color=COLOUR[m], cornerradius=4),
                        width=.2, text=n, textposition="outside", cliponaxis=False,
                        hovertemplate=NAME[m] + ": %{y} false alarms<extra></extra>")
        fig.update_layout(barmode="group", bargap=.3)
        style(fig, 360, None, "Signals wrongly flagged").update_xaxes(showgrid=False)
        show(fig, "alarms")
        st.caption(f"Out of {(neg.av == 'AFP').sum()} astrophysical false positives and {(neg.av == 'NTP').sum()} "
                   "noise signals. The noise group is small, so treat it as rough.")
    with b:
        st.header("Ranking quality (ROC-AUC)", anchor=False)
        ci = pd.read_csv("screenshots/bootstrap_ci.csv", index_col=0)
        fig = go.Figure()
        for m in (BLS, SLIDE5, DUAL):
            v, lo, hi = lcm.loc[m, "ROC_AUC"], ci.loc[m, "low"], ci.loc[m, "high"]
            fig.add_scatter(x=[v], y=[NAME[m]], mode="markers+text", text=[f"{v:.3f}"], textposition="top center",
                            marker=dict(size=13, color=COLOUR[m]), showlegend=False, cliponaxis=False,
                            error_x=dict(type="data", symmetric=False, array=[hi - v], arrayminus=[v - lo],
                                         color=COLOUR[m], thickness=2.5, width=6),
                            hovertemplate=f"{NAME[m]}: {v:.3f}<br>95% interval {lo:.3f} to {hi:.3f}<extra></extra>")
        fig.update_xaxes(range=[.48, 1.0])
        show(style(fig, 360, "0.5 is guessing, 1.0 is perfect"), "auc")
        st.caption("Lines show the 95% interval from resampling the test stars 2,000 times.")

    names = {"Precision": "Precision", "Recall": "Recall", "F1": "F1", "ROC_AUC": "ROC-AUC", "PR_AUC": "PR-AUC"}
    st.header("Models that read light curves", anchor=False)
    t = lcm.loc[[DUAL, SLIDE5, BLS], [*names, "False alarms"]].rename(index=NAME, columns=names)
    st.dataframe(t.style.format("{:.3f}", subset=list(names.values())).format("{:.0f}", subset=["False alarms"]))
    st.markdown("BLS finds dips; it was not built to judge them. Kepler's own search had already found every signal "
                "here, so this shows the CNN is useful as a **checking step after detection**, not as a replacement "
                "for BLS.")

    st.header("Models that read NASA's measurements", anchor=False)
    tab = pd.DataFrame(metrics["tabular"])[list(names)].rename(index={"MLP (deep)": "MLP (our deep model)"}, columns=names)
    st.dataframe(tab.style.format("{:.3f}"))
    st.markdown("These use a different, larger test set in which about a quarter of the signals are planets. "
                "Compare models within a table, not between the two.")


# ------------------------------------------------------------------ page 4: method
def method():
    st.title("How the exoplanet finder works")
    st.markdown("When a planet passes in front of its star, the star looks slightly dimmer. The dip repeats once "
                "per orbit. Eclipsing stars and noise can cause similar dips, and the models learn to tell them apart.")
    a, b = st.columns(2, gap="large")
    with a:
        st.header("From starlight to a score", anchor=False)
        st.markdown("""
1. **Download** about a year of Kepler brightness readings for the star.
2. **Clean** them: remove outliers and flatten the star's own slow changes.
3. **Fold** the recording at the orbital period, so all the dips line up.
4. **Summarise** it as two curves: the whole orbit (201 values) and a close-up of the dip (61 values).
5. **Score** both curves with the dual-view CNN, from 0 to 1.
""")
    with b:
        st.header("How we kept the test fair", anchor=False)
        st.markdown("""
- **Split by star.** Signals from one star never appear in both training and test data.
- **Cut-offs set on validation stars.** The test stars played no part in training or tuning.
- **Fixed random seed**, so the results can be reproduced.
""")
        st.header("What it can't do", anchor=False)
        st.markdown("""
- The light-curve test set is small and half planets. Real planets are rarer, so expect lower precision in practice.
- A high score is a reason to look closer. Confirming a planet needs follow-up observations.
""")
    st.header("The two networks", anchor=False)
    st.image("screenshots/14_cnn_architectures.png",
             caption="Top: the slide-5 CNN. Bottom: the whole-orbit half of the dual-view CNN. A second half reads "
                     "the close-up, and the final layers combine the two.")
    st.markdown("**Data:** NASA Exoplanet Archive (Kepler DR24 signals and labels) and MAST (Kepler light curves). "
                "**Based on:** Shallue & Vanderburg (2018), AJ 155, 94.")


st.navigation([st.Page(candidates, title="Candidates", icon=":material/format_list_numbered:", default=True),
               st.Page(what_if, title="Try values", icon=":material/tune:", url_path="try-values"),
               st.Page(results, title="Results", icon=":material/bar_chart:", url_path="results"),
               st.Page(method, title="How it works", icon=":material/info:", url_path="how-it-works")],
              position="top").run()
