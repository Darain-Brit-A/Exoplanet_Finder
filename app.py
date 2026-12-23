"""
Exoplanet Finder: the demo app (slide 9: ranked candidates + human-checkable evidence).

Run:  python -m streamlit run app.py
"""
import base64
import html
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
from fetch_lightcurves import make_views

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

/* the transit scene: the one rich element on each page */
.scene { position: relative; overflow: hidden; border-radius: 12px; background: #0a1326; color: #eef3fb;
         display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); min-height: 300px }
.scene img { width: 100%; height: 100%; min-height: 220px; max-height: 420px; object-fit: contain; display: block }
.scene .say { padding: 24px 0 24px 28px; display: flex; flex-direction: column; justify-content: center; gap: 16px }
.scene h2 { color: #fff; font-size: 1.5rem !important; font-weight: 600; margin: 0; padding: 0; line-height: 1.2 }
.scene p { margin: 0; line-height: 1.45 }
.scene .verdict { font-size: 1.125rem; font-weight: 600; margin-top: 4px }
.scene .quiet { color: #b4c2d8 }
.scene .meter { position: relative; height: 8px; border-radius: 4px; background: #263653; margin: 8px 0 24px }
.scene .meter i { position: absolute; inset: 0 auto 0 0; border-radius: 4px; background: #f7b52c }
.scene .meter b { position: absolute; top: -4px; height: 16px; width: 2px; background: #eef3fb }
.scene .meter span { position: absolute; top: 14px; font-size: .8125rem; font-weight: 400; color: #b4c2d8;
                     white-space: nowrap }
.scene dl { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 20px;
            margin: 0 !important; padding: 0 !important }
.scene dt { color: #b4c2d8; font-size: .875rem; font-weight: 400 }
.scene dt, .scene dd { margin: 0 !important; padding: 0 !important }
.scene dd { font-size: 1.0625rem; font-weight: 600; font-variant-numeric: tabular-nums }
@media (max-width: 900px) { .scene { grid-template-columns: 1fr } .scene .say { padding: 24px 24px 0 } }
/* this hint covers the number in narrow boxes; the page says it in words instead */
[data-testid="InputInstructions"] { display: none }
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
        cat[["kepid", "tce_plnt_num", "tce_time0bk", "tce_prad", "tce_sradius", "tce_impact", "tce_steff"]], on=["kepid", "tce_plnt_num"], how="left")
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


# ------------------------------------------------------------------ the transit scene
def known(x):
    return x is not None and pd.notna(x)


def star_colour(kelvin):
    """Roughly what the star would look like: cool stars are orange, hot ones blue-white."""
    k = [3200, 4000, 5000, 5800, 6600, 8000]
    rgb = np.array([[255, 160, 84], [255, 190, 124], [255, 217, 170], [255, 238, 214], [246, 244, 255], [208, 222, 255]])
    return [int(np.interp(kelvin, k, rgb[:, c])) for c in range(3)]


def sky(depth_ppm=0, radius=None, star_radius=None, impact=None, kelvin=None, planet=True):
    """The planet in front of its star at the right relative size, as an <img> tag."""
    if known(radius) and known(star_radius) and star_radius > 0:
        size = radius * 0.009168 / star_radius                  # Earth radii to Sun radii
    else:
        size = np.sqrt(max(depth_ppm, 0) / 1e6)                 # the dip is the share of the disc covered
    big = size > 1
    size = float(np.clip(size, .006, 1))
    R, cx, cy = 118, 165, 150
    y = cy - min(float(impact) if known(impact) else 0, 1.0) * R
    c = star_colour(kelvin if known(kelvin) else 5800)
    edge = [int(v * f) for v, f in zip(c, (.78, .58, .42))]     # stars look darker towards the edge
    disc = f"""<line x1="0" x2="330" y1="{y:.1f}" y2="{y:.1f}" stroke="#4a5d80"/>""" if planet else ""
    dot = f"""<circle class="p" cx="{cx}" cy="{y:.1f}" r="{size * R:.2f}" fill="#0a1326"/>""" if planet else ""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 330 300" width="660" height="600">
<style>.p{{animation:cross 1.4s cubic-bezier(.16,1,.3,1) both}}@keyframes cross{{from{{transform:translateX(-190px)}}}}
@media(prefers-reduced-motion:reduce){{.p{{animation:none}}}}</style>
<defs><radialGradient id="g"><stop offset="0" stop-color="rgb{tuple(c)}"/><stop offset=".62" stop-color="rgb{tuple(c)}"/>
<stop offset="1" stop-color="rgb{tuple(edge)}"/></radialGradient></defs>
{disc}<circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#g)"/>{dot}</svg>"""
    alt = "Drawing of a planet passing in front of its star" if planet else "Drawing of a star"
    return big, f'<img alt="{alt}" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


def scene(title, score, limit, facts, picture, lines=(), kelvin=None):
    """Verdict, score and facts beside the drawing."""
    big, drawing = picture
    verdict = "Looks like a planet" if score >= limit else "Likely a false alarm"
    side = f"right:calc({100 - limit * 100:.1f}% + 0px)" if limit > .7 else f"left:{limit * 100:.1f}%"
    rows = "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>" for k, v in facts)
    extra = "".join(f'<p class="quiet">{html.escape(x)}</p>' for x in lines)
    st.html(f"""<section class="scene"><div class="say">
<div><h2>{html.escape(title)}</h2><p class="verdict">{verdict}</p>{extra}</div>
<div><p>Planet score <strong>{score:.3f}</strong></p>
<div class="meter"><i style="width:{score * 100:.1f}%"></i><b style="left:{limit * 100:.1f}%"></b>
<span style="{side}">flagged from {limit:.2f}</span></div></div>
<dl>{rows}</dl></div>{drawing}</section>""")
    st.caption(("Drawing: the star's colour follows its temperature and the sizes are to scale." if known(kelvin) else
                "Drawing: the sizes are to scale. The star's temperature isn't known, so it is drawn like the Sun.")
               + (" The fitted object is bigger than its star, so it cannot be a planet. It is drawn at the star's size." if big else ""))


def empty_scene(title, text):
    st.html(f"""<section class="scene"><div class="say"><div><h2>{html.escape(title)}</h2>
<p class="quiet" style="margin-top:8px">{html.escape(text)}</p></div></div>{sky(planet=False)[1]}</section>""")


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
    lines = [] if hide else [f"NASA: {MEANING[r.av]}. " + ("The model agrees." if r.correct else "The model is wrong here.")]
    scene(f"KIC {r.kepid}, signal {r.tce_plnt_num}", r[DUAL], limits[DUAL],
          [("One orbit", f"{r.period:.2f} days"), ("Dip lasts", f"{r.duration:.1f} hours"),
           ("Star dims by", f"{r.depth / 1e4:.3f}%"),
           ("Size if a planet", f"{r.tce_prad:,.1f} × Earth" if known(r.tce_prad) else "unknown")],
          sky(r.depth, r.tce_prad, r.tce_sradius, r.tce_impact, r.tce_steff), lines, r.tce_steff)
    charts(z, r)
    methods({m: r[m] for m in (DUAL, SLIDE5, BLS)}, limits)


def charts(z, r):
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


def methods(score, limits):
    st.subheader("How each method scored it", anchor=False)
    st.dataframe(pd.DataFrame([{"Method": NAME[m], "Score": f"{score[m]:.3f}" if m != BLS else f"{score[m]:.1f}",
                                "Needed to flag": f"{limits[m]:.3f}" if m != BLS else f"{limits[m]:.1f}",
                                "Decision": "Looks like a planet" if score[m] >= limits[m] else "Likely a false alarm"}
                               for m in (DUAL, SLIDE5, BLS)]), hide_index=True)
    st.caption("CNN scores run from 0 to 1. The BLS score is a signal-to-noise ratio. "
               "The cut-offs were chosen on the validation stars.")


# ------------------------------------------------------------------ page 2: check your data
FIELDS = [("tce_period", "Orbit (days)", "%.3f"), ("tce_depth", "Dip depth (ppm)", "%.1f"),
          ("tce_duration", "Dip duration (hours)", "%.2f"), ("tce_model_snr", "Signal-to-noise ratio", "%.1f"),
          ("tce_prad", "Planet radius (× Earth)", "%.2f"), ("tce_impact", "Impact parameter (0 = central)", "%.3f"),
          ("tce_steff", "Star temperature (K)", "%.0f"), ("tce_sradius", "Star radius (× Sun)", "%.3f")]
EXAMPLE = dict(period=96.915, t0=187.09, duration=6.161)       # KIC 9651234
JUPITER = dict(tce_period=4.2, tce_depth=10000, tce_duration=3, tce_model_snr=300, tce_prad=11, tce_impact=.2,
               tce_steff=5800, tce_sradius=1)
NEEDED = ["tce_period", "tce_depth", "tce_duration"]


def mlp_score(row):
    _, _, mlp, prep = models()
    # apply the saved training medians / means / scales directly: this is what the scikit-learn objects
    # do, but it also works when Colab and this computer have different scikit-learn versions
    X = prep_X(row)
    X = np.where(np.isnan(X), prep["imputer"].statistics_, X)
    X = ((X - prep["scaler"].mean_) / prep["scaler"].scale_).astype("float32")
    return float(mlp(X, training=False)[0, 0])       # one row: much quicker than predict()


def check():
    st.title("Check your own data")
    how = st.segmented_control("What do you have?", ["Measurements", "A light curve file"], default="Measurements",
                               key="how") or "Measurements"
    (check_measurements if how == "Measurements" else check_file)()


def check_measurements():
    cat = data()[1]
    left, right = st.columns([5, 8], gap="large")
    with left:
        pick = st.selectbox("Start from", [-1, -2, *cat.index[:3000]],
                            format_func=lambda k: "Blank, I'll type my own values" if k == -1 else
                            "Example: a Jupiter-size planet" if k == -2 else
                            f"KIC {cat.kepid[k]}, signal {cat.tce_plnt_num[k]} ({MEANING[cat.av_training_set[k]]})")
        blank = pick < 0
        original = (pd.DataFrame([{f: JUPITER.get(f, np.nan) if pick == -2 else np.nan for f in FEATURES}]) if blank else cat.loc[[pick], FEATURES]).astype(float)
        row = original.copy()
        cols = st.columns(2)
        for j, (f, label, fmt) in enumerate(FIELDS):
            real = original[f].iloc[0]
            value = cols[j % 2].number_input(label + (" *" if f in NEEDED else ""), min_value=0.0, format=fmt,
                                             value=float(max(real, 0)) if pd.notna(real) else None, key=f"{f}-{pick}",
                                             placeholder="Required" if f in NEEDED else "Optional")
            if value is None:
                row[f] = np.nan
            elif pd.isna(real) or value != max(real, 0):         # untouched values stay exactly as they were
                row[f] = value
        st.caption("Press Enter after typing a value. 10,000 ppm means the star looks 1% dimmer. Fields marked * are required.")
    v = row.iloc[0]
    with right:
        missing = [label for f, label, _ in FIELDS if f in NEEDED and not (pd.notna(v[f]) and v[f] > 0)]
        if missing:
            empty_scene("No score yet", "Enter " + ", ".join(m.lower() for m in missing) + ". "
                        "No numbers at hand? Choose the example or a real signal under Start from.")
            return
        if v.tce_duration / 24 >= v.tce_period:
            st.error("The dip can't last longer than the orbit. Check the orbit (days) and the duration (hours).",
                     icon=":material/error:")
            return
        score = mlp_score(row)
        lines = []
        if not blank:
            lines.append(f"NASA calls the original signal a {MEANING[cat.av_training_set[pick]]}.")
            change = score - mlp_score(original)
            if abs(change) >= .0005:
                lines.append(f"Your changes moved the score by {change:+.3f}.")
        scene("Your signal" if blank else f"KIC {cat.kepid[pick]}, signal {cat.tce_plnt_num[pick]}", score, .5,
              [("One orbit", f"{v.tce_period:,.2f} days"), ("Dip lasts", f"{v.tce_duration:.1f} hours"),
               ("Star dims by", f"{v.tce_depth / 1e4:.3f}%"),
               ("Size if a planet", f"{v.tce_prad:,.1f} × Earth" if known(v.tce_prad) else "not given")],
              sky(v.tce_depth, v.tce_prad, v.tce_sradius, v.tce_impact, v.tce_steff), lines, v.tce_steff)
        odd = [label for f, label, _ in FIELDS if pd.notna(v[f])
               and not cat[f].quantile(.005) <= v[f] <= cat[f].quantile(.995)]
        if odd:
            st.warning("Far outside what the model learned from, so don't trust this score: " + ", ".join(odd) + ".",
                       icon=":material/warning:")
        if blank:
            st.markdown(f"You gave {sum(pd.notna(v[f]) for f, _, _ in FIELDS)} of 8 values. The model fills blanks with "
                        "typical ones, so more values give a better answer.")
            st.caption("Ranking quality (ROC-AUC) on test stars: 0.973 with all 21 NASA values, 0.951 with these eight, "
                       "0.878 with only the three required ones.")
        else:
            st.caption("The other 13 of the model's 21 inputs, such as measurement errors, keep this signal's real "
                       "values. The model may have been trained on this signal.")


def read_light_curve(file):
    """Time (days) and brightness from a CSV/text table or a Kepler FITS file."""
    if file.name.lower().endswith((".fits", ".fit")):
        from astropy.io import fits
        with fits.open(file) as h:
            d = h[1].data
            names = {c.upper(): c for c in d.columns.names}
            flux = next((names[c] for c in ("PDCSAP_FLUX", "SAP_FLUX", "FLUX") if c in names), None)
            if "TIME" not in names or flux is None:
                raise ValueError("This FITS file has no TIME and FLUX columns.")
            t, f = np.array(d[names["TIME"]], float), np.array(d[flux], float)
            good = np.array(d[names["SAP_QUALITY"]]) == 0 if "SAP_QUALITY" in names else np.ones(len(t), bool)
            t, f = t[good], f[good]
    else:
        table = pd.read_csv(file, sep=None, engine="python", comment="#")
        cols = {str(c).strip().lower(): c for c in table.columns}
        time = next((cols[c] for c in cols if c in ("time", "t", "bjd", "bkjd", "btjd", "date")), None)
        flux = next((cols[c] for c in ("pdcsap_flux", "flux", "sap_flux", "brightness", "f") if c in cols), None)
        if time is None or flux is None:
            raise ValueError("The file needs a column named time (in days) and one named flux.")
        t, f = (pd.to_numeric(table[c], errors="coerce").to_numpy(float) for c in (time, flux))
    good = np.isfinite(t) & np.isfinite(f)
    t, f = t[good], f[good]
    if len(t) < 100:
        raise ValueError(f"Only {len(t)} usable readings were found. At least 100 are needed.")
    if np.median(f) <= 0:
        raise ValueError("The flux values must be positive brightness readings, not magnitudes or differences.")
    order = np.argsort(t)
    t, f = t[order], f[order] / np.median(f)
    step = np.median(np.diff(t))
    if step < 0.014:                             # faster than Kepler's 29.4 minutes: average to match
        slot = np.floor((t - t[0]) / 0.0204).astype(int)
        g = pd.DataFrame({"s": slot, "t": t, "f": f}).groupby("s").mean()
        t, f = g.t.to_numpy(), g.f.to_numpy()
    return t, f


def check_file():
    left, right = st.columns([5, 8], gap="large")
    with left:
        file = st.file_uploader("Light curve", type=["csv", "txt", "tsv", "fits"],
                                help="A table with a time column (days) and a flux column, or a Kepler FITS file.")
        sample = st.toggle("Use the example file", disabled=file is not None, help="A real Kepler star from our test set, KIC 9651234.")
        with open("data/example_light_curve.csv", "rb") as f:
            st.download_button("Download the example", f.read(), "example_light_curve.csv", "text/csv",
                               icon=":material/download:")
        sample = sample and file is None          # an uploaded file always wins
        eg = EXAMPLE if sample else {}
        k = "eg" if sample else "own"
        period = st.number_input("Orbit (days) *", min_value=0.0, value=eg.get("period"), format="%.5f", key=f"p-{k}")
        t0 = st.number_input("Middle of any one dip (days) *", value=eg.get("t0"), format="%.4f", key=f"t-{k}",
                             help="On the same clock as the file's time column.")
        dur = st.number_input("Dip duration (hours) *", min_value=0.0, value=eg.get("duration"), format="%.2f", key=f"d-{k}")
        st.caption("Press Enter after typing a value. The file stays on this computer.")
    with right:
        if not (file or sample):
            empty_scene("No light curve yet", "Upload a CSV with a time column (days) and a flux column, or a Kepler FITS "
                        "file. To see how it works, switch on the example file.")
            return
        try:
            if sample:
                with open("data/example_light_curve.csv", "rb") as f:
                    t, f_ = read_light_curve(f)
            else:
                t, f_ = read_light_curve(file)
        except ValueError as e:
            st.error(str(e), icon=":material/error:")
            return
        except Exception:
            st.error("This file could not be read. Save it as a CSV with two columns, time and flux.", icon=":material/error:")
            return
        if not period or t0 is None or not dur:
            st.info(f"Read {len(t):,} readings over {t[-1] - t[0]:.0f} days. Now enter the orbit, the middle of one dip "
                    "and the dip duration.", icon=":material/edit:")
            return
        if dur / 24 >= period / 2:
            st.error("The dip must last less than half an orbit. Check the orbit (days) and the duration (hours).",
                     icon=":material/error:")
            return
        phase = np.abs((t - t0 + period / 2) % period - period / 2)
        if (phase < dur / 48).sum() < 3:
            st.error("The file has almost no readings at the times these dips should happen. "
                     "Check the orbit and the middle of the dip.", icon=":material/error:")
            return
        try:
            z = make_views(t, f_, period, t0, dur / 24)
        except RuntimeError:
            st.error("There are too few readings around the dip to judge it.", icon=":material/error:")
            return
        dual, slide5, _, _ = models()
        g, l = z["global_view"][None, :, None], z["local_view"][None, :, None]
        score = {DUAL: float(dual([g, l], training=False)[0, 0]), SLIDE5: float(slide5(g, training=False)[0, 0]),
                 BLS: float(z["bls_snr"])}
        limits, depth = data()[2]["lightcurve"]["threshold"], float(z["bls_depth"]) * 1e6
        dips = len(np.unique(np.round((t[phase < dur / 48] - t0) / period)))
        scene("Example: KIC 9651234" if sample else "Your light curve", score[DUAL], limits[DUAL],
              [("One orbit", f"{period:.2f} days"), ("Dip lasts", f"{dur:.1f} hours"),
               ("Star dims by", f"{depth / 1e4:.3f}%"), ("Dips in the file", str(dips))], sky(depth))
        if depth <= 0:
            st.warning("There is no dip at these times, so the score means little. Check the orbit and the middle of the dip.",
                       icon=":material/warning:")
        elif dips < 3:
            st.warning("Fewer than three dips were recorded. The CNN learned from about a year of data per star, so treat "
                       "this score with care.", icon=":material/warning:")
        charts(z, pd.Series(dict(period=period, duration=dur, tce_time0bk=t0)))
        methods(score, limits)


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
def intro():
    st.title("How the exoplanet finder works")
    st.markdown("When a planet passes in front of its star, the star looks slightly dimmer. The dip repeats once "
                "per orbit. Eclipsing stars and noise can cause similar dips, and the models learn to tell them apart.")
    st.markdown("The drawing shows a Jupiter-size planet and a Sun-like star, to scale. The planet hides 1% of the star's "
                "light. An Earth would hide less than 0.01%.")


def method():
    a, b = st.columns([8, 5], gap="large", vertical_alignment="center")
    with a:
        intro()
    with b:
        st.html(f'<section class="scene" style="display:block;min-height:0">{sky(10000, impact=.25)[1]}</section>')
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
               st.Page(check, title="Check your data", icon=":material/upload_file:", url_path="check"),
               st.Page(results, title="Results", icon=":material/bar_chart:", url_path="results"),
               st.Page(method, title="How it works", icon=":material/info:", url_path="how-it-works")],
              position="top").run()
