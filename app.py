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
from evidence import evidence as measure
from fetch_lightcurves import make_views
from find_dip import find_dip

INK, MUTED, GRID = "#17202e", "#5a6678", "#e4e9f0"
BLUE, ORANGE = "#1b64be", "#e8622a"                       # for / against a planet; checked for colour-blind readers
NIGHT, STARLIGHT, QUIET = "#0a1326", "#f7b52c", "#93a3b8"
FONT = "Instrument Sans, Segoe UI, sans-serif"
FINAL, DUAL, SLIDE5, BLS = "Final model", "CNN – dual view", "CNN – slide 5", "BLS SNR (baseline)"
NAME = {FINAL: "Final model", DUAL: "Dual-view CNN", SLIDE5: "Slide-5 CNN", BLS: "BLS signal strength"}
RULE, SIMPLE = "Duration / orbit (one number)", "Logistic regression (11 measurements)"    # see src/fair_checks.py
NAME.update({RULE: "Duration ÷ orbit, no training", SIMPLE: "Simple model"})
SHORT_LABEL = {"PC": "Candidate", "AFP": "False positive", "NTP": "Noise"}
MEANING = {"PC": "planet candidate", "AFP": "astrophysical false positive", "NTP": "noise, not a transit"}
SPLITS = {"Test stars": "test", "Validation stars": "val", "Training stars": "train"}

st.set_page_config(page_title="Exoplanet Finder", page_icon=":material/planet:", layout="wide")
st.html("""<style>
:root { --night: #0a1326; --night-2: #1d2b47; --on-night: #eef3fb; --on-night-2: #b4c2d8; --star: #f7b52c;
        --ink-2: #5a6678; --line: #d5dde8; --blue: #1b64be }
html, body { overflow-x: clip }
.block-container { max-width: 1360px; padding: 5.25rem 2.5rem 4rem }
h1 { letter-spacing: -.02em; text-wrap: balance; padding-bottom: .25rem !important }
h2, h3 { letter-spacing: -.01em; text-wrap: balance }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { max-width: 68ch; text-wrap: pretty }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--ink-2) !important; opacity: 1 }
::selection { background: #cce3fd }
:focus-visible { outline: 2px solid var(--blue) !important; outline-offset: 2px }

/* the night-sky bar */
[data-testid="stHeader"] { background: var(--night) }
[data-testid="stHeader"] :is(a, button, p, span) { color: var(--on-night-2) !important }
[data-testid="stHeader"] a:hover { background: var(--night-2) }
[data-testid="stHeader"] a:hover :is(p, span), [data-testid="stHeader"] a[aria-current] :is(p, span) { color: var(--on-night) !important }
[data-testid="stHeader"] a[aria-current] { background: var(--night-2) !important }
[data-testid="stHeader"] :focus-visible { outline-color: var(--star) !important }

/* the transit scene: a star above its own brightness, on one time axis */
.scene { overflow: hidden; border-radius: 10px; background: var(--night); color: var(--on-night);
         display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); min-height: 400px }
.scene .say { padding: 32px 20px 32px 32px; display: flex; flex-direction: column; justify-content: center; gap: 28px }
.scene h2 { color: inherit; font-size: 1.75rem !important; font-weight: 600; margin: 0; padding: 0; line-height: 1.15;
            overflow-wrap: break-word }
.scene p { margin: 0; line-height: 1.45 }
.scene .quiet { color: var(--on-night-2); margin-top: 8px }
.scene .meter { position: relative; height: 8px; border-radius: 4px; background: var(--night-2); margin: 12px 0 52px }
.scene .meter i { position: absolute; inset: 0 auto 0 0; border-radius: 4px; background: var(--star) }
.scene .meter b { position: absolute; top: -4px; height: 16px; width: 2px; background: var(--on-night) }
.scene .meter span { position: absolute; top: 16px; font-size: .875rem; color: var(--on-night-2); white-space: nowrap }
.scene dl { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 20px;
            margin: 0 !important; padding: 0 !important }
.scene dt { color: var(--on-night-2); font-size: .875rem; font-weight: 400 }
.scene dt, .scene dd { margin: 0 !important; padding: 0 !important }
.scene dd { font-size: 1.125rem; font-weight: 600; font-variant-numeric: tabular-nums }
.scene figure { margin: 0; padding: 20px 16px 20px 0; display: flex; flex-direction: column; justify-content: center }
.scene img { width: 100%; height: auto; display: block }
.scene figcaption { color: var(--on-night-2); font-size: .875rem; line-height: 1.4; text-align: center; padding: 4px 24px 0 }
@media (max-width: 900px) { .scene { grid-template-columns: minmax(0, 1fr) } .scene .say { padding: 24px 24px 0 }
                            .scene figure { padding: 16px 0 24px } }

/* lists and forms */
[data-testid="InputInstructions"] { display: none }   /* it covers the number in narrow boxes; the page says it in words */
.st-key-list [data-testid="stElementToolbar"] { display: none }   /* it covered the filter buttons */
[data-testid="stButtonGroup"] > div { flex-wrap: wrap }
[data-testid="stButtonGroup"] button { min-height: 2.5rem }     /* as tall as the boxes beside them */
@media (min-width: 641px) { [data-testid="stLayoutWrapper"]:has(> .st-key-list) { position: sticky; top: 4.75rem } }
@media (max-width: 640px) { .block-container { padding: 5rem 1rem 3rem } }
@media (prefers-reduced-motion: reduce) { *, ::before, ::after { transition: none !important; animation: none !important } }
</style>""")
# name + mark: a planet crossing its star. The font is packed inside because an image can't use the page's own
with open("static/InstrumentSans.woff2", "rb") as f:
    st.logo(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 196 32" width="196" height="32">
<style>@font-face{{font-family:I;font-weight:400 700;src:url(data:font/woff2;base64,{base64.b64encode(f.read()).decode()})}}</style>
<circle cx="16" cy="16" r="12" fill="#f7b52c"/><circle cx="21" cy="18" r="4" fill="{NIGHT}"/>
<text x="38" y="22" font-family="I, Segoe UI, sans-serif" font-size="18" font-weight="600" fill="#eef3fb">Exoplanet Finder</text></svg>""",
            size="large")


# ------------------------------------------------------------------ data and models
@st.cache_resource(show_spinner="Loading the trained models. The first start can take up to a minute…")
def models():
    from tensorflow import keras
    from xgboost import Booster
    trees = Booster()
    trees.load_model("models/final_trees.json")
    cnn = keras.models.load_model("models/final_cnn.keras")
    return dict(dual=keras.models.load_model("models/cnn_dual_view.keras"),
                slide5=keras.models.load_model("models/cnn_slide5.keras"),
                mlp=keras.models.load_model("models/tce_mlp.keras"),
                prep=joblib.load("models/tce_preprocessor.joblib"),
                trees=trees, cnn=keras.Model(cnn.inputs, cnn.layers[-1].input))     # raw output, before the 0-1 squash


def cnn_raw(g, l):
    """Raw output of the final model's CNN: above 0 speaks for a planet, below 0 against one."""
    return np.concatenate([models()["cnn"]([g[i:i + 256], l[i:i + 256]], training=False).numpy()[:, 0]
                           for i in range(0, len(g), 256)])


def tree_parts(x):
    """How much each measurement adds to the raw output of the trees. The last column is their starting point."""
    from xgboost import DMatrix
    return models()["trees"].predict(DMatrix(x), pred_contribs=True)


def final_score(g, l, x):
    """The final model: average of the CNN's and the trees' raw outputs, squashed to 0-1."""
    raw = (cnn_raw(g, l) + tree_parts(x).sum(1)) / 2
    return 1 / (1 + np.exp(-raw))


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
    with np.load(f"data/lightcurves/{kepid}_{n}.npz") as z:      # read it all, then close the file
        return {k: z[k] for k in z.files}


@st.cache_data(show_spinner="Scoring the light curves…")
def scored(split):
    """Every signal of one split, scored by every model and ranked by the final model."""
    lc, _, metrics = data()
    d = lc[lc.split == split].copy()
    if d.empty:
        return d
    with np.load("data/final_model_inputs.npz") as z:            # one row per signal, prepared from the light curves
        row = pd.Series(range(len(z["kepid"])), index=z["kepid"])[d.kepid].to_numpy()
        g, l, x = z["g"][row], z["l"][row], z["x"][row]
    m = models()
    d[FINAL], d[BLS] = final_score(g, l, x), d.bls_snr
    d[DUAL] = m["dual"].predict([g[..., None], l[..., None]], verbose=0)[:, 0]
    d[SLIDE5] = m["slide5"].predict(g[..., None], verbose=0)[:, 0]
    d["flagged"] = d[FINAL] >= metrics["lightcurve"]["threshold"][FINAL]
    d["correct"] = d.flagged == (d.label == 1)
    d = d.sort_values(FINAL, ascending=False).reset_index(drop=True)
    d.insert(0, "rank", d.index + 1)
    return d


def what_mattered(g, l, width=5):
    """Hide a few neighbouring bins at a time and see how far the final model's CNN moves.

    Returns one value per bin for each view: above 0 the bin speaks for a planet, below 0 against one.
    """
    G, L = np.repeat(g[None], len(g) + len(l) + 1, 0), np.repeat(l[None], len(g) + len(l) + 1, 0)
    half = width // 2
    for i in range(len(g)):
        G[i, max(0, i - half):i + half + 1] = 0             # 0 is the star's normal brightness
    for i in range(len(l)):
        L[len(g) + i, max(0, i - half):i + half + 1] = 0
    out = cnn_raw(G, L)
    change = out[-1] - out[:-1]
    return change[:len(g)], change[len(g):]


# ------------------------------------------------------------------ the transit scene
def known(x):
    return x is not None and pd.notna(x)


def star_colour(kelvin):
    """Roughly what the star would look like: cool stars are orange, hot ones blue-white."""
    k = [3200, 4000, 5000, 5800, 6600, 8000]
    rgb = np.array([[255, 160, 84], [255, 190, 124], [255, 217, 170], [255, 238, 214], [246, 244, 255], [208, 222, 255]])
    return [int(np.interp(kelvin, k, rgb[:, c])) for c in range(3)]


def fold(z, reach):
    """Readings of all orbits on top of each other: hours from mid-dip and brightness, within `reach` hours."""
    hours = z["phase"] * 24
    near = np.abs(hours) <= reach
    return hours[near], z["flux"][near]


def sky(depth_ppm=0, radius=None, star_radius=None, impact=None, kelvin=None, planet=True, duration=None, z=None):
    """The planet crossing its star, at the right relative size, above the star's brightness on the same time axis.

    With `z` the lower half shows the real readings; without it, the dip that the numbers describe.
    """
    if known(radius) and known(star_radius) and star_radius > 0:
        size = radius * 0.009168 / star_radius                  # Earth radii to Sun radii
    else:
        size = np.sqrt(max(depth_ppm, 0) / 1e6)                 # the dip is the share of the disc covered
    big = size > 1
    size = float(np.clip(size, .006, 1))
    W, R, cx, cy = 520, 88, 260, 104
    top, low = 238, 356                                         # where the brightness curve is drawn
    off = min(float(impact) if known(impact) else 0, 1.0)
    y, r = cy - off * R, size * R
    half = max(np.sqrt(max((R + r) ** 2 - (off * R) ** 2, 0)), .45 * R)      # from first touch to mid-dip, in pixels
    c = star_colour(kelvin if known(kelvin) else 5800)
    edge = [int(v * f) for v, f in zip(c, (.78, .58, .42))]     # stars look darker towards the edge
    path = dot = guide = curve = dots = ""
    if planet:
        path = f'<line x1="0" x2="{W}" y1="{y:.1f}" y2="{y:.1f}" stroke="#4a5d80"/>'
        ring = f'<circle cx="{cx}" cy="{y:.1f}" r="{r + 7:.1f}" fill="none" stroke="{NIGHT}" stroke-width="2"/>' if r < 6 else ""
        dot = f'<g class="p"><circle cx="{cx}" cy="{y:.1f}" r="{r:.2f}" fill="{NIGHT}"/>{ring}</g>'
        guide = "".join(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y:.1f}" y2="{low + 8}" stroke="#4a5d80" stroke-dasharray="3 5"/>'
                        for x in (cx - half, cx + half))
    if z is not None:
        scale = half / (duration / 2)                           # pixels per hour: the dip is as wide as the crossing
        hours, f = fold(z, cx / scale)
        x = cx + hours * scale
        slot = np.floor(x / 10).astype(int)
        mid = [((b + .5) * 10, np.median(f[slot == b])) for b in range(W // 10) if (slot == b).sum() >= 3]
        if mid:
            m = np.array([v for _, v in mid])
            hi, lo = np.percentile(f, 92), min(m.min(), np.percentile(f, 8))
            to_y = lambda v: top + (hi - v) / max(hi - lo, 1e-9) * (low - top)
            few = np.linspace(0, len(x) - 1, min(len(x), 500)).astype(int)
            dots = "".join(f'<circle cx="{a:.0f}" cy="{to_y(v):.0f}" r="1.6"/>' for a, v in zip(x[few], f[few])
                           if top - 14 < to_y(v) < low + 14)
            curve = "M" + "L".join(f"{a:.0f} {to_y(v):.1f}" for a, v in mid)
    elif planet:
        full = max(half - 2 * r, 0)
        curve = f"M0 {top + 20}H{cx - half:.1f}L{cx - full:.1f} {low - 20}H{cx + full:.1f}L{cx + half:.1f} {top + 20}H{W}"
    else:
        curve = f"M0 {(top + low) // 2}H{W}"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 376" width="{2 * W}" height="752">
<style>.p{{animation:cross 1.2s cubic-bezier(.16,1,.3,1) both}}@keyframes cross{{from{{transform:translateX(-{half:.0f}px)}}}}
@media(prefers-reduced-motion:reduce){{.p{{animation:none}}}}</style>
<defs><radialGradient id="g"><stop offset="0" stop-color="rgb{tuple(c)}"/><stop offset=".62" stop-color="rgb{tuple(c)}"/>
<stop offset="1" stop-color="rgb{tuple(edge)}"/></radialGradient></defs>
{path}<circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#g)"/>{guide}{dot}<g fill="#7f93b5" opacity=".55">{dots}</g>
<path d="{curve}" fill="none" stroke="{STARLIGHT}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></svg>"""
    alt = "A planet crossing its star, with the star's brightness below it" if planet else "A star with steady brightness"
    says = "" if not planet else ("Below the star: its measured brightness, all orbits together. The dashed lines mark the start and end of the dip."
                                  if z is not None else "Below the star: the calculated dip, not a measurement.")
    return big, (f'<figure><img alt="{alt}" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'
                 + (f"<figcaption>{says}</figcaption>" if says else "") + "</figure>")


def scene(title, score, limit, facts, picture, lines=(), kelvin=None):
    """The verdict, the score and the facts beside the picture."""
    big, drawing = picture
    verdict = "Looks like a planet" if score >= limit else "Likely a false alarm"
    side = f"right:{100 - limit * 100:.1f}%" if limit > .7 else f"left:{limit * 100:.1f}%"
    rows = "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>" for k, v in facts)
    extra = "".join(f'<p class="quiet">{html.escape(x)}</p>' for x in (title, *lines))
    st.html(f"""<section class="scene"><div class="say">
<div><h2>{verdict}</h2>{extra}</div>
<div><p>Planet score <strong>{score:.3f}</strong></p>
<div class="meter"><i style="width:{score * 100:.1f}%"></i><b style="left:{limit * 100:.1f}%"></b>
<span style="{side}">flagged from {limit:.2f}</span></div>
<dl>{rows}</dl></div></div>{drawing}</section>""")
    st.caption(("Planet and star are drawn to scale, in the colour of the star's temperature." if known(kelvin) else
                "Planet and star are drawn to scale. The star's temperature isn't known, so it is drawn like the Sun.")
               + " A ring marks a planet too small to see."
               + (" The fitted object is bigger than its star, so it cannot be a planet. It is drawn at the star's size." if big else ""))


def empty_scene(title, text):
    st.html(f"""<section class="scene"><div class="say"><div><h2>{html.escape(title)}</h2>
<p class="quiet">{html.escape(text)}</p></div></div>{sky(planet=False)[1]}</section>""")


# ------------------------------------------------------------------ charts
def style(fig, height, x=None, y=None):
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED, size=13),
                title_font=dict(color=MUTED, size=13), title_standoff=12, automargin=True)
    fig.update_layout(height=height, margin=dict(l=8, r=16, t=28, b=8), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font=dict(color=INK, size=14, family=FONT), hoverlabel=dict(bgcolor="#fff", font_color=INK),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text="", itemsizing="constant"))
    fig.update_xaxes(**axis, title_text=x)
    fig.update_yaxes(**axis, title_text=y)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def folded_chart(z, r):
    """All orbits laid on top of each other, zoomed in on the transit."""
    half = min(3 * r.duration, r.period * 12)
    hours, flux = fold(z, half)
    ppm = (flux - 1) * 1e6
    edges = np.linspace(-half, half, 42)
    bins = np.digitize(hours, edges) - 1
    mids, med = zip(*[((edges[b] + edges[b + 1]) / 2, np.median(ppm[bins == b]))
                      for b in range(41) if (bins == b).sum() >= 3]) if len(ppm) else ((), ())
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


GROUPS = {"Orbit and dip duration": [3, 4, 5], "Depth and strength of the dip": [0, 1], "Check for a second dip": [6, 7],
          "Odd dips against even dips": [2], "Steepness of the dip": [9, 10], "Noise in the recording": [8]}


def reasons_chart(cnn, parts):
    """What each kind of evidence added to the final raw score."""
    push = {"Shape of the curve (CNN)": cnn / 2, **{k: parts[i].sum() / 2 for k, i in GROUPS.items()}}
    push = dict(sorted(push.items(), key=lambda kv: abs(kv[1])))
    v = np.array(list(push.values()))
    fig = go.Figure(go.Bar(x=v, y=list(push), orientation="h", width=.6, text=[f"{a:+.1f}" for a in v],
                           textposition="outside", cliponaxis=False, marker=dict(color=np.where(v >= 0, BLUE, ORANGE), cornerradius=4),
                           hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    reach = max(np.abs(v).max() * 1.25, .5)
    fig.update_xaxes(range=[-reach, reach], zeroline=True)
    style(fig, 300, "Against a planet  ◂    ▸  For a planet").update_yaxes(showgrid=False)
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    return fig


def view_chart(values, effect, biggest, what):
    """One CNN input, with each point coloured by how it moved the answer."""
    push = np.clip(effect / biggest, -1, 1)
    word = np.where(push > .1, "speaks for a planet", np.where(push < -.1, "speaks against a planet", "little effect"))
    fig = go.Figure(go.Scatter(
        y=values, mode="lines+markers", line=dict(color="#c3ccd8", width=1.5), showlegend=False, customdata=word,
        marker=dict(size=5 + 6 * np.abs(push), color=push, cmin=-1, cmax=1,
                    colorscale=[[0, ORANGE], [.5, "#c3ccd8"], [1, BLUE]]),
        hovertemplate="Bin %{x}: %{customdata}<br>Brightness %{y:.2f}<extra></extra>"))
    return style(fig, 240, what, "Scaled brightness")


# ------------------------------------------------------------------ page 1: candidates
def candidates():
    metrics = data()[2]
    st.title("Which of these signals look like planets?")
    st.markdown("Each row is a repeating dip in a star's brightness, ranked by our final model. Pick one to see the evidence. "
                "A score helps decide what to check first; it does **not** confirm a planet.")

    a, b, c = st.columns([2, 4, 2], vertical_alignment="bottom")
    split = SPLITS[a.selectbox("Stars", list(SPLITS))]
    hide = c.toggle("Hide NASA's answer", help="Judge the light curve yourself first, then switch this off.")
    options = ["All", "Flagged as planets", "False alarms", "Missed planets"]
    d = scored(split)
    groups = {} if d.empty else dict(zip(options, (d, d[d.flagged], d[d.flagged & (d.label == 0)], d[~d.flagged & (d.label == 1)])))
    kind = b.segmented_control("Show", options, default="All", disabled=hide, key="kind",
                               format_func=lambda k: f"{k} ({len(groups[k])})" if groups and not hide else k) or "All"
    if d.empty:
        st.warning("No light curves for these stars are on this computer. "
                   "Run `python src/fetch_lightcurves.py` to download them.")
        return
    if split != "test":
        st.info("The models learned from these stars, so its scores here look better than they really are.",
                icon=":material/info:")
    if not hide:
        d = groups[kind].reset_index(drop=True)
        if d.empty:
            st.info("No signals of this kind among these stars.", icon=":material/check:")
            return

    left, right = st.columns([5, 8], gap="large")
    with left.container(key="list"):
        table = pd.DataFrame({"Rank": d["rank"], "Star": d.kepid.astype(str), "Score": d[FINAL]})
        if not hide:
            table["NASA says"] = d.av.map(SHORT_LABEL)
        event = st.dataframe(
            table, hide_index=True, height=min(560, 38 + 35 * len(table)), on_select="rerun", selection_mode="single-row-required",
            key=f"list-{split}-{hide}-{kind}",
            column_config={"Rank": st.column_config.NumberColumn(width=55),
                           "Star": st.column_config.TextColumn("Star (KIC)", width=95),
                           "Score": st.column_config.ProgressColumn("Planet score", format="%.3f",
                                                                    min_value=0, max_value=1)})
        st.caption(f"{len(d)} signals. Choose a row to see its evidence."
                   + ("" if hide else " Most false positives are two stars eclipsing each other."))
    chosen = [i for i in event.selection.rows if i < len(d)]
    with right:
        evidence(d.iloc[chosen[0] if chosen else 0], hide, metrics["lightcurve"]["threshold"])


def evidence(r, hide, limits):
    z = load_lc(r.kepid, r.tce_plnt_num)
    lines = [] if hide else [f"NASA: {MEANING[r.av]}. " + ("The model agrees." if r.correct else "The model is wrong here.")]
    scene(f"KIC {r.kepid}, signal {r.tce_plnt_num}", r[FINAL], limits[FINAL],
          [("One orbit", f"{r.period:.2f} days"), ("Dip lasts", f"{r.duration:.1f} hours"),
           ("Star dims by", f"{r.depth / 1e4:.3f}%"),
           ("Size if a planet", f"{r.tce_prad:,.1f} × Earth" if known(r.tce_prad) else "unknown")],
          sky(r.depth, r.tce_prad, r.tce_sradius, r.tce_impact, r.tce_steff, duration=r.duration, z=z), lines, r.tce_steff)
    charts(z, r)
    methods({m: r[m] for m in (FINAL, DUAL, SLIDE5, BLS)}, limits)


def charts(z, r):
    folded, time, views = st.tabs(["Folded dip", "Light curve", "Why this score"])
    with folded:
        show(folded_chart(z, r), "fold")
        st.caption("Every orbit laid on top of the others. A planet usually gives a flat-bottomed dip; "
                   "a deep V shape often means two stars eclipsing.")
    with time:
        show(series_chart(z, r), "time")
        st.caption("Part of the cleaned recording. Blue lines mark when each dip is expected.")
    with views:
        whole, close = what_mattered(z["global_view"], z["local_view"])
        biggest = max(np.abs(whole).max(), np.abs(close).max(), 1e-6)
        st.markdown("The final model adds up what the CNN and the measurements say. **Blue** speaks for a planet, "
                    "**orange** against one.")
        show(reasons_chart(cnn_raw(z["global_view"][None], z["local_view"][None])[0],
                           tree_parts(measure(z, r.period, r.duration / 24)[1][None])[0]), "reasons")
        st.markdown("**What the CNN looked at.** Bigger points mattered more.")
        show(view_chart(z["global_view"], whole, biggest, "Whole orbit (201 bins)"), "global")
        show(view_chart(z["local_view"], close, biggest, "Close-up of the dip (61 bins)"), "local")
        st.caption("Measured by hiding five neighbouring points at a time and scoring the signal again. This shows what "
                   "the CNN used, not why the star dimmed.")


def methods(score, limits):
    st.subheader("How each method scored it", anchor=False)
    st.dataframe(pd.DataFrame([{"Method": NAME[m], "Score": f"{score[m]:.3f}" if m != BLS else f"{score[m]:.1f}",
                                "Needed to flag": f"{limits[m]:.3f}" if m != BLS else f"{limits[m]:.1f}",
                                "Decision": "Looks like a planet" if score[m] >= limits[m] else "Likely a false alarm"}
                               for m in (FINAL, DUAL, SLIDE5, BLS)]), hide_index=True)
    st.caption("The final model and the CNNs score from 0 to 1. The BLS score is a signal-to-noise ratio. "
               "No cut-off was chosen on test stars.")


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
    mlp, prep = models()["mlp"], models()["prep"]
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
        pick = st.selectbox("Start from", [-2, -1, *cat.index[:3000]],
                            format_func=lambda k: "Blank, I'll type my own values" if k == -1 else
                            "Example: a Jupiter-size planet" if k == -2 else
                            f"KIC {cat.kepid[k]}, signal {cat.tce_plnt_num[k]} ({MEANING[cat.av_training_set[k]]})")
        blank = pick < 0
        original = (pd.DataFrame([{f: JUPITER.get(f, np.nan) if pick == -2 else np.nan for f in FEATURES}]) if blank else cat.loc[[pick], FEATURES]).astype(float)
        row = original.copy()
        first, more = st.container(), st.container()
        first.markdown("**Required**")
        more.markdown("**Optional, for a better answer**")
        cells = {f: c for box, group in ((first, True), (more, False))
                 for f, c in zip([f for f, _, _ in FIELDS if (f in NEEDED) == group], box.columns(2) * 3)}
        for f, label, fmt in FIELDS:
            real = original[f].iloc[0]
            value = cells[f].number_input(label, min_value=0.0, format=fmt,
                                             value=float(max(real, 0)) if pd.notna(real) else None, key=f"{f}-{pick}",
                                             placeholder="Required" if f in NEEDED else "Optional")
            if value is None:
                row[f] = np.nan
            elif pd.isna(real) or value != max(real, 0):         # untouched values stay exactly as they were
                row[f] = value
        st.caption("Press Enter after typing a value. 10,000 ppm means the star looks 1% dimmer.")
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


LONGEST_RECORDING = 4000     # days; Kepler watched for 1,600. Longer spans would make the dip search run out of memory
SHORTEST_ORBIT = .1          # days; a star's surface is in the way of anything faster


class BadFile(ValueError):
    """A problem with an uploaded file, in words that are safe to show on the page."""


def read_light_curve(file):
    """Time (days) and brightness from a CSV/text table or a Kepler FITS file."""
    if file.name.lower().endswith((".fits", ".fit")):
        from astropy.io import fits
        with fits.open(file, disable_image_compression=True) as h:
            columns = h[1].columns
            names = {c.upper(): c for c in columns.names}
            flux = next((names[c] for c in ("PDCSAP_FLUX", "SAP_FLUX", "FLUX") if c in names), None)
            if "TIME" not in names or flux is None:
                raise BadFile("This FITS file has no TIME and FLUX columns.")
            # one number per row only: list columns can unpack a small file into many gigabytes
            if any(columns.dtype[names[c]].shape for c in ("TIME", flux.upper(), "SAP_QUALITY") if c in names):
                raise BadFile("The TIME and FLUX columns must hold one number per row.")
            d = h[1].data
            t, f = np.array(d[names["TIME"]], float), np.array(d[flux], float)
            good = np.array(d[names["SAP_QUALITY"]]) == 0 if "SAP_QUALITY" in names else np.ones(len(t), bool)
            t, f = t[good], f[good]
    else:
        # find the separator by counting: pandas' own guess can hang on a strange first line
        head = next((line for line in file if line.strip() and not line.lstrip().startswith(b"#")), b"")
        if len(head) > 10_000:
            raise BadFile("The first line is too long to be a row of column names.")
        sep = max(",;\t|", key=lambda c: head.count(c.encode()))
        file.seek(0)
        table = pd.read_csv(file, sep=sep if sep.encode() in head else r"\s+", comment="#", skipinitialspace=True)
        cols = {str(c).strip().lower(): c for c in table.columns}
        time = next((cols[c] for c in cols if c in ("time", "t", "bjd", "bkjd", "btjd", "date")), None)
        flux = next((cols[c] for c in ("pdcsap_flux", "flux", "sap_flux", "brightness", "f") if c in cols), None)
        if time is None or flux is None:
            raise BadFile("The file needs a column named time (in days) and one named flux.")
        t, f = (pd.to_numeric(table[c], errors="coerce").to_numpy(float) for c in (time, flux))
    good = np.isfinite(t) & np.isfinite(f)
    t, f = t[good], f[good]
    if len(t) < 100:
        raise BadFile(f"Only {len(t)} usable readings were found. At least 100 are needed.")
    if np.median(f) <= 0:
        raise BadFile("The flux values must be positive brightness readings, not magnitudes or differences.")
    if np.median(np.diff(np.sort(t))) > .5:
        raise BadFile("The readings are more than half a day apart. Check that the time column is in days, not hours or seconds.")
    if np.ptp(t) > LONGEST_RECORDING:
        raise BadFile(f"The readings span more than {LONGEST_RECORDING:,} days. Check the time column for wrong values.")
    order = np.argsort(t)
    t, f = t[order], f[order] / np.median(f)
    step = np.median(np.diff(t))
    if step < 0.014:                             # faster than Kepler's 29.4 minutes: average to match
        slot = np.floor((t - t[0]) / 0.0204).astype(int)
        g = pd.DataFrame({"s": slot, "t": t, "f": f}).groupby("s").mean()
        t, f = g.t.to_numpy(), g.f.to_numpy()
    return t, f


CLEAR = 20       # from this signal-to-noise ratio the search was usually right on the training and validation stars


NOISE = 5        # below this signal-to-noise ratio a dip can't be told from chance
SHORT = ("The model learned from about a year of data per star. On 70-day recordings it found 78% of the planet candidates "
         "instead of 93%, and its ranking was much weaker when our own search supplied the orbit "
         "(ROC-AUC 0.80 instead of 0.94).")                      # screenshots/short_recordings.csv


def open_light_curve(file):
    """(time, brightness, None) or (None, None, what went wrong)."""
    try:
        return *read_light_curve(file), None
    except BadFile as e:
        return None, None, str(e)
    except Exception:
        return None, None, "This file could not be read. Save it as a CSV with two columns, time and flux."


def search_dip(t, f, keys):
    """Fill the three boxes with the strongest repeating dip."""
    with st.spinner("Searching for a repeating dip…"):
        try:
            period, middle, duration, snr = find_dip(t, f)
        except ValueError as e:
            st.warning(str(e), icon=":material/search_off:")
            return
    for key, value in zip(keys, (round(period, 5), round(middle, 4), round(duration * 24, 2))):
        st.session_state[key] = value
    if snr >= CLEAR:
        st.success(f"Found a clear dip every {period:.2f} days and filled in the boxes. Check it under Folded dip.",
                   icon=":material/check:")
    else:
        st.warning(f"The strongest repeating dip comes every {period:.2f} days, but it is weak and may be wrong. "
                   "Check it under Folded dip before you trust the score.", icon=":material/warning:")


def check_file():
    left, right = st.columns([5, 8], gap="large")
    with left:
        file = st.file_uploader("Light curve", type=["csv", "txt", "tsv", "fits", "fit"],
                                help="A table with a time column (days) and a flux column, or a Kepler FITS file.")
        sample = st.toggle("Use the example file", disabled=file is not None, help="A real Kepler star from our test set, KIC 9651234.")
        with open("data/example_light_curve.csv", "rb") as f:
            st.download_button("Download the example", f.read(), "example_light_curve.csv", "text/csv",
                               icon=":material/download:")
        sample = sample and file is None          # an uploaded file always wins
        t = f_ = problem = None
        if sample:
            with open("data/example_light_curve.csv", "rb") as f:
                t, f_, problem = open_light_curve(f)
        elif file:
            t, f_, problem = open_light_curve(file)
        keys = [f"{x}-{'eg' if sample else file.file_id if file else 'own'}" for x in "ptd"]
        for key, name in zip(keys, ("period", "t0", "duration")):
            st.session_state.setdefault(key, EXAMPLE[name] if sample else None)
        if st.button("Find the dip for me", disabled=t is None, icon=":material/search:"):
            search_dip(t, f_, keys)
        period = st.number_input("Orbit (days)", min_value=0.0, value=None, format="%.5f", key=keys[0])
        t0 = st.number_input("Middle of any one dip (days)", value=None, format="%.4f", key=keys[1],
                             help="On the same clock as the file's time column.")
        dur = st.number_input("Dip duration (hours)", min_value=0.0, value=None, format="%.2f", key=keys[2])
        st.caption("All three values are needed. Don't know them? The search fills them in: about 10 seconds for a year of data, over a minute for four years. "
                   "Press Enter after typing a value. The file stays on this computer.")
    with right:
        if not (file or sample):
            empty_scene("No light curve yet", "Upload a CSV with a time column (days) and a flux column, or a Kepler FITS "
                        "file. To see how it works, switch on the example file.")
            return
        if problem:
            st.error(problem, icon=":material/error:")
            return
        if not period or t0 is None or not dur:
            st.info(f"Read {len(t):,} readings over {t[-1] - t[0]:.0f} days. Now choose **Find the dip for me**, or enter "
                    "the orbit, the middle of one dip and the dip duration.", icon=":material/edit:")
            return
        if period < SHORTEST_ORBIT:
            st.error(f"The orbit must be at least {SHORTEST_ORBIT} days. Check that it is in days.", icon=":material/error:")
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
        g, l = z["global_view"][None], z["local_view"][None]
        score = {FINAL: float(final_score(g, l, measure(z, period, dur / 24)[1][None])[0]),
                 DUAL: float(models()["dual"]([g[..., None], l[..., None]], training=False)[0, 0]),
                 SLIDE5: float(models()["slide5"](g[..., None], training=False)[0, 0]),
                 BLS: float(z["bls_snr"])}
        limits, depth = data()[2]["lightcurve"]["threshold"], float(z["bls_depth"]) * 1e6
        dips = len(np.unique(np.round((t[phase < dur / 48] - t0) / period)))
        scene("Example: KIC 9651234" if sample else "Your light curve", score[FINAL], limits[FINAL],
              [("One orbit", f"{period:.2f} days"), ("Dip lasts", f"{dur:.1f} hours"),
               ("Star dims by", f"{max(depth, 0) / 1e4:.3f}%"), ("Dips in the file", str(dips))], sky(depth, duration=dur, z=z))
        if score[BLS] < NOISE:
            st.warning("There is no clear dip at these times, so the score means little. Check the orbit and the middle of the dip.",
                       icon=":material/warning:")
        elif dips < 3 or t[-1] - t[0] < 200:
            st.warning(("Fewer than three dips were recorded. " if dips < 3 else "This recording is short. ") + SHORT,
                       icon=":material/warning:")
        charts(z, pd.Series(dict(period=period, duration=dur, tce_time0bk=t0)))
        methods(score, limits)


# ------------------------------------------------------------------ page 3: results
def results():
    metrics = data()[2]
    lcm, d = pd.DataFrame(metrics["lightcurve"]), scored("test")
    neg = d[d.label == 0]
    alarms = {m: int(lcm.loc[m, "False alarms"]) for m in (BLS, SLIDE5, DUAL, FINAL)}
    easy = pd.read_csv("screenshots/simple_baselines.csv", index_col=0)
    st.title(f"False alarms fall from {alarms[BLS]} to {alarms[FINAL]}, and a simple model gets {easy.loc[SIMPLE, 'False alarms']}")
    st.markdown(f"Tested on {len(d)} signals from stars the models never saw: {int(d.label.sum())} planet candidates "
                f"and {len(neg)} false positives. BLS signal strength is the classical measure we promised to beat. "
                "The simple model is a logistic regression on the same 11 measurements the final model uses.")

    ci = pd.read_csv("screenshots/bootstrap_ci.csv", index_col=0)
    order = [BLS, RULE, SLIDE5, SIMPLE, DUAL, FINAL]             # both charts list the methods in this order
    ours = [BLUE if m == FINAL else QUIET for m in order]
    a, b = st.columns(2, gap="large")
    with a:
        st.header("False alarms", anchor=False)
        fig = go.Figure()
        for g, what, fade in (("AFP", "eclipsing stars and similar", 1), ("NTP", "noise", .45)):
            n = [int(easy.loc[m, g]) if m in easy.index else
                 int((neg[neg.av == g][m] >= lcm.loc[m, "threshold"]).sum()) for m in order]
            fig.add_bar(x=n, y=[NAME[m] for m in order], orientation="h", width=.56, showlegend=False,
                        marker=dict(color=ours, opacity=fade, line=dict(color="#fff", width=1)),
                        hovertemplate="%{y}: %{x} from " + what + "<extra></extra>")
        total = np.sum([bar.x for bar in fig.data], axis=0)
        fig.add_scatter(x=total, y=[NAME[m] for m in order], mode="text", text=[f"  <b>{v}</b>" for v in total],
                        textposition="middle right", showlegend=False, hoverinfo="skip", cliponaxis=False)
        fig.update_layout(barmode="stack")
        fig.update_xaxes(range=[0, 66])
        show(style(fig, 340, "Signals wrongly flagged").update_yaxes(showgrid=False), "alarms")
        st.caption(f"The pale end of each bar is noise. There are {(neg.av == 'AFP').sum()} astrophysical false positives and "
                   f"only {(neg.av == 'NTP').sum()} noise signals, so treat the noise part as rough.")
    with b:
        st.header("Ranking quality (ROC-AUC)", anchor=False)
        fig = go.Figure()
        for m, colour in zip(order, ours):
            v, lo, hi = easy.loc[m, ["ROC_AUC", "low", "high"]] if m in easy.index else (lcm.loc[m, "ROC_AUC"], *ci.loc[m, ["low", "high"]])
            fig.add_scatter(x=[v], y=[NAME[m]], mode="markers+text", text=[f"<b>{v:.3f}</b>"], textposition="top center",
                            marker=dict(size=13, color=colour), showlegend=False, cliponaxis=False,
                            error_x=dict(type="data", symmetric=False, array=[hi - v], arrayminus=[v - lo],
                                         color=colour, thickness=2.5, width=0),
                            hovertemplate=f"{NAME[m]}: {v:.3f}<br>95% interval {lo:.3f} to {hi:.3f}<extra></extra>")
        fig.update_xaxes(range=[.48, 1.0])
        show(style(fig, 340, "0.5 is guessing, 1.0 is perfect").update_yaxes(showgrid=False), "auc")
        st.caption("Lines show the 95% interval from resampling the test stars 2,000 times. They leave out the "
                   "luck of a single training run.")

    names = {"Precision": "Precision", "Recall": "Recall", "F1": "F1", "ROC_AUC": "ROC-AUC", "PR_AUC": "PR-AUC"}
    st.header("Models that read light curves", anchor=False)
    t = pd.concat([lcm, easy]).loc[[FINAL, DUAL, SIMPLE, SLIDE5, RULE, BLS], [*names, "False alarms"]].rename(index=NAME, columns=names)
    st.dataframe(t.style.format("{:.3f}", subset=list(names.values()), na_rep="–").format("{:.0f}", subset=["False alarms"]))
    gain = ci.loc["final minus dual view"]
    cv = pd.read_csv("screenshots/repeat_runs.csv", index_col=0)
    over = pd.read_csv("screenshots/gain_over_simple.csv", index_col=0).loc["Final model"]
    trees_add = cv.loc["gain: adding trees to five CNNs"]
    a, b = st.columns(2, gap="large")
    a.subheader("The measurements help, a little", anchor=False)
    a.markdown(f"The final model averages five dual-view CNNs, which judge the shape of the dip, with boosted trees, which "
                f"judge its measurements. On the 1,190 training and validation stars, each scored by a version that had not "
                f"seen it, ROC-AUC is {cv.ROC_AUC['Five dual-view CNNs, averaged']:.3f} for the CNNs, "
                f"{cv.ROC_AUC['Trees on measurements']:.3f} for the trees and {cv.ROC_AUC['Five CNNs + trees']:.3f} for both. The trees add "
                f"{trees_add.ROC_AUC:.3f} (95% interval {trees_add.low:.3f} to {trees_add.high:.3f}). On these {len(d)} test stars the gain over a single CNN is unclear "
                f"(95% interval {gain.low:+.3f} to {gain.high:+.3f}), and the final model raises "
                f"{alarms[FINAL]} false alarms against {alarms[DUAL]}.")
    b.subheader("Simple rules get far", anchor=False)
    b.markdown(f"Dividing the dip's duration by the orbit, with no training, already leaves only "
                f"{easy.loc[RULE, 'False alarms']} false alarms. In this data planets have longer orbits than false positives, "
                "so their dips fill a smaller part of the orbit. On ranking, the final model clearly beats the simple model "
                f"(ROC-AUC gain {over.gain:.3f}, 95% interval {over.low:.3f} to {over.high:.3f}). A single dual-view CNN does not.")
    share = data()[1].label.mean()
    hit, slip = lcm.loc[FINAL, "Recall"], alarms[FINAL] / len(neg)
    a, b = st.columns(2, gap="large")
    a.subheader("Expect lower precision in real use", anchor=False)
    a.markdown(f"Half of these test signals are planet candidates. In NASA's full labelled list only {share:.0%} are. At that "
                f"share, about **{hit * share / (hit * share + slip * (1 - share)):.0%}** of the signals the final model "
                f"flags would be planet candidates, not {lcm.loc[FINAL, 'Precision']:.0%}. This assumes the same kinds of "
                "false positives.")
    b.subheader("BLS finds dips; it was not built to judge them", anchor=False)
    b.markdown("Kepler's own search had already found every signal "
                "here, so BLS signal strength is an easy measure to beat. The models are a **checking step after "
                "detection**, not a replacement for BLS.")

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
    st.markdown("The drawing shows a Jupiter-size planet and a Sun-like star, to scale, with the star's brightness below. "
                "The planet hides 1% of the light. An Earth would hide less than 0.01%.")


def method():
    a, b = st.columns(2, gap="large")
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
5. **Measure** the dip: its depth and strength, the orbit, a possible second dip, and whether odd and even dips differ.
6. **Score** it from 0 to 1. A CNN judges the two curves, boosted trees judge the measurements, and the final model
   averages the two.
""")
    with b:
        st.header("How we kept the test fair", anchor=False)
        st.markdown("""
- **Split by star.** Signals from one star never appear in both training and test data.
- **Design and cut-offs chosen without the test stars.** The same test stars were scored for each version of the
  project, though, so they are not completely fresh.
- **Fixed random seed**, so the results can be reproduced.
""")
        st.header("What it can't do", anchor=False)
        st.markdown("""
- The light-curve test set is small and half planets. Real planets are rarer, so expect lower precision in practice.
- The models need to know the orbit, the time and the duration of the dip. NASA's search supplied these for our data.
- A high score is a reason to look closer. Confirming a planet needs follow-up observations.
""")
    st.header("The two original networks", anchor=False)
    st.image("screenshots/14_cnn_architectures.png",
             caption="Top: the slide-5 CNN. Bottom: the whole-orbit half of the dual-view CNN. A second half reads "
                     "the close-up, and the final layers combine the two. The final model uses five trainings of the "
                     "dual-view design.")
    st.markdown("**Data:** NASA Exoplanet Archive (Kepler DR24 signals and labels) and MAST (Kepler light curves). "
                "**Based on:** Shallue & Vanderburg (2018), AJ 155, 94.")


st.navigation([st.Page(candidates, title="Candidates", icon=":material/format_list_numbered:", default=True),
               st.Page(check, title="Check your data", icon=":material/upload_file:", url_path="check"),
               st.Page(results, title="Results", icon=":material/bar_chart:", url_path="results"),
               st.Page(method, title="How it works", icon=":material/info:", url_path="how-it-works")],
              position="top").run()
