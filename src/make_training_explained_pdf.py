"""Builds Model_Training_Explained.pdf — slide-style (16:9) walkthrough of model_training.py.

Code snippets are cut straight from model_training.py by line range, so the PDF always
matches the printed code (same line numbers). Rendered with headless Chrome.
"""
import base64
import os
import subprocess

import pandas as pd
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = open(os.path.join(ROOT, "model_training.py"), encoding="utf-8").read().splitlines()
SHOTS = os.path.join(ROOT, "screenshots")
OUT_HTML = os.path.join(ROOT, "src", "_training_explained.html")
OUT_PDF = os.path.join(ROOT, "Model_Training_Explained.pdf")
CHROME = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Google", "Chrome", "Application", "chrome.exe")


def L(pat, after=1):
    """1-based line number of the first line (at or after `after`) containing `pat`."""
    for i in range(after - 1, len(CODE)):
        if pat in CODE[i]:
            return i + 1
    raise ValueError(pat)


R = {  # line ranges of each code section in model_training.py
    "imports": (1, L("os.makedirs")),
    "features": (L("# ---------------- features"), L("'tce_duration_err', 'tce_impact_err']")),
    "labels": (L("raw = pd.read_csv"), L("df['label']")),
    "split": (L("def star_split"), L("return frame.iloc[tr]")),
    "prep": (L("def prep_X"), L("cw = {0")),
    "mlp": (L("# ---------------- MLP"), L("], name='TCE_MLP')")),
    "train": (L("mlp.compile"), L("mlp.save")),
    "base": (L("# ---------------- classical"), L("model.fit(Xtr, ytr)")),
    "inputs": (L("# ---------------- light-curve"), L("Gva, Lva, yva_lc")),
    "cnnA": (L("def cnn_simple"), L("name='CNN_slide5')")),
    "dual": (L("def tower"), L("name='CNN_dual_view')")),
    "fit": (L("def compile_fit"), len(CODE)),
}
rng = lambda k: f"L{R[k][0]}–{R[k][1]}"

_t = pd.read_csv(os.path.join(SHOTS, "tabular_test_metrics.csv"), index_col=0)
_l = pd.read_csv(os.path.join(SHOTS, "lightcurve_test_metrics.csv"), index_col=0)
T = lambda row, col="ROC_AUC": f"{_t.loc[row, col]:.3f}"
C = lambda row, col="ROC_AUC": f"{_l.loc[row, col]:.3f}"
BLS, CA, CB, MLP = "BLS SNR (baseline)", "CNN – slide 5", "CNN – dual view", "MLP (deep)"
FA = lambda row: int(_l.loc[row, "False alarms"])


def code(a, b, size=None):
    """Highlighted code for lines a..b (1-based, inclusive) with the real line numbers."""
    fmt = HtmlFormatter(style="one-dark", linenos="inline", linenostart=a, cssclass="hl")
    style = f" style='font-size:{size}pt'" if size else ""
    return f"<div class='code'{style}>{highlight(chr(10).join(CODE[a - 1:b]), PythonLexer(), fmt)}</div>"


def img(name, cls="pic"):
    with open(os.path.join(SHOTS, name), "rb") as f:
        return f"<img class='{cls}' src='data:image/png;base64,{base64.b64encode(f.read()).decode()}'>"


def slide(kicker, title, body, n):
    return f"""<section class="slide"><div class="kicker">{kicker}</div><h1>{title}</h1>
<div class="body">{body}</div><div class="pg">{n:02d}</div></section>"""


S = []

# 1 — title -------------------------------------------------------------------------
S.append(f"""<section class="slide title">
<div class="tk">DEEP LEARNING EXOPLANET FINDER</div>
<div class="tt">Model Training Code<br><span>Explained line by line</span></div>
<div class="ts">How <code>model_training.py</code> turns NASA Kepler data into three trained neural networks</div>
<div class="team">Abel Alexander [2462004] · Annmarie Vinish [2462041] · Darain Brit A. [2462060] · Praveen Kumar Reddy [2462066]</div>
<div class="tag">CIA 1 · COMPONENT 1</div></section>""")

# 2 — overview ------------------------------------------------------------------------
steps = [("01", "Load data", "Features from the CSV + NASA labels", f"L1–{R['labels'][1]}"),
         ("02", "Split by star", "70 / 15 / 15, no star shared", rng("split")),
         ("03", "Prepare features", "Log, impute, scale, class weights", rng("prep")),
         ("04", "MLP + baselines", "Deep model on catalogue numbers", f"L{R['mlp'][0]}–{R['base'][1]}"),
         ("05", "CNN inputs", "Light-curve views + augmentation", rng("inputs")),
         ("06", "Train CNNs", "Slide-5 CNN and dual-view CNN", f"L{R['cnnA'][0]-2}–{len(CODE)}")]
flow = "".join(f"<div class='step'><div class='sn'>{a}</div><div class='st'>{b}</div><div class='sd'>{c}</div><div class='sl'>{d}</div></div>"
               + ("<div class='arrow'>→</div>" if i < 5 else "") for i, (a, b, c, d) in enumerate(steps))
S.append(slide("OVERVIEW", "What the training code does", f"""
<div class="flow">{flow}</div>
<div class="stats">
 <div class="stat"><b>15,737</b><span>labelled Kepler signals<br>train the MLP</span></div>
 <div class="stat"><b>1,400</b><span>real light curves<br>train the CNNs</span></div>
 <div class="stat"><b>3</b><span>deep models saved<br>to <code>models/retrained/</code></span></div>
 <div class="stat amber"><b>{C(CB)}</b><span>test ROC-AUC of the<br>dual-view CNN</span></div>
</div>""", 2))

# 3 — imports -----------------------------------------------------------------------
S.append(slide("STEP 01 · SETUP", "Libraries and reproducibility", f"""
<div class="two">{code(*R["imports"])}
<div class="exp">
<table class="t">
<tr><td><code>numpy</code>, <code>pandas</code></td><td>arrays and data tables</td></tr>
<tr><td><code>tensorflow.keras</code></td><td>builds and trains the neural networks</td></tr>
<tr><td><code>GroupShuffleSplit</code></td><td>train/val/test split that keeps each star together</td></tr>
<tr><td><code>SimpleImputer</code>, <code>StandardScaler</code></td><td>fill missing values, put features on one scale</td></tr>
<tr><td>LogReg, RandomForest, XGBoost</td><td>classical models to compare against</td></tr>
</table>
<div class="note"><b>SEED = 42</b> fixes the random choices: the split, weight initialisation and dropout. Lines 15–16 also make TensorFlow deterministic, so a rerun on the same kind of machine gives the same models. A different machine or library version can shift the numbers slightly.</div>
<p class="small">Line {L("os.makedirs")} creates the <code>models/retrained/</code> folder where the trained networks are saved. The app keeps using the published models in <code>models/</code>.</p>
</div></div>""", 3))

# 4 — features ------------------------------------------------------------------------
groups = [("Transit shape", "period · duration · depth · impact", "what the dip looks like"),
          ("Signal strength", "model_snr", "how clearly the dip stands out of the noise"),
          ("Implied planet", "prad · eqt", "radius and temperature the planet would have"),
          ("Host star", "steff · slogg · sradius", "temperature, gravity and size of the star"),
          ("Uncertainties", "every *_err column", "a badly fitted signal is often a false alarm"),
          ("Planet number", "plnt_num", "the order the signal was found in for that star")]
cards = "".join(f"<div class='fc'><div class='fh'>{a}</div><div class='fm'>{b}</div><div class='fd'>{c}</div></div>" for a, b, c in groups)
S.append(slide("STEP 01 · FEATURES", "The 21 input features", f"""
<div class="two">{code(*R["features"])}
<div class="exp"><div class="fgrid">{cards}</div>
<div class="note"><b>LOG_COLS</b> lists the columns whose values span many orders of magnitude (period 0.5 to 500 days, depth 10 to 100,000 ppm). They get log-compressed later so no single huge value dominates training.</div>
</div></div>""", 4))

# 5 — labels ------------------------------------------------------------------------
S.append(slide("STEP 01 · LABELS", "Joining features with NASA's labels", f"""
<div class="two">{code(*R["labels"])}
<div class="exp">
<ol class="ol">
<li><b>Line {L("raw = pd.read_csv")}:</b> <code>comment='#'</code> skips NASA's description header at the top of the CSV.</li>
<li><b>Line {L("raw.merge")}:</b> each signal is identified by <b>star id + planet number</b>, and the labels are joined on both.</li>
<li><b>Line {L(".isin(")}:</b> signals labelled <i>UNK</i> (unknown) are dropped.</li>
<li><b>Line {L("df['label']")}:</b> the binary target. Planet candidate = 1, everything else = 0.</li>
</ol>
<div class="labels">
 <div class="lb pc"><b>3,600</b>PC<br><span>planet candidate</span><em>→ 1</em></div>
 <div class="lb"><b>9,596</b>AFP<br><span>eclipsing binaries etc.</span><em>→ 0</em></div>
 <div class="lb"><b>2,541</b>NTP<br><span>noise / artefacts</span><em>→ 0</em></div>
</div>
<p class="small">Only 23 % are planets (class imbalance), handled in step 03.</p>
</div></div>""", 5))

# 6 — split -------------------------------------------------------------------------
S.append(slide("STEP 02 · SPLIT", "Train / validation / test, split by star", f"""
<div class="two">{code(*R["split"])}
<div class="exp">
<div class="bar"><div style="width:70%" class="b1">TRAIN 70%<span>learn weights</span></div><div style="width:15%" class="b2">VAL 15%<span>tune</span></div><div style="width:15%" class="b3">TEST 15%<span>score only</span></div></div>
<p><b>Two-stage split:</b> first 70 % of <i>stars</i> go to training and 30 % are held back (line {L("gss1 =")}). The held-back part is then halved into validation and test (line {L("gss2 =")}).</p>
<div class="note"><b>Why group by star?</b> One star can have several signals. If the same star were in both training and test, the model could memorise the star instead of learning what planets look like, and the test score would be inflated. <code>groups=frame.kepid</code> keeps every star in exactly one set.</div>
<p class="small">The same function is reused for the light-curve data (line {L("lc_tr, lc_va")}).</p>
</div></div>""", 6))

# 7 — prep --------------------------------------------------------------------------
S.append(slide("STEP 03 · PREPARATION", "Feature preparation and class weights", f"""
<div class="two">{code(*R["prep"])}
<div class="exp">
<div class="mini"><b>sign(x) · log(1 + |x|)</b> (line {L("np.log1p")})<br>compresses huge ranges, works for 0 and negative values, keeps the sign.</div>
<div class="mini"><b>SimpleImputer(median)</b><br>fills the few missing values with the column median.</div>
<div class="mini"><b>StandardScaler</b><br>gives every feature mean 0 and std 1, so the network trains evenly.</div>
<div class="note"><b>No data leakage:</b> <code>fit_transform</code> only on training data (line {L("Xtr = scaler")}). Validation and test just use <code>transform</code> (lines {L("Xva =")}–{L("Xte =")}), so they never influence the preprocessing.</div>
<div class="mini amberb"><b>Class weights</b> (line {L("cw = {0")})<br>planet weight = #non-planets ÷ #planets ≈ <b>3.4</b>. A missed planet costs about 3.4× more in the loss, which balances the 77 / 23 imbalance.</div>
</div></div>""", 7))

# 8 — MLP architecture --------------------------------------------------------------
layers_ = [("Input", "21 features", "in"), ("Dense 128 · ReLU", "+ BatchNorm + Dropout 0.3", "d"),
           ("Dense 64 · ReLU", "+ BatchNorm + Dropout 0.3", "d"), ("Dense 32 · ReLU", "", "d"),
           ("Dense 1 · Sigmoid", "P(planet) between 0 and 1", "out")]
stack = "".join(f"<div class='ly {c}'><b>{a}</b><span>{b}</span></div>" for a, b, c in layers_)
S.append(slide("STEP 04 · MLP", "Multi-layer perceptron on the catalogue features", f"""
<div class="three">{code(*R["mlp"])}
<div class="stack">{stack}</div>
<div class="exp">
<div class="mini"><b>Dense + ReLU</b><br>learn non-linear combinations of the features. ReLU = max(0, x).</div>
<div class="mini"><b>BatchNormalization</b><br>re-scales each layer's outputs, so training is faster and more stable.</div>
<div class="mini"><b>Dropout 0.3</b><br>randomly switches off 30 % of neurons each step, which stops the network memorising (overfitting).</div>
<div class="mini"><b>Sigmoid output</b><br>squashes the result to a probability.</div>
<div class="pill">13,953 parameters</div>
</div></div>""", 8))

# 9 — training settings -------------------------------------------------------------
S.append(slide("STEP 04 · TRAINING", "How the MLP is trained", f"""
<div class="two">{code(*R["train"])}
<div class="exp grid2">
<div class="mini"><b>Optimizer: Adam (lr 0.001)</b><br>adapts the step size for every weight. Reliable default.</div>
<div class="mini"><b>Loss: binary cross-entropy</b><br>−[y·log p + (1−y)·log(1−p)]. Punishes confident wrong answers.</div>
<div class="mini"><b>Metrics</b><br>AUC, precision and recall, not accuracy (accuracy misleads with imbalance).</div>
<div class="mini"><b>EarlyStopping (patience 15)</b><br>stops when validation AUC hasn't improved for 15 epochs and <i>restores the best weights</i>.</div>
<div class="mini"><b>ReduceLROnPlateau</b><br>halves the learning rate after 6 epochs without progress, for fine-tuning.</div>
<div class="mini"><b>fit()</b><br>up to 150 epochs, batches of 128, <code>class_weight=cw</code>, validated every epoch.</div>
<div class="note span2">Keras 3 note: <code>compile()</code> arguments must be passed <b>by name</b> (<code>optimizer=</code>, <code>loss=</code>, <code>metrics=</code>). Passing them by position caused our <i>loss_weights</i> error in Colab.</div>
</div></div>""", 9))

# 10 — baselines --------------------------------------------------------------------
S.append(slide("STEP 04 · BASELINES", "Classical models for a fair comparison", f"""
<div class="two">{code(*R["base"])}
<div class="exp">
<div class="bl"><b>Logistic Regression</b><span>A linear model, the simplest possible baseline.</span><em>ROC-AUC {T("Logistic Regression")}</em></div>
<div class="bl"><b>Random Forest</b><span>400 decision trees that vote. Captures non-linear rules.</span><em>ROC-AUC {T("Random Forest")}</em></div>
<div class="bl"><b>XGBoost</b><span>500 boosted trees, each fixing the previous one's errors. <code>scale_pos_weight</code> = our class weight.</span><em>ROC-AUC {T("XGBoost")}</em></div>
<div class="bl hi"><b>MLP (our deep model)</b><span>On par with the tree models. Recall {T(MLP, "Recall")} at precision {T(MLP, "Precision")}.</span><em>ROC-AUC {T(MLP)}</em></div>
<p class="small">All are trained on the <b>same features and the same star split</b>, so the comparison is fair (slide 8 of our proposal).</p>
</div></div>""", 10))

# 11 — CNN inputs -------------------------------------------------------------------
S.append(slide("STEP 05 · CNN INPUTS", "Light-curve views and augmentation", f"""
<div class="two">{code(*R["inputs"], 8.4)}
<div class="exp">
<div class="imgcard">{img('11_mean_views_by_class.png')}</div>
<div class="grid2">
<div class="mini"><b>Global view: 201 values</b><br>the whole orbit, phase-folded (line {L("G.append")}).</div>
<div class="mini"><b>Local view: 61 values</b><br>a close-up of the transit dip (line {L("L.append")}).</div>
<div class="mini"><b><code>[..., None]</code></b><br>adds a channel axis: (N, 201) becomes (N, 201, 1), the shape Conv1D expects.</div>
<div class="mini amberb"><b>Augmentation <code>[:, ::-1]</code></b><br>adds a time-reversed copy. Transits are symmetric, so 980 training stars give <b>1,960</b> examples.</div>
</div></div></div>""", 11))

# 12 — CNN slide 5 ------------------------------------------------------------------
walk = [("Input", "201 × 1", "–"), ("Conv1D 16, k=5", "201 × 16", "96"), ("MaxPool 3/2", "100 × 16", "–"),
        ("Conv1D 32, k=5", "100 × 32", "2,592"), ("MaxPool 3/2", "49 × 32", "–"), ("Flatten", "1,568", "–"),
        ("Dense 64 + Dropout", "64", "100,416"), ("Dense 1 · Sigmoid", "1", "65")]
rows = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in walk)
S.append(slide("STEP 06 · MODEL A", "The slide-5 1D CNN", f"""
<div class="two">{code(*R["cnnA"])}
<div class="exp">
<table class="t shape"><tr><th>Layer</th><th>Output shape</th><th>Params</th></tr>{rows}
<tr class="tot"><td>Total</td><td></td><td>103,169</td></tr></table>
<div class="grid2">
<div class="mini"><b>Conv1D(16, 5)</b><br>16 filters, each 5 time-steps wide, slide along the light curve and detect local shapes like the edges of a dip.</div>
<div class="mini"><b>padding='same'</b><br>keeps the length at 201. <b>MaxPool(3, 2)</b> halves it and keeps the strongest response.</div>
</div></div></div>""", 12))

# 13 — dual view --------------------------------------------------------------------
S.append(slide("STEP 06 · MODEL B", "Our extension: dual-view CNN", f"""
<div class="two">{code(*R["dual"], 8.4)}
<div class="exp">
<div class="towers">
 <div class="tw"><b>Global tower</b><span>201 → 100 → 49 → 24 steps<br>3 blocks · 16 / 32 / 64 filters</span><em>1,536 features</em></div>
 <div class="tw"><b>Local tower</b><span>61 → 30 → 14 steps<br>2 blocks · 16 / 32 filters</span><em>448 features</em></div>
</div>
<div class="merge">Concatenate → 1,984 → Dense 128 → Dense 64 → <b>P(planet)</b></div>
<div class="mini"><b><code>tower()</code></b> (lines {L("def tower")}–{L("return layers.Flatten()(x)")}) builds a stack of blocks. Each block is <i>two</i> Conv1D layers followed by a MaxPool, so it learns richer shapes before shrinking.</div>
<div class="note"><b>Why two views?</b> The global view shows the whole orbit (secondary eclipses, repeats). The local close-up shows whether the dip is <b>U-shaped (planet)</b> or <b>V-shaped (eclipsing binary)</b>. This design is based on Google and NASA's AstroNet (Shallue &amp; Vanderburg, 2018).</div>
<div class="pill">311,521 parameters</div>
</div></div>""", 13))

# 14 — compile_fit ------------------------------------------------------------------
S.append(slide("STEP 06 · TRAINING", "Training both CNNs", f"""
<div class="two">{code(*R["fit"], 8.6)}
<div class="exp">
<div class="imgcard">{img('13_cnn_dual_training_curves.png')}</div>
<div class="grid2">
<div class="mini"><b><code>compile_fit()</code></b><br>the same Adam + BCE + early-stopping recipe as the MLP, with batch size 32 and up to 80 epochs.</div>
<div class="mini amberb"><b><code>return model.fit(...)</code></b><br>returns the training history used for the curves above. Without <code>return</code> you get the <i>'NoneType' has no attribute 'history'</i> error.</div>
<div class="mini"><b>Model A</b> gets one input: <code>Gtr</code>.<br><b>Model B</b> gets a list: <code>[Gtr, Ltr]</code>.</div>
<div class="mini"><b><code>.save()</code></b> writes <code>.keras</code> files. The app doesn't use them: it loads the published models, trained the same way in Colab.</div>
</div></div></div>""", 14))

# 15 — results ----------------------------------------------------------------------
S.append(slide("RESULTS", "What the trained models achieved", f"""
<div class="res">
<div class="rstats">
 <div class="stat amber"><b>{C(CB)}</b><span>ROC-AUC · dual-view CNN<br>(BLS baseline: {C(BLS)})</span></div>
 <div class="stat"><b>{FA(CB)} vs {FA(BLS)}</b><span>false alarms on 210 test stars<br>CNN vs BLS</span></div>
 <div class="stat"><b>{C(CB, "F1")}</b><span>F1 · dual-view CNN<br>precision {C(CB, "Precision")} · recall {C(CB, "Recall")}</span></div>
 <div class="stat"><b>{C(CA)}</b><span>ROC-AUC · slide-5 CNN<br>MLP on CSV: {T(MLP)} (different test set)</span></div>
</div>
<div class="imgcard big">{img('15_cnn_vs_bls_roc_pr.png')}</div>
</div>""", 15))

# 16 — viva -------------------------------------------------------------------------
qa = [("Why a CNN with no images?", "A light curve is a 1D sequence where neighbouring values are related. Conv1D slides along time and learns the dip's shape wherever it appears."),
      ("Why split by star?", "So no star appears in both training and test. Otherwise the model could recognise stars instead of planets."),
      ("Why class weights?", "Only 23 % are planets. Weighting them ≈ 3.4× stops the model from just saying \"not a planet\"."),
      ("Why early stopping?", "It stops training when validation AUC stops improving and keeps the best weights, which prevents overfitting."),
      ("Why the flipped copies?", "A transit looks the same reversed in time, so flipping doubles the training data for free."),
      ("Why not accuracy?", "With 77 % non-planets, always answering \"no\" would already be 77 % accurate. AUC, precision and recall are honest.")]
qcards = "".join(f"<div class='qa'><b>{q}</b><span>{a}</span></div>" for q, a in qa)
S.append(slide("VIVA PREP", "Quick answers about the training code", f"<div class='qgrid'>{qcards}</div>", 16))

# ------------------------------------------------------------------------------------
pyg = HtmlFormatter(style="one-dark", cssclass="hl").get_style_defs(".hl")
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Model Training Code — Explained</title>
<style>
@page {{ size: 13.333in 7.5in; margin: 0; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ margin: 0; font-family: Calibri, 'Segoe UI', Arial, sans-serif; color: #E8EEF9; }}
code {{ font-family: Consolas, monospace; color: #37CFDA; font-size: .92em; }}
.slide {{ width: 13.333in; height: 7.5in; background: #0D1837; padding: .5in .6in; position: relative; overflow: hidden; page-break-after: always; }}
.kicker {{ font-size: 11pt; letter-spacing: .18em; color: #37CFDA; font-weight: 700; }}
h1 {{ font-family: Cambria, Georgia, serif; font-size: 30pt; margin: .04in 0 .22in; color: #fff; font-weight: 700; }}
.pg {{ position: absolute; right: .6in; bottom: .3in; font-size: 10pt; color: #647794; }}
.body {{ height: 5.75in; }}
.two {{ display: grid; grid-template-columns: 6.65in 1fr; gap: .35in; height: 100%; }}
.three {{ display: grid; grid-template-columns: 1.15fr .62fr 1fr; gap: .3in; height: 100%; }}
.code {{ background: #081028; border: 1px solid #22335F; border-radius: 10px; padding: .14in .14in; font-size: 8.8pt; align-self: start; max-height: 5.7in; overflow: hidden; }}
.code .hl {{ background: transparent !important; }}
.code pre {{ margin: 0; font-family: Consolas, 'Courier New', monospace; line-height: 1.42; white-space: pre-wrap; word-break: break-word; background: transparent !important; }}
.code .linenos {{ color: #4A5A80 !important; background: transparent !important; padding-right: 10px; }}
.exp {{ font-size: 13pt; line-height: 1.35; display: flex; flex-direction: column; gap: .12in; }}
.exp p {{ margin: 0; }}
.small {{ font-size: 11pt; color: #9FB0CF; }}
.note {{ background: #16274F; border-radius: 10px; padding: .12in .16in; font-size: 12pt; }}
.note b {{ color: #FFBE5C; }}
.mini {{ background: #13224A; border-radius: 9px; padding: .09in .13in; font-size: 11.5pt; line-height: 1.3; }}
.mini b {{ color: #fff; }}
.amberb {{ background: #2A2A3E; box-shadow: inset 0 0 0 1px #FFBE5C55; }}
.amberb b {{ color: #FFBE5C; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: .12in; }}
.exp.grid2 {{ display: grid; align-content: start; }}
.span2 {{ grid-column: span 2; }}
.t {{ border-collapse: collapse; width: 100%; font-size: 12pt; }}
.t td, .t th {{ padding: .06in .1in; border-bottom: 1px solid #22335F; text-align: left; }}
.t th {{ color: #37CFDA; font-size: 11pt; letter-spacing: .05em; }}
.t td:first-child {{ color: #CBDAF1; white-space: nowrap; }}
.shape td:last-child, .shape th:last-child {{ text-align: right; font-family: Consolas, monospace; }}
.shape td:nth-child(2) {{ font-family: Consolas, monospace; color: #37CFDA; }}
.shape .tot td {{ color: #FFBE5C; font-weight: 700; border-bottom: none; }}
.pill {{ align-self: flex-start; background: #37CFDA; color: #0D1837; font-weight: 700; border-radius: 99px; padding: .05in .2in; font-size: 12pt; }}
/* title */
.title {{ display: flex; flex-direction: column; justify-content: center; background: radial-gradient(circle at 78% 30%, #24407F 0%, #0D1837 55%); }}
.title::after {{ content: ''; position: absolute; right: 1.2in; top: 1.3in; width: 3.2in; height: 3.2in; border-radius: 50%;
   background: radial-gradient(circle at 35% 35%, #FFD98A, #FFBE5C 40%, #B9772A 100%); box-shadow: 0 0 120px #FFBE5C55; }}
.title::before {{ content: ''; position: absolute; right: 2.55in; top: 2.65in; width: .55in; height: .55in; border-radius: 50%; background: #0D1837; z-index: 2; }}
.tk {{ color: #37CFDA; letter-spacing: .25em; font-weight: 700; font-size: 13pt; }}
.tt {{ font-family: Cambria, Georgia, serif; font-size: 50pt; font-weight: 700; line-height: 1.05; margin: .15in 0; }}
.tt span {{ font-size: 30pt; color: #CBDAF1; font-weight: 400; font-style: italic; }}
.ts {{ font-size: 17pt; color: #CBDAF1; max-width: 7.2in; }}
.team {{ margin-top: .45in; font-size: 12.5pt; color: #9FB0CF; max-width: 7.6in; }}
.tag {{ margin-top: .2in; color: #FFBE5C; font-weight: 700; letter-spacing: .15em; font-size: 11pt; }}
/* overview */
.flow {{ display: flex; align-items: stretch; gap: .08in; margin-top: .15in; }}
.step {{ flex: 1; background: #13224A; border-radius: 12px; padding: .16in .14in; display: flex; flex-direction: column; gap: .05in; }}
.sn {{ font-size: 22pt; font-weight: 700; color: #37CFDA; font-family: Cambria, serif; }}
.st {{ font-size: 14pt; font-weight: 700; }}
.sd {{ font-size: 11.5pt; color: #B5C3DE; flex: 1; }}
.sl {{ font-family: Consolas, monospace; font-size: 10pt; color: #FFBE5C; }}
.arrow {{ align-self: center; color: #37CFDA; font-size: 18pt; }}
.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .25in; margin-top: .5in; }}
.stat {{ border-left: none; background: #0A1430; border: 1px solid #22335F; border-radius: 12px; padding: .18in .2in; }}
.stat b {{ display: block; font-family: Cambria, serif; font-size: 34pt; color: #37CFDA; line-height: 1; margin-bottom: .08in; }}
.stat span {{ font-size: 12pt; color: #B5C3DE; }}
.stat.amber b {{ color: #FFBE5C; }}
/* features */
.fgrid {{ display: grid; grid-template-columns: 1fr 1fr; gap: .1in; }}
.fc {{ background: #13224A; border-radius: 9px; padding: .09in .12in; }}
.fh {{ font-weight: 700; font-size: 12.5pt; }}
.fm {{ font-family: Consolas, monospace; font-size: 10pt; color: #37CFDA; }}
.fd {{ font-size: 11pt; color: #B5C3DE; }}
/* labels */
.ol {{ margin: 0; padding-left: .25in; font-size: 12.5pt; }} .ol li {{ margin-bottom: .05in; }}
.labels {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .12in; }}
.lb {{ background: #13224A; border-radius: 10px; padding: .1in .12in; font-size: 13pt; font-weight: 700; }}
.lb b {{ display: block; font-family: Cambria, serif; font-size: 24pt; color: #E8833A; }}
.lb.pc b {{ color: #37CFDA; }}
.lb span {{ font-weight: 400; font-size: 10.5pt; color: #B5C3DE; }}
.lb em {{ display: block; font-style: normal; color: #FFBE5C; margin-top: .04in; }}
/* split bar */
.bar {{ display: flex; height: .8in; border-radius: 10px; overflow: hidden; font-weight: 700; font-size: 12pt; }}
.bar div {{ display: flex; flex-direction: column; justify-content: center; padding-left: .1in; white-space: nowrap; font-size: 11pt; color: #0D1837; }}
.bar span {{ font-weight: 400; font-size: 10pt; }}
.b1 {{ background: #37CFDA; }} .b2 {{ background: #FFBE5C; }} .b3 {{ background: #4BBE96; }}
/* mlp stack */
.stack {{ display: flex; flex-direction: column; gap: .1in; justify-content: center; }}
.ly {{ background: #13224A; border-radius: 9px; padding: .1in .12in; text-align: center; position: relative; }}
.ly b {{ display: block; font-size: 12.5pt; }} .ly span {{ font-size: 10pt; color: #B5C3DE; }}
.ly.in {{ background: #22335F; }} .ly.out {{ background: #37CFDA; color: #0D1837; }} .ly.out span {{ color: #0D1837; }}
.ly:not(:last-child)::after {{ content: '↓'; position: absolute; left: 50%; bottom: -.16in; transform: translateX(-50%); color: #37CFDA; font-size: 11pt; z-index: 1; }}
/* baselines */
.bl {{ display: grid; grid-template-columns: 1.3in 1fr auto; gap: .12in; align-items: center; background: #13224A; border-radius: 9px; padding: .1in .14in; font-size: 11.5pt; }}
.bl b {{ font-size: 12.5pt; }} .bl span {{ color: #B5C3DE; }} .bl em {{ font-style: normal; font-family: Consolas, monospace; color: #37CFDA; font-size: 11pt; white-space: nowrap; }}
.bl.hi {{ box-shadow: inset 0 0 0 1.5px #FFBE5C; }} .bl.hi em {{ color: #FFBE5C; }}
/* images */
.imgcard {{ background: #fff; border-radius: 10px; padding: .06in; }}
.pic {{ width: 100%; display: block; border-radius: 6px; }}
/* dual */
.towers {{ display: grid; grid-template-columns: 1fr 1fr; gap: .12in; }}
.tw {{ background: #13224A; border-radius: 10px; padding: .1in .14in; font-size: 11.5pt; }}
.tw b {{ display: block; font-size: 13pt; color: #37CFDA; }} .tw span {{ color: #B5C3DE; display: block; }} .tw em {{ font-style: normal; color: #FFBE5C; font-weight: 700; }}
.merge {{ text-align: center; background: #22335F; border-radius: 10px; padding: .09in; font-size: 12pt; }}
.merge b {{ color: #37CFDA; }}
/* results */
.res {{ display: grid; grid-template-columns: 1fr 1.55fr; gap: .35in; height: 100%; align-items: start; }}
.rstats {{ display: grid; grid-template-columns: 1fr; gap: .14in; }}
.rstats .stat {{ padding: .12in .18in; }} .rstats .stat b {{ font-size: 28pt; }}
.imgcard.big {{ margin-top: .1in; }}
/* viva */
.qgrid {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: .22in; margin-top: .1in; }}
.qa {{ background: #13224A; border-radius: 12px; padding: .2in .2in; min-height: 2.25in; }}
.qa b {{ display: block; color: #FFBE5C; font-family: Cambria, serif; font-size: 16pt; margin-bottom: .1in; }}
.qa span {{ font-size: 13pt; line-height: 1.38; color: #DDE6F5; }}
{pyg}
</style></head><body>{''.join(S)}</body></html>"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                "--print-to-pdf=" + OUT_PDF, "file:///" + OUT_HTML.replace(os.sep, "/")],
               check=True, capture_output=True, timeout=180)
print("PDF:", OUT_PDF, os.path.getsize(OUT_PDF) // 1024, "KB")
