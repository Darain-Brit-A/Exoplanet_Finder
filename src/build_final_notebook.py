"""
Builds Exoplanet_Finder_Final.ipynb: a single, self-contained, fully commented notebook.

Workflow
  1. python src/build_final_notebook.py            -> notebook without outputs, run it in Colab
  2. save the executed copy to colab_run/Exoplanet_Finder_Final.ipynb and the results to screenshots/
  3. python src/build_final_notebook.py            -> same code, REAL outputs from step 2, and
                                                      every [[number]] in the text filled from screenshots/
"""
import os
import re

import nbformat as nbf
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "screenshots")
EXECUTED = os.path.join(ROOT, "colab_run", "Exoplanet_Finder_Final.ipynb")

# ---- numbers quoted in the text, read from the result files ----
_t = pd.read_csv(os.path.join(RES, "tabular_test_metrics.csv"), index_col=0)
_l = pd.read_csv(os.path.join(RES, "lightcurve_test_metrics.csv"), index_col=0)
_r = pd.read_csv(os.path.join(RES, "ranked_candidates_test.csv"), index_col=0)
V = {}
for key, frame, row in [("mlp", _t, "MLP (deep)"), ("lr", _t, "Logistic Regression"), ("rf", _t, "Random Forest"),
                        ("xgb", _t, "XGBoost"), ("bls", _l, "BLS SNR (baseline)"), ("a", _l, "CNN – slide 5"),
                        ("b", _l, "CNN – dual view")]:
    for short, col in [("p", "Precision"), ("r", "Recall"), ("f", "F1"), ("auc", "ROC_AUC"), ("ap", "PR_AUC")]:
        V[f"{key}.{short}"] = f"{frame.loc[row, col]:.3f}"
    if "False alarms" in frame:
        V[f"{key}.fa"] = str(int(frame.loc[row, "False alarms"]))
V["cut"] = f"{100 * (1 - int(V['b.fa']) / int(V['bls.fa'])):.0f}"
for k in (10, 25, 50, 100):
    V[f"p{k}"] = f"{100 * (_r.head(k)['true label'] == 'PC').mean():.0f}"
_neg = _r[_r["true label"] != "PC"]
for kind in ("AFP", "NTP"):
    g = _neg[_neg["true label"] == kind]
    V[f"{kind}.bls"] = f"{100 * (g.bls_snr >= _l.loc['BLS SNR (baseline)', 'threshold']).mean():.0f}"
    V[f"{kind}.cnn"] = f"{100 * (g['P(planet)'] >= _l.loc['CNN – dual view', 'threshold']).mean():.0f}"
_ci = os.path.join(RES, "bootstrap_ci.csv")
if os.path.exists(_ci):
    for name, r in pd.read_csv(_ci, index_col=0).iterrows():
        key = {"BLS SNR (baseline)": "bls", "CNN – slide 5": "a", "CNN – dual view": "b"}.get(name, "diff")
        V[f"{key}.ci"] = f"{r['low']:.3f} to {r['high']:.3f}"

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    text = re.sub(r"\[\[([\w.]+)\]\]", lambda m: V.get(m.group(1), "(run notebook)"), text)
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


_done = {}
if os.path.exists(EXECUTED):
    for c in nbf.read(EXECUTED, 4).cells:
        if c.cell_type == "code":
            _done[c.source.strip()] = c


def _clean(o):
    """Keep text, table and image outputs; drop Colab's own buttons and scripts around tables."""
    if "data" in o:
        o.data = {k: v for k, v in o.data.items() if k in ("text/plain", "text/html", "image/png")}
        if "text/html" in o.data:
            table = re.search(r"<table.*?</table>", "".join(o.data["text/html"]), re.S)
            if table:
                o.data["text/html"] = table.group(0)
    return o


def code(src):
    c = nbf.v4.new_code_cell(src.strip())
    if src.strip() in _done:                       # attach the real output of the identical cell
        c.outputs = [_clean(o) for o in _done[src.strip()].outputs]
        c.execution_count = _done[src.strip()].execution_count
    cells.append(c)


# =====================================================================================
md(r"""
# 🔭 Deep Learning Exoplanet Finder
## Detecting planets from starlight with a 1D CNN
**CIA 1 · Component 1**

**Team:** Abel Alexander [2462004] · Annmarie Vinish [2462041] · Darain Brit A. [2462060] · Praveen Kumar Reddy [2462066]

---

### What this notebook does
When a planet passes in front of its star, the star looks slightly dimmer. That event is called a **transit**. NASA's Kepler telescope recorded the brightness of about 150,000 stars, and its software flagged **20,367 possible transit signals**, called *Threshold-Crossing Events* or **TCEs**. Most of them are **not** planets. They are eclipsing binary stars, star spots or instrument noise.

**Goal:** build a deep learning model that gives every signal a **probability of being a planet**, so astronomers can check the most promising ones first.

| Slide | Notebook section |
|---|---|
| 04 Data source, labels, split **by star** | §1, §2 |
| 05 1D CNN architecture | §5 |
| 06 Signal preparation (outliers → flatten → normalise → windows) | §4 |
| 07 Train / validate / test once · Precision, Recall, ROC-AUC · BLS baseline | §3, §6 |
| 08 Class imbalance, false alarms, fair comparison | §3, §6 |
| 09 Ranked candidate list + human-checkable evidence | §7 |

### Final results (held-out test stars)
| Model | Data | Precision | Recall | F1 | ROC-AUC | False alarms |
|---|---|---|---|---|---|---|
| BLS baseline (classical) | light curves | [[bls.p]] | [[bls.r]] | [[bls.f]] | [[bls.auc]] | [[bls.fa]] |
| CNN, slide-5 architecture | light curves | [[a.p]] | [[a.r]] | [[a.f]] | [[a.auc]] | [[a.fa]] |
| **CNN, dual view (ours)** | light curves | **[[b.p]]** | **[[b.r]]** | **[[b.f]]** | **[[b.auc]]** | **[[b.fa]]** |
| MLP (deep) | catalogue CSV | [[mlp.p]] | [[mlp.r]] | [[mlp.f]] | [[mlp.auc]] | – |
| XGBoost | catalogue CSV | [[xgb.p]] | [[xgb.r]] | [[xgb.f]] | [[xgb.auc]] | – |

The two halves of the table use **different test sets** (210 light-curve signals, half planets; about 2,400 catalogue signals, a quarter planets), so compare models within a half, not across.

> ⚠️ The model **supports candidate screening; it does not confirm a planet.**

*The outputs under the cells are from our Google Colab run of this exact notebook.*
""")

md(r"""
### ▶️ How to run on Google Colab
1. Open this notebook in Colab, click the **folder icon** on the left, and upload `q1_q17_dr24_tce_2026.11.22_04.41.55.csv`.
2. *Runtime → Run all*. Nothing else is needed: the labels and light curves are downloaded from NASA by the notebook. A CPU runtime is enough.
3. At the end, download `exoplanet_results.zip` from the same folder panel (charts, metrics, models).

On a normal computer, open this notebook inside the project folder and *Run all*.
""")

code(r"""
# ---------------------------------------------------------------
# 0. SETUP: libraries, input CSV and NASA labels
# ---------------------------------------------------------------
import os, sys

IN_COLAB = 'google.colab' in sys.modules          # True when running on Colab

TCE_CSV   = 'q1_q17_dr24_tce_2026.11.22_04.41.55.csv'
LABEL_CSV = 'data/dr24_labels.csv'
LABEL_URL = ('https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,tce_plnt_num,'
             'av_training_set,av_pred_class+from+q1_q17_dr24_tce&format=csv')

if IN_COLAB:
    !pip -q install astropy xgboost                # astronomy + gradient-boosting libraries

assert os.path.exists(TCE_CSV), f'Upload {TCE_CSV} to the working folder first'
os.makedirs('data', exist_ok=True)
if not os.path.exists(LABEL_CSV):                  # NASA's vetting labels
    !curl -sS -L "$LABEL_URL" -o "$LABEL_CSV"

print('Working directory:', os.getcwd())
""")

# =====================================================================================
md(r"""
## Libraries used
| Library | Used for |
|---|---|
| `numpy`, `pandas` | numerical arrays and data tables |
| `matplotlib`, `seaborn` | plots |
| `scikit-learn` | star-level split, scaling, classical baselines, metrics |
| `xgboost` | gradient-boosted trees baseline |
| `tensorflow / keras` | the deep learning models (MLP and 1D CNNs) |
| `astropy` | reading Kepler FITS files and the **BLS** transit search |
| `scipy` | running-median filter used to flatten light curves |
""")

code(r"""
import json, re, subprocess, tempfile, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings('ignore')                 # keep the output readable
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'          # hide TensorFlow start-up messages

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# scikit-learn: splitting, preprocessing, classical models, metrics
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve,
                             confusion_matrix)
from xgboost import XGBClassifier

# deep learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# astronomy
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

# ---- reproducibility: same random numbers every run ----
SEED = 42
keras.utils.set_random_seed(SEED)              # seeds Python, NumPy and TensorFlow
tf.config.experimental.enable_op_determinism() # same result on every run of the same machine type

# ---- output folders ----
FIG = 'screenshots'                     # every plot is saved here as a PNG
os.makedirs(FIG, exist_ok=True)
os.makedirs('models', exist_ok=True)    # trained models are saved here
os.makedirs('data/lightcurves', exist_ok=True)

sns.set_theme(style='whitegrid', context='notebook')
PAL = {'Planet candidate': '#2a7de1', 'False positive': '#e8833a'}   # consistent class colours

def save(name):
    # Tidy the layout, save the current figure into screenshots/, and display it.
    plt.tight_layout()
    plt.savefig(f'{FIG}/{name}.png', dpi=130, bbox_inches='tight')
    plt.show()

print('TensorFlow', tf.__version__)
""")

# =====================================================================================
md(r"""
## 1. Data source and labels (slide 4)

**Features:** `q1_q17_dr24_tce_2026.11.22_04.41.55.csv` comes from the NASA Exoplanet Archive. It is the Kepler Q1–Q17 **DR24 TCE** table, with one row per signal. Its columns describe the fitted transit and the host star:

| Column | Meaning |
|---|---|
| `tce_period` | orbital period (days): time between dips |
| `tce_depth` | transit depth (ppm): how much light is blocked |
| `tce_duration` | transit duration (hours) |
| `tce_model_snr` | signal-to-noise ratio of the transit fit |
| `tce_impact` | impact parameter: how centrally the planet crosses the star |
| `tce_prad` | implied planet radius (Earth radii) |
| `tce_eqt` | implied equilibrium temperature of the planet (K) |
| `tce_steff`, `tce_slogg`, `tce_sradius` | host star temperature, surface gravity, radius |
| `*_err` | uncertainty of each value |

**Labels:** the CSV has no "is it a planet?" column. We downloaded NASA's official DR24 vetting labels (`av_training_set`) from the same archive into `data/dr24_labels.csv`:

* **PC**, planet candidate → **1**
* **AFP**, astrophysical false positive (mainly eclipsing binaries) → **0**
* **NTP**, non-transiting phenomenon (noise, instrument artefacts) → **0**
* **UNK**, unknown → removed

Label download link (TAP API):
`https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,tce_plnt_num,av_training_set,av_pred_class+from+q1_q17_dr24_tce&format=csv`
""")

code(r"""
# The 21 input features for the catalogue models. The uncertainty (_err) columns are kept on
# purpose: a badly constrained fit is itself a typical sign of a false positive.
FEATURES = ['tce_period', 'tce_period_err', 'tce_time0bk_err', 'tce_impact', 'tce_impact_err',
            'tce_duration', 'tce_duration_err', 'tce_depth', 'tce_depth_err', 'tce_model_snr',
            'tce_prad', 'tce_prad_err', 'tce_eqt', 'tce_eqt_err', 'tce_steff', 'tce_steff_err',
            'tce_slogg', 'tce_slogg_err', 'tce_sradius', 'tce_sradius_err', 'tce_plnt_num']

# Lines starting with '#' in the NASA file are a description header, so we skip them
raw = pd.read_csv(TCE_CSV, comment='#')
lab = pd.read_csv(LABEL_CSV)

# Join features and labels on (star id, planet number), which together identify one signal
df = raw.merge(lab, on=['kepid', 'tce_plnt_num'], how='inner')
df = df[df.av_training_set.isin(['PC', 'AFP', 'NTP'])].reset_index(drop=True)   # drop UNK
df['label'] = (df.av_training_set == 'PC').astype(int)                          # PC=1, else 0
df['Class'] = df.label.map({1: 'Planet candidate', 0: 'False positive'})        # readable name

print('Raw TCE rows      :', raw.shape)
print('Labelled TCE rows :', df.shape, '| unique stars:', df.kepid.nunique())
display(df.av_training_set.value_counts().rename('count').to_frame())
display(df[FEATURES].describe().T.round(3))
""")

md(r"""
### 1.1 Class distribution
Only **23 %** of signals are planet candidates. A model that always answered "not a planet" would already be 77 % *accurate*. That's why we never judge on accuracy and use **precision, recall, ROC-AUC and PR-AUC** instead (slide 8).
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# left: the three original NASA labels
df.av_training_set.value_counts().plot.bar(ax=ax[0], color=['#e8833a', '#2a7de1', '#c44e52'])
ax[0].set_title('DR24 vetting labels'); ax[0].set_ylabel('TCEs'); ax[0].tick_params(axis='x', rotation=0)

# right: the binary target we actually train on
df.Class.value_counts().plot.pie(ax=ax[1], autopct='%1.1f%%',
                                 colors=[PAL['False positive'], PAL['Planet candidate']])
ax[1].set_ylabel(''); ax[1].set_title('Binary target — class imbalance (slide 8)')
save('01_class_distribution')
""")

md(r"""
### 1.2 Feature distributions: what separates planets from false alarms?
Histograms per class on a log scale. Planet candidates have **smaller depths and radii** (real planets are small compared with their star). False positives reach very large depths, which is typical of eclipsing *stars*.
""")

code(r"""
cols = ['tce_period', 'tce_depth', 'tce_duration', 'tce_model_snr', 'tce_prad', 'tce_impact']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for a, c in zip(axes.ravel(), cols):
    d = df[[c, 'Class']].copy()
    d = d[d[c] > 0]                                   # log scale needs positive values
    sns.histplot(d, x=c, hue='Class', log_scale=(c != 'tce_impact'), bins=50, stat='density',
                 common_norm=False,                   # normalise each class separately
                 element='step', palette=PAL, ax=a)
    a.set_title(c)
save('02_feature_distributions')
""")

code(r"""
# Spearman (rank) correlation is robust to the heavy-tailed, skewed astronomy values
plt.figure(figsize=(11, 9))
corr = df[FEATURES + ['label']].corr(method='spearman')
sns.heatmap(corr, cmap='coolwarm', center=0, square=True, cbar_kws={'shrink': .7})
plt.title('Spearman correlation of TCE features with the label')
save('03_correlation_heatmap')
""")

code(r"""
# The period–radius plane: an astronomer's favourite diagnostic plot.
# Objects with "planet radius" > ~20 Earth radii are physically too large to be planets,
# so they are almost always eclipsing binary stars.
fig, ax = plt.subplots(figsize=(9, 6))
d = df[(df.tce_period > 0) & (df.tce_prad > 0)]
for k, g in d.groupby('Class'):
    ax.scatter(g.tce_period, g.tce_prad, s=4, alpha=.35, label=k, color=PAL[k])
ax.set(xscale='log', yscale='log', xlabel='Orbital period [days]', ylabel='Planet radius [Earth radii]',
       title='Period–radius plane: false positives dominate large "planets" (eclipsing binaries)')
ax.axhline(1, ls=':', c='k'); ax.text(0.3, 1.1, 'Earth', fontsize=9)
ax.legend(markerscale=4)
save('04_period_radius')
""")

# =====================================================================================
md(r"""
## 2. Train / validation / test split **by star** (slide 4)

One star can host several signals. If signals from the same star landed in both the training and the test set, the model could recognise **the star** instead of learning what a planet looks like, and the test score would be too optimistic.

`GroupShuffleSplit` with `groups = kepid` puts every star in **exactly one** split:
**70 % train → 15 % validation → 15 % test.**
""")

code(r"""
def star_split(frame, seed=SEED):
    # Split a dataframe 70/15/15 so that no star (kepid) appears in more than one part.
    groups = frame.kepid.values
    # step 1: 70 % of stars for training, 30 % held back
    tr, tmp = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
                   .split(frame, groups=groups))
    rest = frame.iloc[tmp]
    # step 2: split the held-back 30 % in half → 15 % validation, 15 % test
    va, te = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
                  .split(rest, groups=rest.kepid))
    return frame.iloc[tr], rest.iloc[va], rest.iloc[te]

tr_df, va_df, te_df = star_split(df)
for n, d in [('train', tr_df), ('val', va_df), ('test', te_df)]:
    print(f'{n:5s}: {len(d):6d} TCEs  {d.kepid.nunique():5d} stars  planet rate={d.label.mean():.3f}')

# safety check: no star is shared between the splits
assert not (set(tr_df.kepid) & set(te_df.kepid)) and not (set(tr_df.kepid) & set(va_df.kepid))
print('✔ no star overlaps between splits')
""")

md(r"""
### 2.1 Feature preparation
* **Log transform:** period, depth, SNR and similar values span many orders of magnitude (0.5 to 500 days, 10 to 100,000 ppm). `sign(x)·log(1+|x|)` compresses them so the network trains stably.
* **Median imputation:** fills the few missing values.
* **Standard scaling:** every feature gets mean 0 and std 1.
* The imputer and scaler are **fitted on training data only**, so no information leaks from the test set.
* **Class weights:** a missed planet costs about 3.4 times more in the loss, which counters the 23 % / 77 % imbalance.
""")

code(r"""
LOG_COLS = ['tce_period', 'tce_depth', 'tce_model_snr', 'tce_prad', 'tce_duration', 'tce_depth_err',
            'tce_prad_err', 'tce_period_err', 'tce_time0bk_err', 'tce_duration_err', 'tce_impact_err']

def prep_X(d):
    # Return the feature matrix with heavy-tailed columns log-compressed.
    X = d[FEATURES].copy()
    for c in LOG_COLS:
        X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X.values.astype('float32')

imputer, scaler = SimpleImputer(strategy='median'), StandardScaler()
Xtr = scaler.fit_transform(imputer.fit_transform(prep_X(tr_df)))   # fit on TRAIN only
Xva = scaler.transform(imputer.transform(prep_X(va_df)))           # just apply to val
Xte = scaler.transform(imputer.transform(prep_X(te_df)))           # just apply to test
ytr, yva, yte = tr_df.label.values, va_df.label.values, te_df.label.values

joblib.dump({'imputer': imputer, 'scaler': scaler}, 'models/tce_preprocessor.joblib')  # used by app.py

# class weight for planets = (#negatives / #positives) → both classes contribute equally
cw = {0: 1.0, 1: (ytr == 0).sum() / (ytr == 1).sum()}
print('class weights (imbalance handling):', {k: round(v, 2) for k, v in cw.items()})
""")

# =====================================================================================
md(r"""
## 3. Deep model on the catalogue features: MLP, plus classical baselines

We start with the data we were given. A **multi-layer perceptron (MLP)** learns from the 21 numbers that describe each signal.

| Layer | Purpose |
|---|---|
| Dense 128 → 64 → 32, **ReLU** | learn non-linear combinations of the features |
| **BatchNormalization** | keeps each layer's inputs well-scaled, so training is faster and more stable |
| **Dropout 0.3** | randomly switches off 30 % of neurons while training, to prevent overfitting |
| Dense 1, **Sigmoid** | outputs P(planet) between 0 and 1 |

**Loss:** binary cross-entropy. **Optimizer:** Adam (learning rate 0.001).
**Callbacks:**
* *EarlyStopping* stops when validation AUC hasn't improved for 15 epochs and restores the best weights.
* *ReduceLROnPlateau* halves the learning rate when progress stalls.
""")

code(r"""
def build_mlp(n_in):
    m = keras.Sequential([
        layers.Input((n_in,)),
        layers.Dense(128, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(64,  activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(32,  activation='relu'),
        layers.Dense(1,   activation='sigmoid'),        # probability of "planet"
    ], name='TCE_MLP')
    # NOTE: Keras 3 → always pass optimizer / loss / metrics as KEYWORD arguments
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss='binary_crossentropy',
              metrics=[keras.metrics.AUC(name='auc'),
                       keras.metrics.Precision(name='precision'),
                       keras.metrics.Recall(name='recall')])
    return m

mlp = build_mlp(Xtr.shape[1])
mlp.summary()

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=6),
]
hist_mlp = mlp.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=150, batch_size=128,
                   class_weight=cw,             # imbalance handling
                   callbacks=callbacks, verbose=2)
mlp.save('models/tce_mlp.keras')
""")

code(r"""
def plot_history(h, title, name):
    # Plot training vs validation loss, AUC and recall for each epoch.
    H = h.history
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for a, k in zip(ax, ['loss', 'auc', 'recall']):
        a.plot(H[k], label='train')
        a.plot(H['val_' + k], label='validation')
        a.set_title(f'{title}: {k}'); a.set_xlabel('epoch'); a.legend()
    save(name)

plot_history(hist_mlp, 'MLP', '05_mlp_training_curves')
""")

md(r"""
### 3.1 Classical baselines (fair comparison, slide 8)
The same features and the same star split are used for:
* **Logistic Regression:** a linear model, the simplest baseline.
* **Random Forest:** 400 decision trees that vote.
* **XGBoost:** gradient-boosted trees, usually the strongest model on tabular data.

All of them use class balancing. Metrics are computed on the **test stars** at threshold 0.5.
""")

code(r"""
baselines = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight='balanced',
                                            n_jobs=-1, random_state=SEED),
    'XGBoost': XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=cw[1], eval_metric='auc',
                             random_state=SEED, n_jobs=-1),
}

scores_te = {'MLP (deep)': mlp.predict(Xte, verbose=0).ravel()}   # P(planet) on test stars
for name, model in baselines.items():
    model.fit(Xtr, ytr)
    scores_te[name] = model.predict_proba(Xte)[:, 1]

def metrics(y, s, thr=0.5):
    # Precision / Recall / F1 at a threshold, plus threshold-free ROC-AUC and PR-AUC.
    p = (s >= thr).astype(int)
    return dict(Precision=precision_score(y, p),      # of predicted planets, how many are real?
                Recall=recall_score(y, p),            # of real planets, how many did we find?
                F1=f1_score(y, p),                    # balance of the two
                ROC_AUC=roc_auc_score(y, s),          # separation across all thresholds
                PR_AUC=average_precision_score(y, s)) # area under precision-recall curve

tab_results = pd.DataFrame({n: metrics(yte, s) for n, s in scores_te.items()}).T.round(4)
tab_results.to_csv('screenshots/tabular_test_metrics.csv')
display(tab_results)
""")

md(r"""
**Result (test stars):** ROC-AUC is [[mlp.auc]] for the MLP, [[xgb.auc]] for XGBoost, [[rf.auc]] for Random Forest and [[lr.auc]] for Logistic Regression. The deep model is on par with the tree ensembles, not better, which is common for tabular data. The MLP's recall is [[mlp.r]] at precision [[mlp.p]]: the class weights push it to say "planet" more readily.
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for n, s in scores_te.items():
    f, t, _ = roc_curve(yte, s)
    ax[0].plot(f, t, label=f'{n} ({roc_auc_score(yte, s):.3f})')
    p, r, _ = precision_recall_curve(yte, s)
    ax[1].plot(r, p, label=f'{n} ({average_precision_score(yte, s):.3f})')
ax[0].plot([0, 1], [0, 1], 'k:')                                  # random-guess line
ax[0].set(title='ROC — held-out test stars', xlabel='FPR', ylabel='TPR'); ax[0].legend()
ax[1].set(title='Precision–Recall — test stars', xlabel='Recall', ylabel='Precision'); ax[1].legend()

cm = confusion_matrix(yte, scores_te['MLP (deep)'] >= 0.5)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[2],
            xticklabels=['FP', 'Planet'], yticklabels=['FP', 'Planet'])
ax[2].set(title='MLP confusion matrix (thr 0.5)', xlabel='Predicted', ylabel='Actual')
save('06_tabular_roc_pr_confusion')
""")

code(r"""
# Which features matter most? (XGBoost 'gain' importance)
imp = pd.Series(baselines['XGBoost'].feature_importances_, index=FEATURES).sort_values()
imp.plot.barh(figsize=(8, 7), color='#2a7de1')
plt.title('XGBoost feature importance (gain)')
save('07_feature_importance')
""")

md(r"""
**Interpretation:** `tce_eqt` (equilibrium temperature) is the most useful feature. A very hot "planet" means a very short orbit around a large or hot star, and that region is dominated by eclipsing binaries and contact binaries. Next come planet radius and SNR: objects too large to be planets, and very weak signals, are usually false positives.

**Limitation:** these catalogue numbers only *summarise* the dip. To see the dip's **shape**, we need the light curve itself, which leads to the CNN.
""")

# =====================================================================================
md(r"""
## 4. Light-curve signal preparation (slide 6)

The CSV only contains *fitted numbers*. The CNN needs the **brightness time series**. We download the real Kepler light curves (PDCSAP flux) from NASA's **MAST** archive: `https://archive.stsci.edu/missions/kepler/lightcurves/`.

**Subset:** 1,400 labelled signals (**700 planet candidates, 700 false positives**). There is one signal per star, the period is under 120 days, and we use 4 quarters (about one year) of data per star. This keeps the download laptop-sized while still giving at least 3 transits per signal.

**The five preprocessing steps from slide 6:**
1. **Raw light curve:** load PDCSAP flux, drop flagged cadences, divide each quarter by its median.
2. **Remove outliers:** robust 5σ clip (median ± MAD) of *upward* spikes such as flares and cosmic rays. Downward points are kept so the transit isn't deleted.
3. **Flatten trend:** a ~3-day running median, computed with the transit **masked out**, is divided out. This removes star-spot and instrument drift.
4. **Normalise:** median → 0, transit minimum → −1, so every star has the same scale and the CNN focuses on *shape*.
5. **Create windows:** phase-fold on the period so all transits stack up, then bin into:
   * a **global view** of 201 bins (the whole orbit)
   * a **local view** of 61 bins (± 2 transit durations, a close-up of the dip)

**BLS baseline (slide 7):** for every signal we also compute the **Box Least Squares** transit signal-to-noise at the catalogued period. BLS is the classical transit-search method.
""")

code(r"""
# ---------- 4a. Downloading from NASA MAST ----------
MAST = 'https://archive.stsci.edu/missions/kepler/lightcurves'
N_QUARTERS = 4                       # ≈ 1 year of Kepler data per star
GLOBAL_BINS, LOCAL_BINS = 201, 61    # lengths of the two CNN input windows

def curl(url, out=None, timeout=90):
    # Download a URL with the system curl (more robust than Python SSL on some machines).
    cmd = ['curl', '-sS', '-f', '--retry', '3', '-m', str(timeout), url]
    if os.name == 'nt':
        cmd.insert(1, '--ssl-no-revoke')     # Windows only: skip certificate-revocation check
    if out:
        cmd += ['-o', out]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors='ignore')[:200])
    return r.stdout

def load_star(kepid, tmpdir):
    # Download N_QUARTERS quarters of a star's light curve. Returns (time, normalised flux).
    s = f'{int(kepid):09d}'                              # MAST uses 9-digit, zero-padded ids
    base = f'{MAST}/{s[:4]}/{s}/'                        # folder: first 4 digits / full id
    files = sorted(set(re.findall(r'kplr\d+-\d+_llc\.fits', curl(base).decode(errors='ignore'))))
    if not files:
        raise RuntimeError('no light curves')
    mid = max(0, len(files) // 2 - N_QUARTERS // 2)      # take quarters from mid-mission
    ts, fs = [], []
    for f in files[mid:mid + N_QUARTERS]:
        path = os.path.join(tmpdir, f)
        curl(base + f, path)
        with fits.open(path, memmap=False) as h:          # FITS = astronomy file format
            d = h[1].data
            t  = np.array(d['TIME'], float)               # time in BKJD (days)
            fl = np.array(d['PDCSAP_FLUX'], float)        # systematics-corrected flux
            q  = np.array(d['SAP_QUALITY'])               # quality flag (0 = good)
        os.remove(path)                                   # keep disk usage small
        good = np.isfinite(t) & np.isfinite(fl) & (q == 0)
        t, fl = t[good], fl[good]
        if len(fl) < 100:
            continue
        ts.append(t)
        fs.append(fl / np.nanmedian(fl))                  # STEP 1: per-quarter normalisation
    if not ts:
        raise RuntimeError('empty light curve')
    return np.concatenate(ts), np.concatenate(fs)
""")

code(r"""
# ---------- 4b. Preprocessing: outliers → flatten → normalise → windows ----------
def preprocess(t, f, period, t0, dur_days):
    # phase = time since the nearest transit centre, in days (transit sits at phase 0)
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) < 1.5 * dur_days

    # STEP 2 — remove upward outliers with a robust sigma clip (MAD = median absolute deviation)
    med = np.median(f)
    mad = 1.4826 * np.median(np.abs(f - med))             # 1.4826·MAD ≈ standard deviation
    keep = f < med + 5 * mad
    t, f, phase, in_transit = t[keep], f[keep], phase[keep], in_transit[keep]

    # STEP 3 — flatten: running median (~3 days) with in-transit points replaced by
    # interpolation, so the trend does not "eat" the transit
    f_oot = f.copy()
    if (~in_transit).sum() > 10:
        f_oot[in_transit] = np.interp(t[in_transit], t[~in_transit], f[~in_transit])
    trend = median_filter(f_oot, size=145, mode='nearest')   # 145 cadences × 29.4 min ≈ 3 days
    flat = f / trend
    return t, flat, phase

def bin_view(phase, flux, lo, hi, nbins):
    # STEP 5 — median-bin the phase-folded light curve into a fixed-length vector.
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(phase, edges) - 1
    view = np.full(nbins, np.nan)
    for b in range(nbins):
        sel = idx == b
        if sel.any():
            view[b] = np.median(flux[sel])
    good = np.isfinite(view)
    if good.sum() < 3:
        raise RuntimeError('too few bins')
    view[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), view[good])  # fill gaps
    return view

def normalise(view):
    # STEP 4 — median → 0 and deepest point → −1 (same scale for every star).
    v = view - np.median(view)
    depth = -v.min()
    return v / depth if depth > 0 else v
""")

code(r"""
# ---------- 4c. One complete signal: download → preprocess → views → BLS ----------
def process_tce(row, tmpdir):
    out_path = f'data/lightcurves/{int(row.kepid)}_{int(row.tce_plnt_num)}.npz'
    if os.path.exists(out_path):                # already processed → skip (resumable)
        return out_path
    t, f = load_star(row.kepid, tmpdir)
    period, t0, dur = row.tce_period, row.tce_time0bk, row.tce_duration / 24.0   # hours → days
    t, flat, phase = preprocess(t, f, period, t0, dur)

    gview = normalise(bin_view(phase, flat, -0.5 * period, 0.5 * period, GLOBAL_BINS))  # whole orbit
    lview = normalise(bin_view(phase, flat, -2 * dur, 2 * dur, LOCAL_BINS))             # close-up

    # BLS baseline: transit depth / its uncertainty at the catalogued period and duration
    noise = 1.4826 * np.median(np.abs(flat - np.median(flat)))
    bls = BoxLeastSquares(t, flat, dy=np.full_like(flat, max(noise, 1e-6)))
    stats = bls.compute_stats(period, dur, t0)
    depth, depth_err = stats['depth']
    bls_snr = depth / depth_err if depth_err > 0 else 0.0
    odd, even = stats['depth_odd'][0], stats['depth_even'][0]   # binaries often differ odd/even

    np.savez_compressed(out_path,
        global_view=gview.astype(np.float32), local_view=lview.astype(np.float32),
        bls_snr=np.float32(bls_snr), bls_depth=np.float32(depth),
        odd_even=np.float32(abs(odd - even) / max(depth_err, 1e-9)),
        raw_t=t[:3000].astype(np.float32), raw_f=flat[:3000].astype(np.float32),   # for plots
        phase=phase.astype(np.float32), flux=flat.astype(np.float32))
    return out_path
""")

code(r"""
# ---------- 4d. Choose the balanced subset and process it in parallel ----------
cand = df[df.tce_period < 120].drop_duplicates('kepid')     # one signal per star, period < 120 d
subset = pd.concat([cand[cand.label == 1].sample(700, random_state=42),    # 700 planets
                    cand[cand.label == 0].sample(700, random_state=42)])   # 700 false positives
subset = subset.sample(frac=1, random_state=42)                            # shuffle
subset.to_csv('data/lc_subset.csv', index=False)

tmpdir = tempfile.mkdtemp(prefix='kepler_')
ok = fail = 0
with ThreadPoolExecutor(16) as ex:             # 16 downloads at once (network-bound work)
    futures = [ex.submit(process_tce, r, tmpdir) for r in subset.itertuples()]
    for i, fu in enumerate(as_completed(futures), 1):
        try:
            fu.result(); ok += 1
        except Exception:
            fail += 1                          # a few stars may fail to download; they are skipped
        if i % 200 == 0:
            print(f'{i}/{len(subset)}  ok={ok}  fail={fail}')
print(f'done: ok={ok}  fail={fail}')
""")

code(r"""
# ---------- 4e. Load all processed signals into arrays ----------
lc_meta = pd.read_csv('data/lc_subset.csv')
rows, G, L = [], [], []
for r in lc_meta.itertuples():
    p = f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz'
    if os.path.exists(p):
        z = np.load(p)
        G.append(z['global_view']); L.append(z['local_view'])
        rows.append(dict(kepid=r.kepid, tce_plnt_num=r.tce_plnt_num, label=r.label,
                         av=r.av_training_set, period=r.tce_period, duration=r.tce_duration,
                         depth=r.tce_depth, bls_snr=float(z['bls_snr']), odd_even=float(z['odd_even'])))
lc = pd.DataFrame(rows)
G = np.stack(G)[..., None]      # shape (N, 201, 1): N samples, 201 time-bins, 1 channel
L = np.stack(L)[..., None]      # shape (N, 61, 1)
print('Light curves processed:', len(lc), '| classes:', lc.label.value_counts().to_dict())
print('Global view tensor', G.shape, '| local view tensor', L.shape)
""")

md(r"""
### 4.1 The pipeline on three real examples
Each row shows, from left to right: the flattened light curve → phase-folded → **global view** → **local view**.
* **Planet candidate:** a clean, flat-bottomed **U-shaped** dip.
* **Astrophysical false positive** (eclipsing binary): often **V-shaped**, very deep, or with a secondary eclipse.
* **Non-transiting phenomenon:** no consistent dip, just noise or artefacts.
""")

code(r"""
def show_pipeline(kepid, n, title):
    z = np.load(f'data/lightcurves/{kepid}_{n}.npz')
    fig, ax = plt.subplots(1, 4, figsize=(20, 3.6))
    ax[0].plot(z['raw_t'], z['raw_f'], '.', ms=1, c='k');  ax[0].set(title='Flattened light curve (segment)', xlabel='BKJD')
    ax[1].plot(z['phase'], z['flux'], '.', ms=1, alpha=.3, c='gray'); ax[1].set(title='Phase-folded on TCE period', xlabel='phase [d]')
    ax[2].plot(z['global_view'], c='#2a7de1');              ax[2].set(title='Global view (201 bins)')
    ax[3].plot(z['local_view'], 'o-', ms=3, c='#e8833a');   ax[3].set(title='Local view (61 bins)')
    fig.suptitle(title, y=1.04, fontsize=13)

ex_pc  = lc[lc.label == 1].sort_values('bls_snr', ascending=False).iloc[len(lc) // 10]
ex_fp  = lc[lc.av == 'AFP'].iloc[3]
ex_ntp = lc[lc.av == 'NTP'].iloc[3]
show_pipeline(ex_pc.kepid,  ex_pc.tce_plnt_num,  f'Planet candidate — KIC {ex_pc.kepid}');              save('08_pipeline_planet')
show_pipeline(ex_fp.kepid,  ex_fp.tce_plnt_num,  f'Astrophysical false positive — KIC {ex_fp.kepid}');  save('09_pipeline_afp')
show_pipeline(ex_ntp.kepid, ex_ntp.tce_plnt_num, f'Non-transiting phenomenon — KIC {ex_ntp.kepid}');    save('10_pipeline_ntp')
""")

code(r"""
# Average view per class (± 1/3 std band). This is what the CNN must learn to tell apart.
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for lab_, name in [(1, 'Planet candidate'), (0, 'False positive')]:
    m = lc.label.values == lab_
    for a, V in zip(ax, [G, L]):
        mu, sd = V[m, :, 0].mean(0), V[m, :, 0].std(0)
        a.plot(mu, label=name, c=PAL[name])
        a.fill_between(range(len(mu)), mu - sd / 3, mu + sd / 3, alpha=.2, color=PAL[name])
ax[0].set_title('Mean global view by class'); ax[1].set_title('Mean local view by class'); ax[0].legend()
save('11_mean_views_by_class')
""")

# =====================================================================================
md(r"""
## 5. 1D Convolutional Neural Network (slide 5)

**Why a CNN without images?** A CNN needs data where **neighbouring values are related**, and that is exactly what a light curve is. A `Conv1D` filter slides along time and learns local shapes: the drop into a transit, the flat bottom, the rise out. It recognises them wherever they occur, and it shares weights, so it needs far fewer parameters than a dense network.

**Model A, the exact slide-5 architecture**
`Input (201 flux values) → [Conv1D(16)+ReLU → MaxPool] → [Conv1D(32)+ReLU → MaxPool] → Flatten → Dense(64) → Sigmoid`

**Model B, our extension: dual-view CNN** (inspired by Shallue & Vanderburg 2018, *AstroNet*)
* A **global tower** reads the whole orbit, where it can spot secondary eclipses and repeated structure.
* A **local tower** reads the close-up, where it can tell a U-shaped (planet) dip from a V-shaped (binary) one.
* The two feature vectors are **concatenated**, then passed through Dense layers to a Sigmoid output.

**Training details**
* Loss: binary cross-entropy. Optimizer: Adam.
* Early stopping on validation AUC.
* **Augmentation:** each training curve is also added **time-reversed**. A transit is symmetric in time, so this doubles the training data for free.
* The data is split **by star** again (70/15/15). The light-curve subset is already balanced (700/700), so no class weights are needed here.
""")

code(r"""
lc_tr, lc_va, lc_te = star_split(lc)
idx = {'tr': lc_tr.index.values, 'va': lc_va.index.values, 'te': lc_te.index.values}
y_lc = lc.label.values
for k in idx:
    print(k, len(idx[k]), 'planet rate', y_lc[idx[k]].mean().round(3))

def augment(Gx, Lx, y):
    # Add a time-reversed copy of every training example (transits are time-symmetric).
    return (np.concatenate([Gx, Gx[:, ::-1]]),
            np.concatenate([Lx, Lx[:, ::-1]]),
            np.concatenate([y, y]))
""")

code(r"""
def cnn_simple(n=201):
    # Model A: exactly the architecture proposed on slide 5.
    inp = layers.Input((n, 1), name='flux_window')
    # conv block 1: 16 filters of width 5 learn small local shapes (edges of a dip)
    x = layers.Conv1D(16, 5, activation='relu', padding='same')(inp)
    x = layers.MaxPool1D(pool_size=3, strides=2)(x)          # downsample, keep strongest response
    # conv block 2: 32 filters combine those into larger shapes (the whole dip)
    x = layers.Conv1D(32, 5, activation='relu', padding='same')(x)
    x = layers.MaxPool1D(pool_size=3, strides=2)(x)
    # features → decision
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.4)(x)                                 # regularisation
    out = layers.Dense(1, activation='sigmoid', name='P_planet')(x)
    return keras.Model(inp, out, name='CNN_slide5')


def tower(inp, filters, name):
    # A stack of conv blocks (2 convs + max-pool each), used for both global and local views.
    x = inp
    for i, f in enumerate(filters):
        x = layers.Conv1D(f, 5, padding='same', activation='relu', name=f'{name}_c{i}a')(x)
        x = layers.Conv1D(f, 5, padding='same', activation='relu', name=f'{name}_c{i}b')(x)
        x = layers.MaxPool1D(3, 2, name=f'{name}_p{i}')(x)
    return layers.Flatten()(x)


def cnn_dual():
    # Model B: two towers (global 201 bins + local 61 bins) merged before the dense head.
    gi = layers.Input((201, 1), name='global_view')
    li = layers.Input((61, 1), name='local_view')
    x = layers.Concatenate()([tower(gi, [16, 32, 64], 'g'),    # deeper tower for the long view
                              tower(li, [16, 32], 'l')])        # shorter tower for the close-up
    x = layers.Dense(128, activation='relu')(x); x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x);  x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation='sigmoid', name='P_planet')(x)
    return keras.Model([gi, li], out, name='CNN_dual_view')
""")

code(r"""
def compile_fit(model, Xtr_, ytr_, Xva_, yva_, epochs=80):
    # Compile with BCE + Adam, train with early stopping, and RETURN the training history.
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='binary_crossentropy',
                  metrics=[keras.metrics.AUC(name='auc'),
                           keras.metrics.Precision(name='precision'),
                           keras.metrics.Recall(name='recall')])
    cbs = [keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=6)]
    return model.fit(Xtr_, ytr_, validation_data=(Xva_, yva_), epochs=epochs,
                     batch_size=32, callbacks=cbs, verbose=2)

# training data with time-reversal augmentation (980 stars → 1960 examples)
Gtr, Ltr, ytr_lc = augment(G[idx['tr']], L[idx['tr']], y_lc[idx['tr']])
Gva, Lva, yva_lc = G[idx['va']], L[idx['va']], y_lc[idx['va']]
Gte, Lte, yte_lc = G[idx['te']], L[idx['te']], y_lc[idx['te']]
""")

code(r"""
# ---- Model A: slide-5 CNN ----
cnnA = cnn_simple()
cnnA.summary()
hist_A = compile_fit(cnnA, Gtr, ytr_lc, Gva, yva_lc)
cnnA.save('models/cnn_slide5.keras')
""")

code(r"""
plot_history(hist_A, 'CNN (slide 5)', '12_cnn_slide5_training_curves')
""")

code(r"""
# ---- Model B: dual-view CNN (our extension) ----
cnnB = cnn_dual()
cnnB.summary()
hist_B = compile_fit(cnnB, [Gtr, Ltr], ytr_lc, [Gva, Lva], yva_lc)
cnnB.save('models/cnn_dual_view.keras')
plot_history(hist_B, 'Dual-view CNN', '13_cnn_dual_training_curves')
""")

code(r"""
# Architecture diagram drawn from the trained models' real layer output shapes
def draw_arch(model, ax, title):
    ls = [l for l in model.layers if not isinstance(l, layers.Dropout)]
    ax.set_xlim(0, len(ls)); ax.set_ylim(0, 1); ax.axis('off'); ax.set_title(title, fontsize=13)
    col = {'InputLayer': '#cfd8dc', 'Conv1D': '#2a7de1', 'MaxPooling1D': '#90caf9',
           'Flatten': '#ffcc80', 'Dense': '#e8833a', 'Concatenate': '#ce93d8'}
    for i, l in enumerate(ls):
        k = type(l).__name__
        ax.add_patch(plt.Rectangle((i + .08, .3), .84, .4, color=col.get(k, '#eee'), ec='k'))
        ax.text(i + .5, .58, k.replace('MaxPooling1D', 'MaxPool').replace('InputLayer', 'Input'),
                ha='center', fontsize=8, weight='bold')
        ax.text(i + .5, .40, str(tuple(l.output.shape[1:])), ha='center', fontsize=7)
        if i:
            ax.annotate('', (i + .08, .5), (i - .08, .5), arrowprops=dict(arrowstyle='->'))

fig, ax = plt.subplots(2, 1, figsize=(18, 5))
draw_arch(cnnA, ax[0], f'Model A — slide-5 CNN ({cnnA.count_params():,} params)')
draw_arch(keras.Model(cnnB.inputs[0], cnnB.get_layer('g_p2').output), ax[1],
          f'Model B — global-view tower of dual-view CNN ({cnnB.count_params():,} params total)')
save('14_cnn_architectures')
""")

# =====================================================================================
md(r"""
## 6. Test: CNN vs the classical BLS baseline (slide 7)

* **BLS baseline:** signals are ranked by their Box-Least-Squares transit SNR, the classical measure of *how significant a box-shaped dip is*.
* **Fair thresholds:** for each method, the decision threshold that maximises F1 on the **validation** stars is chosen. It is then applied unchanged to the **test** stars, which play no part in training or tuning.
* **False alarms** = false positives that the method calls planets.
""")

code(r"""
def best_thr(y, s):
    # Threshold that maximises F1 on the validation set.
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / (p + r + 1e-9)
    return t[np.argmax(f[:-1])]

# (validation scores, test scores) for every method
lc_scores = {
    'BLS SNR (baseline)': (lc.bls_snr.values[idx['va']], lc.bls_snr.values[idx['te']]),
    'CNN – slide 5':      (cnnA.predict(Gva, verbose=0).ravel(), cnnA.predict(Gte, verbose=0).ravel()),
    'CNN – dual view':    (cnnB.predict([Gva, Lva], verbose=0).ravel(), cnnB.predict([Gte, Lte], verbose=0).ravel()),
}
res = {}
for name, (s_val, s_test) in lc_scores.items():
    thr = best_thr(yva_lc, s_val)                            # chosen on VALIDATION
    m = metrics(yte_lc, s_test, thr)                         # evaluated on TEST
    m['threshold'] = thr
    m['False alarms'] = int(((s_test >= thr) & (yte_lc == 0)).sum())
    res[name] = m
lc_results = pd.DataFrame(res).T.round(4)
lc_results.to_csv('screenshots/lightcurve_test_metrics.csv')
display(lc_results)
""")

md(r"""
**Result:**
* The **dual-view CNN** reaches **ROC-AUC [[b.auc]]** and PR-AUC [[b.ap]], against **[[bls.auc]]** for BLS.
* Recall is [[b.r]] (CNN) vs [[bls.r]] (BLS), while **false alarms go from [[bls.fa]] to [[b.fa]]** ([[cut]] % fewer) and precision from [[bls.p]] to [[b.p]].
* The simple slide-5 CNN reaches ROC-AUC [[a.auc]] with [[a.fa]] false alarms.

**Fairness note:** BLS is a *detection* method. Every signal here was already detected by Kepler's own search, so BLS SNR has little left to separate. The result shows that the CNN adds value as a **vetting step after** detection, not that it replaces BLS as a search algorithm.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for name, (_, s) in lc_scores.items():
    f, t, _ = roc_curve(yte_lc, s)
    ax[0].plot(f, t, lw=2, label=f'{name} (AUC {roc_auc_score(yte_lc, s):.3f})')
    p, r, _ = precision_recall_curve(yte_lc, s)
    ax[1].plot(r, p, lw=2, label=f'{name} (AP {average_precision_score(yte_lc, s):.3f})')
ax[0].plot([0, 1], [0, 1], 'k:')
ax[0].set(title='ROC — CNN vs BLS on held-out test stars', xlabel='False-positive rate', ylabel='True-positive rate')
ax[1].set(title='Precision–Recall — test stars', xlabel='Recall', ylabel='Precision')
ax[0].legend(loc='lower right'); ax[1].legend(loc='lower left')
save('15_cnn_vs_bls_roc_pr')
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, (name, (_, s)) in zip(ax, lc_scores.items()):
    cm = confusion_matrix(yte_lc, s >= res[name]['threshold'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=a, cbar=False,
                xticklabels=['FP', 'Planet'], yticklabels=['FP', 'Planet'])
    a.set(title=f'{name}\nthr={res[name]["threshold"]:.2f}', xlabel='Predicted', ylabel='Actual')
save('16_confusion_matrices_lightcurve')
""")

md(r"""
### 6.1 How certain are these numbers?
The light-curve test set has only 210 stars, so the scores have real uncertainty. We resample the test stars 2,000 times (**bootstrap**) and report the range that holds 95 % of the resampled ROC-AUC values.

* BLS: [[bls.ci]]
* CNN, slide 5: [[a.ci]]
* CNN, dual view: [[b.ci]]
* Dual view minus slide 5: [[diff.ci]] (if this range is above 0, the second view gives a real improvement)
""")

code(r"""
rng = np.random.default_rng(SEED)
boot = {n: [] for n in lc_scores}
for _ in range(2000):
    i = rng.integers(0, len(yte_lc), len(yte_lc))            # resample test stars with replacement
    if yte_lc[i].min() == yte_lc[i].max():
        continue                                             # needs both classes
    for n, (_, s) in lc_scores.items():
        boot[n].append(roc_auc_score(yte_lc[i], s[i]))
boot = pd.DataFrame(boot)
boot['dual view minus slide 5'] = boot['CNN – dual view'] - boot['CNN – slide 5']
ci = boot.quantile([0.025, 0.975]).T
ci.columns = ['low', 'high']
ci.round(4).to_csv('screenshots/bootstrap_ci.csv')
display(ci.round(3))
""")

md(r"""
### 6.2 Where do false alarms come from? (slide 8: noise and false alarms)
* **AFP** (mostly eclipsing binaries): BLS wrongly flags **[[AFP.bls]] %**, the CNN **[[AFP.cnn]] %**. A deep eclipse is a very *significant* dip, so BLS SNR alone cannot reject it.
* **NTP** (noise and instrument artefacts): **[[NTP.bls]] %** for BLS vs **[[NTP.cnn]] %** for the CNN. There are only about 20 of these in the test set, so treat this figure as rough.
""")

code(r"""
te = lc.loc[idx['te']].copy()
te['cnn'] = lc_scores['CNN – dual view'][1]
te['bls'] = lc_scores['BLS SNR (baseline)'][1]
neg = te[te.label == 0]                                   # only the real false positives
fa = pd.DataFrame({
    'BLS flags as planet': neg.groupby('av').apply(lambda g: (g.bls >= res['BLS SNR (baseline)']['threshold']).mean()),
    'CNN flags as planet': neg.groupby('av').apply(lambda g: (g.cnn >= res['CNN – dual view']['threshold']).mean())})
display((fa * 100).round(1).rename_axis('False-positive type').add_suffix(' (%)'))
(fa * 100).plot.bar(figsize=(7, 4), color=['#999', '#2a7de1'])
plt.ylabel('% wrongly flagged'); plt.xticks(rotation=0)
plt.title('False-alarm rate by false-positive type (test stars)')
save('17_false_alarm_breakdown')
""")

code(r"""
# One table + chart with every model
summary = pd.concat([tab_results.assign(Data='Catalogue features (15.7k TCEs)'),
                     lc_results[['Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC']].assign(Data='Light curves (1.4k TCEs)')])
display(summary)
summary[['ROC_AUC', 'PR_AUC']].plot.barh(figsize=(9, 6), color=['#2a7de1', '#e8833a'])
plt.xlim(0.4, 1); plt.title('All models — held-out test stars')
save('18_all_models_summary')
json.dump({'tabular': tab_results.to_dict(), 'lightcurve': lc_results.to_dict()},
          open('screenshots/metrics.json', 'w'), indent=2)
""")

# =====================================================================================
md(r"""
## 7. Expected outcome: ranked candidate list + human-checkable evidence (slide 9)

The dual-view CNN scores all 210 test signals (102 PC, 86 AFP, 22 NTP), sorted by **P(planet)**.
**Precision@k** is the share of the top-k that are real planet candidates. It measures how useful the ranking is to an astronomer working down the list.

| top-k | 10 | 25 | 50 | 100 |
|---|---|---|---|---|
| precision@k | **[[p10]] %** | **[[p25]] %** | **[[p50]] %** | **[[p100]] %** |
""")

code(r"""
rank = te.sort_values('cnn', ascending=False)[['kepid', 'tce_plnt_num', 'period', 'depth', 'bls_snr', 'cnn', 'av']]
rank = rank.rename(columns={'cnn': 'P(planet)', 'av': 'true label'}).reset_index(drop=True)
rank.index += 1                                            # rank 1 = most planet-like
rank.to_csv('screenshots/ranked_candidates_test.csv')

# save which split each light curve belongs to (used by the Streamlit app)
split_of = {**{i: 'train' for i in idx['tr']}, **{i: 'val' for i in idx['va']}, **{i: 'test' for i in idx['te']}}
lc.assign(split=[split_of[i] for i in lc.index]).to_csv('data/lc_index.csv', index=False)

display(rank.head(15))
for k in [10, 25, 50, 100]:
    print(f'Precision@{k}: {(rank.head(k)["true label"] == "PC").mean():.0%}')
""")

code(r"""
# Phase-folded light curves of the top 8 candidates: evidence an astronomer can check by eye
fig, axes = plt.subplots(2, 4, figsize=(20, 7))
dur = lc.set_index(['kepid', 'tce_plnt_num'])['duration']
for a, (rk, r) in zip(axes.ravel(), rank.head(8).iterrows()):
    z = np.load(f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz')
    a.plot(z['phase'] * 24, z['flux'], '.', ms=1, alpha=.25, c='gray')     # days → hours
    w = 3 * dur.loc[(r.kepid, r.tce_plnt_num)]
    a.set_xlim(-w, w)
    a.set_title(f'#{rk} KIC {r.kepid}  P={r["P(planet)"]:.2f}  [{r["true label"]}]', fontsize=10)
    a.set_xlabel('hours from mid-transit')
fig.suptitle('Top-ranked candidates — phase-folded light curves for human inspection', fontsize=14)
save('19_top_candidates_lightcurves')
""")

# =====================================================================================
md(r"""
## 8. Conclusions

| Goal from the proposal | What we achieved |
|---|---|
| Labels and **split by star** | 15,737 labelled DR24 signals. Every split is grouped by star, and the test stars were never used for training or tuning |
| Signal preparation (slide 6) | Real Kepler light curves went through outlier removal, trend flattening and normalisation, then became global + local windows |
| 1D CNN (slide 5) | The slide-5 CNN reached **ROC-AUC [[a.auc]]** |
| Extension | The dual-view CNN reached **ROC-AUC [[b.auc]], F1 [[b.f]], precision [[b.p]], recall [[b.r]]** |
| Beat the BLS baseline (slides 7–8) | ROC-AUC **[[b.auc]] vs [[bls.auc]]**. False alarms **[[b.fa]] vs [[bls.fa]]** ([[cut]] % fewer) |
| Fewer false alarms (slide 9) | Eclipsing-binary false-alarm rate fell from [[AFP.bls]] % to [[AFP.cnn]] %, and noise from [[NTP.bls]] % to [[NTP.cnn]] % |
| Ranked candidate list (slide 9) | Precision@10 = [[p10]] %, @50 = [[p50]] % |
| Catalogue features | MLP ROC-AUC [[mlp.auc]] (recall [[mlp.r]]), on par with XGBoost ([[xgb.auc]]) |

**Key insight:** BLS SNR only measures *how strong* a dip is. The CNN reads the folded light curve itself, so it can also use *what the dip looks like*. We did not test which visual features it relies on.

**After this notebook: a tougher comparison** (`src/fair_checks.py`)
* BLS signal strength is an easy opponent. **Duration ÷ orbit, one number and no training, already cuts false alarms from 60 to 28** (ROC-AUC 0.846), and logistic regression on 11 measurements reaches **23** (0.926). The dual-view CNN scores higher (0.952, 16 false alarms), but with 210 stars its lead over logistic regression is not certain.
* A final model that adds boosted trees on those measurements reaches 0.964 with 18 false alarms, a clear gain in ROC-AUC over logistic regression (`src/final_model.py`, see the README).
* Every CNN input is folded with the orbit, time and duration that NASA's search supplied, so the CNN does not work from raw light alone.
* The same 210 test stars were also scored by the November version, where both CNNs had 14 false alarms. No choice was made on them, but one training run can differ from the next by that much.

**Limitations and future work**
* The CNN test set is small (210 stars) and balanced 50/50. Among real Kepler signals planets are rarer, so precision in practice would be lower than shown here.
* Only 1,400 light curves with about 1 year each were used, to keep the project laptop-sized. Using all ~15k signals with the full 4-year Q1–Q17 data should improve the CNN further.
* Possible additions: TESS light curves, centroid inputs, and more light curves.
* Scores are **screening probabilities, not confirmations**. Promising candidates still need follow-up observations.

**Data sources:** NASA Exoplanet Archive (DR24 TCE table and `av_training_set` labels) · MAST Kepler light curves.
**Reference:** Shallue & Vanderburg (2018), *Identifying Exoplanets with Deep Learning*, AJ 155, 94.
""")

code(r"""
# Pack charts, metrics, models and the test-star light curves (used by app.py) into one zip
import zipfile
with zipfile.ZipFile('exoplanet_results.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for folder in ['screenshots', 'models']:
        for f in sorted(os.listdir(folder)):
            zf.write(f'{folder}/{f}')
    zf.write('data/lc_index.csv'); zf.write('data/lc_subset.csv')
    for r in lc.loc[idx['te']].itertuples():
        zf.write(f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz')
print('exoplanet_results.zip', round(os.path.getsize('exoplanet_results.zip') / 1e6, 1), 'MB')
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = os.path.join(ROOT, "Exoplanet_Finder_Final.ipynb")
nbf.write(nb, out)
print("written", out, len(cells), "cells")
