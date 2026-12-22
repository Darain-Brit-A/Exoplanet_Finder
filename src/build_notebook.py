"""Builds Exoplanet_Finder.ipynb from the cell list below (run once, then execute)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 🔭 Deep Learning Exoplanet Finder
### Detecting planets from starlight with a CNN — CIA 1, Component 1

**Team:** Abel Alexander [2462004] · Annmarie Vinish [2462041] · Darain Brit A. [2462060] · Praveen Kumar Reddy [2462066]

This notebook implements the pipeline proposed in our presentation:

| Slide | Section in this notebook |
|---|---|
| 03 Data – source, labels, split **by star** | §1–§2 |
| 06 Signal preparation (outliers → flatten → normalise → windows) | §4 (`src/fetch_lightcurves.py`) |
| 05 1D CNN (Conv+ReLU+MaxPool ×2 → Flatten+Dense → Sigmoid, BCE, Adam) | §5 |
| 07 Validation – train / validate / **test once**; Precision, Recall, ROC-AUC; **BLS baseline** | §5–§6 |
| 08 Class imbalance, noise & false alarms | class weights, PR curves, false-alarm analysis |
| 09 Ranked candidate list + human-checkable light-curve views | §7 |

> ⚠️ The model **supports candidate screening; it does not independently confirm a planet.**
""")

md(r"""
### ▶️ Running on Google Colab
1. Upload `exoplanet_project.zip` to the top level of your Google Drive (**My Drive**).
2. *Runtime → Change runtime type → T4 GPU* (optional — CPU also works, just slower).
3. *Runtime → Run all*. The cell below mounts Drive, unzips the project and moves into it. On a local machine it does nothing.
""")

code(r"""
import os, sys
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    ZIP = '/content/drive/MyDrive/exoplanet_project.zip'
    assert os.path.exists(ZIP), f'Upload exoplanet_project.zip to My Drive first ({ZIP} not found)'
    if not os.path.exists('/content/project/src'):
        !unzip -q -o "$ZIP" -d /content/project
    os.chdir('/content/project')
    !pip -q install astropy xgboost
print('Working directory:', os.getcwd())
""")

code(r"""
import os, sys, json, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, 'src')

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, confusion_matrix, classification_report)
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from data_utils import load_tce, load_labelled, FEATURES, prep_X
import joblib

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)
FIG = 'screenshots'; os.makedirs(FIG, exist_ok=True); os.makedirs('models', exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook')
PAL = {'Planet candidate': '#2a7de1', 'False positive': '#e8833a'}
def save(name): plt.tight_layout(); plt.savefig(f'{FIG}/{name}.png', dpi=130, bbox_inches='tight'); plt.show()
print('TensorFlow', tf.__version__)
""")

md(r"""
## 1. Data source and labels (slide 4)

* **Features:** `q1_q17_dr24_tce_*.csv` — the NASA Exoplanet Archive *Kepler Q1–Q17 DR24 Threshold-Crossing Events* table (20,367 TCEs): period, depth, duration, SNR, planet radius, stellar parameters…
* **Labels:** the same archive table's `av_training_set` column (Autovetter training set), downloaded with the TAP API into `data/dr24_labels.csv`:
  * **PC** = planet candidate → **1**
  * **AFP** = astrophysical false positive (eclipsing binaries…) → **0**
  * **NTP** = non-transiting phenomenon (noise, instrument artefacts) → **0**
  * **UNK** = unlabelled → dropped
""")

code(r"""
raw = load_tce()
df = load_labelled()
print('Raw TCE rows      :', raw.shape)
print('Labelled TCE rows :', df.shape, '| unique stars:', df.kepid.nunique())
display(df.av_training_set.value_counts().rename('count').to_frame())
display(df[FEATURES].describe().T.round(3))
""")

code(r"""
df['Class'] = df.label.map({1: 'Planet candidate', 0: 'False positive'})
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
df.av_training_set.value_counts().plot.bar(ax=ax[0], color=['#e8833a', '#2a7de1', '#c44e52'])
ax[0].set_title('DR24 vetting labels'); ax[0].set_ylabel('TCEs'); ax[0].tick_params(axis='x', rotation=0)
df.Class.value_counts().plot.pie(ax=ax[1], autopct='%1.1f%%', colors=[PAL['False positive'], PAL['Planet candidate']])
ax[1].set_ylabel(''); ax[1].set_title('Binary target — class imbalance (slide 8)')
save('01_class_distribution')
""")

md("### Exploratory analysis — what separates planets from false alarms?")
code(r"""
cols = ['tce_period', 'tce_depth', 'tce_duration', 'tce_model_snr', 'tce_prad', 'tce_impact']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for a, c in zip(axes.ravel(), cols):
    d = df[[c, 'Class']].copy(); d = d[d[c] > 0]
    sns.histplot(d, x=c, hue='Class', log_scale=c != 'tce_impact', bins=50, stat='density',
                 common_norm=False, element='step', palette=PAL, ax=a)
    a.set_title(c)
save('02_feature_distributions')
""")

code(r"""
plt.figure(figsize=(11, 9))
corr = df[FEATURES + ['label']].corr(method='spearman')
sns.heatmap(corr, cmap='coolwarm', center=0, square=True, cbar_kws={'shrink': .7})
plt.title('Spearman correlation of TCE features with the label')
save('03_correlation_heatmap')
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 6))
d = df[(df.tce_period > 0) & (df.tce_prad > 0)]
for k, g in d.groupby('Class'):
    ax.scatter(g.tce_period, g.tce_prad, s=4, alpha=.35, label=k, color=PAL[k])
ax.set(xscale='log', yscale='log', xlabel='Orbital period [days]', ylabel='Planet radius [Earth radii]',
       title='Period–radius plane: false positives dominate large "planets" (eclipsing binaries)')
ax.axhline(1, ls=':', c='k'); ax.text(0.3, 1.1, 'Earth', fontsize=9)
ax.legend(markerscale=4); save('04_period_radius')
""")

md(r"""
## 2. Train / validation / test split **by star** (slide 4)

Multiple TCEs can come from the same star. We use `GroupShuffleSplit` on `kepid` so **no star appears in more than one split** — 70 % train, 15 % validation, 15 % test.
""")

code(r"""
def star_split(frame, seed=SEED):
    g = frame.kepid.values
    tr, tmp = next(GroupShuffleSplit(1, test_size=0.30, random_state=seed).split(frame, groups=g))
    rest = frame.iloc[tmp]
    va, te = next(GroupShuffleSplit(1, test_size=0.50, random_state=seed).split(rest, groups=rest.kepid))
    return frame.iloc[tr], rest.iloc[va], rest.iloc[te]

tr_df, va_df, te_df = star_split(df)
for n, d in [('train', tr_df), ('val', va_df), ('test', te_df)]:
    print(f'{n:5s}: {len(d):6d} TCEs  {d.kepid.nunique():5d} stars  planet rate={d.label.mean():.3f}')
assert not (set(tr_df.kepid) & set(te_df.kepid)) and not (set(tr_df.kepid) & set(va_df.kepid))
print('✔ no star overlaps between splits')
""")

code(r"""
imputer, scaler = SimpleImputer(strategy='median'), StandardScaler()
Xtr = scaler.fit_transform(imputer.fit_transform(prep_X(tr_df)))
Xva = scaler.transform(imputer.transform(prep_X(va_df)))
Xte = scaler.transform(imputer.transform(prep_X(te_df)))
ytr, yva, yte = tr_df.label.values, va_df.label.values, te_df.label.values
cw = {0: 1.0, 1: (ytr == 0).sum() / (ytr == 1).sum()}
joblib.dump({'imputer': imputer, 'scaler': scaler}, 'models/tce_preprocessor.joblib')
print('class weights (imbalance handling):', {k: round(v, 2) for k, v in cw.items()})
""")

md(r"""
## 3. Deep model on catalogue features — MLP (+ classical baselines)

Before working with raw light curves, a dense neural network is trained on all 15,737 labelled TCEs from the provided CSV. Classical ML baselines are trained on the **same split** for a fair comparison (slide 8).
""")

code(r"""
def build_mlp(n_in):
    m = keras.Sequential([
        layers.Input((n_in,)),
        layers.Dense(128, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(64, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')], name='TCE_MLP')
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy',
              metrics=[keras.metrics.AUC(name='auc'), keras.metrics.Precision(name='precision'),
                       keras.metrics.Recall(name='recall')])
    return m

mlp = build_mlp(Xtr.shape[1]); mlp.summary()
cb = [keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15, restore_best_weights=True),
      keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=6)]
hist_mlp = mlp.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=150, batch_size=128,
                   class_weight=cw, callbacks=cb, verbose=2)
mlp.save('models/tce_mlp.keras')
""")

code(r"""
def plot_history(h, title, name):
    H = h.history; fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for a, k in zip(ax, ['loss', 'auc', 'recall']):
        a.plot(H[k], label='train'); a.plot(H['val_' + k], label='validation')
        a.set_title(f'{title}: {k}'); a.set_xlabel('epoch'); a.legend()
    save(name)
plot_history(hist_mlp, 'MLP', '05_mlp_training_curves')
""")

code(r"""
baselines = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(400, min_samples_leaf=2, class_weight='balanced', n_jobs=-1, random_state=SEED),
    'XGBoost': XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=cw[1], eval_metric='auc', random_state=SEED, n_jobs=-1),
}
scores_te = {'MLP (deep)': mlp.predict(Xte, verbose=0).ravel()}
for n, m in baselines.items():
    m.fit(Xtr, ytr); scores_te[n] = m.predict_proba(Xte)[:, 1]

def metrics(y, s, thr=0.5):
    p = (s >= thr).astype(int)
    return dict(Precision=precision_score(y, p), Recall=recall_score(y, p), F1=f1_score(y, p),
                ROC_AUC=roc_auc_score(y, s), PR_AUC=average_precision_score(y, s))
tab_results = pd.DataFrame({n: metrics(yte, s) for n, s in scores_te.items()}).T.round(4)
tab_results.to_csv('screenshots/tabular_test_metrics.csv'); display(tab_results)
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for n, s in scores_te.items():
    f, t, _ = roc_curve(yte, s); ax[0].plot(f, t, label=f'{n} ({roc_auc_score(yte, s):.3f})')
    p, r, _ = precision_recall_curve(yte, s); ax[1].plot(r, p, label=f'{n} ({average_precision_score(yte, s):.3f})')
ax[0].plot([0, 1], [0, 1], 'k:'); ax[0].set(title='ROC — held-out test stars', xlabel='FPR', ylabel='TPR'); ax[0].legend()
ax[1].set(title='Precision–Recall — test stars', xlabel='Recall', ylabel='Precision'); ax[1].legend()
cm = confusion_matrix(yte, scores_te['MLP (deep)'] >= 0.5)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[2], xticklabels=['FP', 'Planet'], yticklabels=['FP', 'Planet'])
ax[2].set(title='MLP confusion matrix (thr 0.5)', xlabel='Predicted', ylabel='Actual')
save('06_tabular_roc_pr_confusion')
""")

code(r"""
imp = pd.Series(baselines['XGBoost'].feature_importances_, index=FEATURES).sort_values()
imp.plot.barh(figsize=(8, 7), color='#2a7de1'); plt.title('XGBoost feature importance (gain)')
save('07_feature_importance')
""")

md(r"""
## 4. Light-curve preprocessing (slide 6)

The CSV only holds **fitted catalogue parameters**, not the brightness time-series the CNN needs. `src/fetch_lightcurves.py` therefore downloads the **real Kepler PDCSAP light curves from MAST** for a **balanced subset of 1,400 labelled TCEs** (700 PC / 700 false positive, one TCE per star, period < 120 d, ~1 year = 4 quarters of data per star) and applies the pipeline from slide 6:

1. **Raw light curve** — PDCSAP flux, bad-quality cadences removed, each quarter divided by its median
2. **Remove outliers** — robust 5σ (MAD) clip of upward outliers (flares, cosmic rays)
3. **Flatten trend** — ~3-day running median with the transit masked out, then divide
4. **Normalise** — median → 0, transit minimum → −1
5. **Create windows** — phase-fold on the TCE period, then bin into a **global view** (201 bins, whole orbit) and a **local view** (61 bins, ±2 transit durations)

It also computes the **BLS (Box Least Squares) signal-to-noise** at the catalogued period, used as the classical baseline (slide 7).
""")

code(r"""
# Download + preprocess the light curves (skips stars already in data/lightcurves/).
# On Colab this takes roughly 10–30 min depending on MAST's speed.
!python src/fetch_lightcurves.py --n-per-class 700 --workers 16
""")

code(r"""
lc_meta = pd.read_csv('data/lc_subset.csv')
rows, G, L = [], [], []
for r in lc_meta.itertuples():
    p = f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz'
    if os.path.exists(p):
        z = np.load(p)
        G.append(z['global_view']); L.append(z['local_view'])
        rows.append(dict(kepid=r.kepid, tce_plnt_num=r.tce_plnt_num, label=r.label, av=r.av_training_set,
                         period=r.tce_period, duration=r.tce_duration, depth=r.tce_depth,
                         bls_snr=float(z['bls_snr']), odd_even=float(z['odd_even'])))
lc = pd.DataFrame(rows); G = np.stack(G)[..., None]; L = np.stack(L)[..., None]
print('Light curves processed:', len(lc), '| classes:', lc.label.value_counts().to_dict())
print('Global view tensor', G.shape, '| local view tensor', L.shape)
""")

code(r"""
def show_pipeline(kepid, n, title):
    z = np.load(f'data/lightcurves/{kepid}_{n}.npz')
    fig, ax = plt.subplots(1, 4, figsize=(20, 3.6))
    ax[0].plot(z['raw_t'], z['raw_f'], '.', ms=1, c='k'); ax[0].set(title='Flattened light curve (segment)', xlabel='BKJD')
    ax[1].plot(z['phase'], z['flux'], '.', ms=1, alpha=.3, c='gray'); ax[1].set(title='Phase-folded on TCE period', xlabel='phase [d]')
    ax[2].plot(z['global_view'], c='#2a7de1'); ax[2].set(title='Global view (201 bins)')
    ax[3].plot(z['local_view'], 'o-', ms=3, c='#e8833a'); ax[3].set(title='Local view (61 bins)')
    fig.suptitle(title, y=1.04, fontsize=13)

ex_pc = lc[lc.label == 1].sort_values('bls_snr', ascending=False).iloc[len(lc)//10]
ex_fp = lc[lc.av == 'AFP'].iloc[3]; ex_ntp = lc[lc.av == 'NTP'].iloc[3]
show_pipeline(ex_pc.kepid, ex_pc.tce_plnt_num, f'Planet candidate — KIC {ex_pc.kepid}'); save('08_pipeline_planet')
show_pipeline(ex_fp.kepid, ex_fp.tce_plnt_num, f'Astrophysical false positive — KIC {ex_fp.kepid}'); save('09_pipeline_afp')
show_pipeline(ex_ntp.kepid, ex_ntp.tce_plnt_num, f'Non-transiting phenomenon — KIC {ex_ntp.kepid}'); save('10_pipeline_ntp')
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for lab, name in [(1, 'Planet candidate'), (0, 'False positive')]:
    m = lc.label.values == lab
    for a, V in zip(ax, [G, L]):
        mu, sd = V[m, :, 0].mean(0), V[m, :, 0].std(0)
        a.plot(mu, label=name, c=PAL[name]); a.fill_between(range(len(mu)), mu - sd/3, mu + sd/3, alpha=.2, color=PAL[name])
ax[0].set_title('Mean global view by class'); ax[1].set_title('Mean local view by class'); ax[0].legend()
save('11_mean_views_by_class')
""")

md(r"""
## 5. 1D CNN on light curves (slide 5)

**Model A — exactly the proposed architecture:** `Input (flux window) → [Conv1D + ReLU → MaxPool] ×2 → Flatten → Dense → Sigmoid`, binary cross-entropy, Adam.

**Model B — extension (dual-view CNN, AstroNet-style):** two convolutional towers read the global and local views; their features are concatenated before the dense head. The local view gives the network a close-up of the transit *shape* (U-shaped planet vs V-shaped binary).

Split again **by star** (70/15/15); the test stars are used **once**, at the end.
""")

code(r"""
lc_tr, lc_va, lc_te = star_split(lc)
idx = {k: d.index.values for k, d in [('tr', lc_tr), ('va', lc_va), ('te', lc_te)]}
y_lc = lc.label.values
for k in idx: print(k, len(idx[k]), 'planet rate', y_lc[idx[k]].mean().round(3))

def augment(Gx, Lx, y):   # light-curve reflection augmentation (transit is time-symmetric)
    return np.concatenate([Gx, Gx[:, ::-1]]), np.concatenate([Lx, Lx[:, ::-1]]), np.concatenate([y, y])

def cnn_simple(n=201):
    inp = layers.Input((n, 1), name='flux_window')
    x = layers.Conv1D(16, 5, activation='relu', padding='same')(inp); x = layers.MaxPool1D(3, 2)(x)   # conv block 1
    x = layers.Conv1D(32, 5, activation='relu', padding='same')(x);  x = layers.MaxPool1D(3, 2)(x)   # conv block 2
    x = layers.Flatten()(x); x = layers.Dense(64, activation='relu')(x); x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation='sigmoid', name='P_planet')(x)
    return keras.Model(inp, out, name='CNN_slide5')

def tower(inp, filters, name):
    x = inp
    for i, f in enumerate(filters):
        x = layers.Conv1D(f, 5, padding='same', activation='relu', name=f'{name}_c{i}a')(x)
        x = layers.Conv1D(f, 5, padding='same', activation='relu', name=f'{name}_c{i}b')(x)
        x = layers.MaxPool1D(3, 2, name=f'{name}_p{i}')(x)
    return layers.Flatten()(x)

def cnn_dual():
    gi, li = layers.Input((201, 1), name='global_view'), layers.Input((61, 1), name='local_view')
    x = layers.Concatenate()([tower(gi, [16, 32, 64], 'g'), tower(li, [16, 32], 'l')])
    x = layers.Dense(128, activation='relu')(x); x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x); x = layers.Dropout(0.3)(x)
    return keras.Model([gi, li], layers.Dense(1, activation='sigmoid', name='P_planet')(x), name='CNN_dual_view')

def compile_fit(model, Xtr_, ytr_, Xva_, yva_, epochs=80):
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy',
                  metrics=[keras.metrics.AUC(name='auc'), keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall')])
    cbs = [keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=6)]
    return model.fit(Xtr_, ytr_, validation_data=(Xva_, yva_), epochs=epochs, batch_size=32, callbacks=cbs, verbose=2)

Gtr, Ltr, ytr_lc = augment(G[idx['tr']], L[idx['tr']], y_lc[idx['tr']])
cnnA = cnn_simple(); cnnA.summary()
hist_A = compile_fit(cnnA, Gtr, ytr_lc, G[idx['va']], y_lc[idx['va']])
cnnA.save('models/cnn_slide5.keras')
""")

code("plot_history(hist_A, 'CNN (slide 5)', '12_cnn_slide5_training_curves')")

code(r"""
cnnB = cnn_dual(); cnnB.summary()
hist_B = compile_fit(cnnB, [Gtr, Ltr], ytr_lc, [G[idx['va']], L[idx['va']]], y_lc[idx['va']])
cnnB.save('models/cnn_dual_view.keras')
plot_history(hist_B, 'Dual-view CNN', '13_cnn_dual_training_curves')
""")

code(r"""
# Architecture diagram drawn from the trained models' real layer shapes
def draw_arch(model, ax, title):
    ls = [l for l in model.layers if not isinstance(l, (layers.Dropout,))]
    ax.set_xlim(0, len(ls)); ax.set_ylim(0, 1); ax.axis('off'); ax.set_title(title, fontsize=13)
    col = {'InputLayer': '#cfd8dc', 'Conv1D': '#2a7de1', 'MaxPooling1D': '#90caf9', 'Flatten': '#ffcc80',
           'Dense': '#e8833a', 'Concatenate': '#ce93d8'}
    for i, l in enumerate(ls):
        k = type(l).__name__; shp = l.output.shape
        ax.add_patch(plt.Rectangle((i + .08, .3), .84, .4, color=col.get(k, '#eee'), ec='k'))
        ax.text(i + .5, .58, k.replace('MaxPooling1D', 'MaxPool').replace('InputLayer', 'Input'), ha='center', fontsize=8, weight='bold')
        ax.text(i + .5, .40, str(tuple(shp[1:])), ha='center', fontsize=7)
        if i: ax.annotate('', (i + .08, .5), (i - .08, .5), arrowprops=dict(arrowstyle='->'))
fig, ax = plt.subplots(2, 1, figsize=(18, 5))
draw_arch(cnnA, ax[0], f'Model A — slide-5 CNN ({cnnA.count_params():,} params)')
draw_arch(keras.Model(cnnB.inputs[0], cnnB.get_layer('g_p2').output), ax[1],
          f'Model B — global-view tower of dual-view CNN ({cnnB.count_params():,} params total; local tower is analogous)')
save('14_cnn_architectures')
""")

md(r"""
## 6. Test once — CNN vs BLS baseline (slide 7)

* **BLS baseline:** the Box-Least-Squares transit SNR at the catalogued period — the classical "how significant is the box-shaped dip?" score.
* **Thresholds** are chosen on the **validation** set (maximise F1) and then applied unchanged to the test stars.
""")

code(r"""
Gte, Lte, yte_lc = G[idx['te']], L[idx['te']], y_lc[idx['te']]
Gva, Lva, yva_lc = G[idx['va']], L[idx['va']], y_lc[idx['va']]

def best_thr(y, s):
    p, r, t = precision_recall_curve(y, s); f = 2*p*r/(p+r+1e-9); return t[np.argmax(f[:-1])]

lc_scores = {
    'BLS SNR (baseline)': (lc.bls_snr.values[idx['va']], lc.bls_snr.values[idx['te']]),
    'CNN – slide 5': (cnnA.predict(Gva, verbose=0).ravel(), cnnA.predict(Gte, verbose=0).ravel()),
    'CNN – dual view': (cnnB.predict([Gva, Lva], verbose=0).ravel(), cnnB.predict([Gte, Lte], verbose=0).ravel()),
}
res = {}
for n, (sva, ste) in lc_scores.items():
    thr = best_thr(yva_lc, sva); m = metrics(yte_lc, ste, thr); m['threshold'] = thr
    m['False alarms'] = int(((ste >= thr) & (yte_lc == 0)).sum()); res[n] = m
lc_results = pd.DataFrame(res).T.round(4)
lc_results.to_csv('screenshots/lightcurve_test_metrics.csv'); display(lc_results)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for n, (_, s) in lc_scores.items():
    f, t, _ = roc_curve(yte_lc, s); ax[0].plot(f, t, lw=2, label=f'{n} (AUC {roc_auc_score(yte_lc, s):.3f})')
    p, r, _ = precision_recall_curve(yte_lc, s); ax[1].plot(r, p, lw=2, label=f'{n} (AP {average_precision_score(yte_lc, s):.3f})')
ax[0].plot([0, 1], [0, 1], 'k:'); ax[0].set(title='ROC — CNN vs BLS on held-out test stars', xlabel='False-positive rate', ylabel='True-positive rate')
ax[1].set(title='Precision–Recall — test stars', xlabel='Recall', ylabel='Precision')
for a in ax: a.legend(loc='lower right' if a is ax[0] else 'lower left')
save('15_cnn_vs_bls_roc_pr')
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, (n, (_, s)) in zip(ax, lc_scores.items()):
    cm = confusion_matrix(yte_lc, s >= res[n]['threshold'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=a, cbar=False, xticklabels=['FP', 'Planet'], yticklabels=['FP', 'Planet'])
    a.set(title=f'{n}\nthr={res[n]["threshold"]:.2f}', xlabel='Predicted', ylabel='Actual')
save('16_confusion_matrices_lightcurve')
""")

code(r"""
# Where do false alarms come from? (slide 8 — AFP = eclipsing binaries etc., NTP = noise/instrument)
te = lc.loc[idx['te']].copy(); te['cnn'] = lc_scores['CNN – dual view'][1]; te['bls'] = lc_scores['BLS SNR (baseline)'][1]
fa = pd.DataFrame({
    'BLS flags as planet': te[te.label == 0].groupby('av').apply(lambda g: (g.bls >= res['BLS SNR (baseline)']['threshold']).mean()),
    'CNN flags as planet': te[te.label == 0].groupby('av').apply(lambda g: (g.cnn >= res['CNN – dual view']['threshold']).mean())})
display((fa * 100).round(1).rename_axis('False-positive type').add_suffix(' (%)'))
(fa * 100).plot.bar(figsize=(7, 4), color=['#999', '#2a7de1']); plt.ylabel('% wrongly flagged'); plt.xticks(rotation=0)
plt.title('False-alarm rate by false-positive type (test stars)'); save('17_false_alarm_breakdown')
""")

code(r"""
summary = pd.concat([tab_results.assign(Data='Catalogue features (15.7k TCEs)'),
                     lc_results[['Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC']].assign(Data='Light curves (1.4k TCEs)')])
display(summary)
summary[['ROC_AUC', 'PR_AUC']].plot.barh(figsize=(9, 6), color=['#2a7de1', '#e8833a']); plt.xlim(0.4, 1)
plt.title('All models — held-out test stars'); save('18_all_models_summary')
json.dump({'tabular': tab_results.to_dict(), 'lightcurve': lc_results.to_dict()}, open('screenshots/metrics.json', 'w'), indent=2)
""")

md(r"""
## 7. Expected outcome: ranked candidate list + human-checkable evidence (slide 9)

The dual-view CNN scores every test-star TCE; the list is sorted by **P(planet)** so an astronomer can inspect the most promising signals first.
""")

code(r"""
rank = te.sort_values('cnn', ascending=False)[['kepid', 'tce_plnt_num', 'period', 'depth', 'bls_snr', 'cnn', 'av']]
rank = rank.rename(columns={'cnn': 'P(planet)', 'av': 'true label'}).reset_index(drop=True); rank.index += 1
rank.to_csv('screenshots/ranked_candidates_test.csv')
lc.assign(split=['train' if i in set(idx['tr']) else 'val' if i in set(idx['va']) else 'test' for i in lc.index]).to_csv('data/lc_index.csv', index=False)
display(rank.head(15).style.background_gradient(subset=['P(planet)'], cmap='Blues').format({'P(planet)': '{:.3f}', 'bls_snr': '{:.1f}', 'period': '{:.3f}'}))
k = 50; print(f'Precision@{k} (top-{k} ranked are real PCs): {(rank.head(k)["true label"] == "PC").mean():.2%}')
""")

code(r"""
fig, axes = plt.subplots(2, 4, figsize=(20, 7))
for a, (_, r) in zip(axes.ravel(), rank.head(8).iterrows()):
    z = np.load(f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz')
    a.plot(z['phase'] * 24, z['flux'], '.', ms=1, alpha=.25, c='gray')
    w = 3 * lc.set_index(['kepid', 'tce_plnt_num']).loc[(r.kepid, r.tce_plnt_num), 'duration']
    a.set_xlim(-w, w); a.set_title(f'#{_} KIC {r.kepid}  P={r["P(planet)"]:.2f}  [{r["true label"]}]', fontsize=10)
    a.set_xlabel('hours from mid-transit')
fig.suptitle('Top-ranked candidates — phase-folded light curves for human inspection', fontsize=14); save('19_top_candidates_lightcurves')
""")

md(r"""
## 8. Conclusions

* **Labels & split:** 15,737 labelled DR24 TCEs; all splits are **by star**, with the test set used once.
* **Catalogue model:** the MLP on the provided CSV features scores close to gradient boosting. Tree models remain a strong, cheap baseline on tabular data.
* **Light-curve CNN:** the slide-5 1D CNN learns transit shapes from real Kepler photometry. The **dual-view extension** adds a close-up of the transit and gives the best CNN results.
* **vs BLS:** BLS SNR only measures *how significant* a dip is, so it flags most eclipsing binaries and many systematics as planets. The CNN looks at the dip's *shape*, which cuts false alarms (see §6). This is the "measurable benefit" slide 8 asked for.
* **Limitations:** only 1,400 light curves (≈1 year each) were downloaded to keep the prototype laptop-sized. Training on all ~15k TCEs with full Q1–Q17 data should improve the CNN further. Results are **screening scores, not confirmations**.
""")

code(r"""
# Save results back to Google Drive (Colab deletes /content when the session ends)
if IN_COLAB:
    !zip -q -r /content/drive/MyDrive/exoplanet_results.zip screenshots models data/lc_index.csv Exoplanet_Finder.ipynb
    print('Saved → My Drive/exoplanet_results.zip')
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(ROOT, "Exoplanet_Finder.ipynb"))
print("notebook written")
