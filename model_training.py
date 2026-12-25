import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SEED = 42
keras.utils.set_random_seed(SEED)               # Python, NumPy and TensorFlow
tf.config.experimental.enable_op_determinism()
os.makedirs('models/retrained', exist_ok=True)   # the app uses models/

# ---------------- features ----------------
FEATURES = ['tce_period', 'tce_period_err', 'tce_time0bk_err',
            'tce_impact', 'tce_impact_err', 'tce_duration', 'tce_duration_err',
            'tce_depth', 'tce_depth_err', 'tce_model_snr',
            'tce_prad', 'tce_prad_err', 'tce_eqt', 'tce_eqt_err',
            'tce_steff', 'tce_steff_err', 'tce_slogg', 'tce_slogg_err',
            'tce_sradius', 'tce_sradius_err', 'tce_plnt_num']

LOG_COLS = ['tce_period', 'tce_depth', 'tce_model_snr', 'tce_prad', 'tce_duration',
            'tce_depth_err', 'tce_prad_err', 'tce_period_err', 'tce_time0bk_err',
            'tce_duration_err', 'tce_impact_err']

raw = pd.read_csv('q1_q17_dr24_tce_2026.11.22_04.41.55.csv', comment='#')
lab = pd.read_csv('data/dr24_labels.csv')
df = raw.merge(lab, on=['kepid', 'tce_plnt_num'])
df = df[df.av_training_set.isin(['PC', 'AFP', 'NTP'])].reset_index(drop=True)
df['label'] = (df.av_training_set == 'PC').astype(int)      # planet candidate = 1


def star_split(frame, seed=SEED):
    # 70 / 15 / 15 split grouped by star, so no star is in two sets
    gss1 = GroupShuffleSplit(1, test_size=0.30, random_state=seed)
    tr, tmp = next(gss1.split(frame, groups=frame.kepid))
    rest = frame.iloc[tmp]
    gss2 = GroupShuffleSplit(1, test_size=0.50, random_state=seed)
    va, te = next(gss2.split(rest, groups=rest.kepid))
    return frame.iloc[tr], rest.iloc[va], rest.iloc[te]


def prep_X(d):
    # log-compress heavy-tailed features
    X = d[FEATURES].copy()
    for c in LOG_COLS:
        X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X.values.astype('float32')


tr_df, va_df, te_df = star_split(df)
imputer, scaler = SimpleImputer(strategy='median'), StandardScaler()
Xtr = scaler.fit_transform(imputer.fit_transform(prep_X(tr_df)))   # fit on train only
Xva = scaler.transform(imputer.transform(prep_X(va_df)))
Xte = scaler.transform(imputer.transform(prep_X(te_df)))
ytr, yva, yte = tr_df.label.values, va_df.label.values, te_df.label.values
cw = {0: 1.0, 1: (ytr == 0).sum() / (ytr == 1).sum()}         # class weights

# ---------------- MLP on catalogue features ----------------
mlp = keras.Sequential([
    layers.Input((Xtr.shape[1],)),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
], name='TCE_MLP')
mlp.compile(optimizer=keras.optimizers.Adam(1e-3),
            loss='binary_crossentropy',
            metrics=[keras.metrics.AUC(name='auc'),
                     keras.metrics.Precision(name='precision'),
                     keras.metrics.Recall(name='recall')])
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15,
                                  restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max',
                                      factor=0.5, patience=6),
]
hist_mlp = mlp.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=150,
                   batch_size=128, class_weight=cw, callbacks=callbacks, verbose=2)
mlp.save('models/retrained/tce_mlp.keras')

# ---------------- classical baselines ----------------
baselines = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                            class_weight='balanced', n_jobs=-1,
                                            random_state=SEED),
    'XGBoost': XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=cw[1], eval_metric='auc',
                             random_state=SEED, n_jobs=-1),
}
for name, model in baselines.items():
    model.fit(Xtr, ytr)

# ---------------- light-curve inputs for the CNNs ----------------
lc_meta = pd.read_csv('data/lc_subset.csv')
missing = [r for r in lc_meta.itertuples() if not os.path.exists(f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz')]
if missing:                                     # a partial set would be split differently and mix test stars into training
    raise SystemExit(f'{len(missing)} light curves are missing. Run: python src/fetch_lightcurves.py')
rows, G, L = [], [], []
for r in lc_meta.itertuples():
    p = f'data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz'
    z = np.load(p)
    G.append(z['global_view'])                  # whole orbit, 201 bins
    L.append(z['local_view'])                   # close-up of transit, 61 bins
    rows.append(dict(kepid=r.kepid, label=r.label))
lc = pd.DataFrame(rows)
G = np.stack(G)[..., None]                      # (N, 201, 1)
L = np.stack(L)[..., None]                      # (N, 61, 1)
y_lc = lc.label.values

lc_tr, lc_va, lc_te = star_split(lc)
itr, iva = lc_tr.index.values, lc_va.index.values

# time-reversal augmentation (a transit is symmetric in time)
Gtr = np.concatenate([G[itr], G[itr][:, ::-1]])
Ltr = np.concatenate([L[itr], L[itr][:, ::-1]])
ytr_lc = np.concatenate([y_lc[itr], y_lc[itr]])
Gva, Lva, yva_lc = G[iva], L[iva], y_lc[iva]


# ---------------- CNN models ----------------
def cnn_simple(n=201):
    # slide-5 architecture: [Conv+ReLU -> MaxPool] x2 -> Flatten -> Dense -> Sigmoid
    inp = layers.Input((n, 1), name='flux_window')
    x = layers.Conv1D(16, 5, activation='relu', padding='same')(inp)
    x = layers.MaxPool1D(3, 2)(x)
    x = layers.Conv1D(32, 5, activation='relu', padding='same')(x)
    x = layers.MaxPool1D(3, 2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation='sigmoid', name='P_planet')(x)
    return keras.Model(inp, out, name='CNN_slide5')


def tower(inp, filters, name):
    # stack of conv blocks (2 convs + max-pool each)
    x = inp
    for i, f in enumerate(filters):
        x = layers.Conv1D(f, 5, padding='same', activation='relu',
                          name=f'{name}_c{i}a')(x)
        x = layers.Conv1D(f, 5, padding='same', activation='relu',
                          name=f'{name}_c{i}b')(x)
        x = layers.MaxPool1D(3, 2, name=f'{name}_p{i}')(x)
    return layers.Flatten()(x)


def cnn_dual():
    # dual-view CNN: global tower + local tower, joined before the dense head
    gi = layers.Input((201, 1), name='global_view')
    li = layers.Input((61, 1), name='local_view')
    x = layers.Concatenate()([tower(gi, [16, 32, 64], 'g'),
                              tower(li, [16, 32], 'l')])
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation='sigmoid', name='P_planet')(x)
    return keras.Model([gi, li], out, name='CNN_dual_view')


def compile_fit(model, X_train, y_train, X_val, y_val, epochs=80):
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='binary_crossentropy',
                  metrics=[keras.metrics.AUC(name='auc'),
                           keras.metrics.Precision(name='precision'),
                           keras.metrics.Recall(name='recall')])
    cbs = [
        keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max',
                                          factor=0.5, patience=6),
    ]
    return model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=epochs, batch_size=32, callbacks=cbs, verbose=2)


cnnA = cnn_simple()
cnnA.summary()
hist_A = compile_fit(cnnA, Gtr, ytr_lc, Gva, yva_lc)
cnnA.save('models/retrained/cnn_slide5.keras')

cnnB = cnn_dual()
cnnB.summary()
hist_B = compile_fit(cnnB, [Gtr, Ltr], ytr_lc, [Gva, Lva], yva_lc)
cnnB.save('models/retrained/cnn_dual_view.keras')
