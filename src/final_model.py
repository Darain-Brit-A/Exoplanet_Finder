"""The final model: a CNN that judges the shape of the dip plus boosted trees that judge its measurements.

Both give a raw score (log-odds). The final score is their average, squashed to 0-1. The CNN is the average of
five trainings of the dual-view design, each on a different 80 % of the training + validation stars.

  python src/final_model.py prepare     collect the model inputs from data/lightcurves into one small file
  python src/final_model.py compare     5-fold comparison of designs on the training + validation stars only
  python src/final_model.py train       train the final model, set its cut-off, then score the test stars once
  python src/final_model.py publish     add the result to the metrics files the app reads
"""
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from evidence import SCALARS, evidence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


INPUTS = os.path.join(ROOT, "data", "final_model_inputs.npz")
FINAL = "Final model"


def one_star(r):
    path = os.path.join(ROOT, "data", "lightcurves", f"{r['kepid']}_{r['tce_plnt_num']}.npz")
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    view, scalars = evidence(z, r["period"], r["duration"] / 24)
    return z["global_view"], z["local_view"], view, scalars


def prepare(workers=6):
    """Turn the light-curve files into one small file with all model inputs, in the order of lc_index.csv."""
    from concurrent.futures import ProcessPoolExecutor
    lc = pd.read_csv(os.path.join(ROOT, "data", "lc_index.csv"))
    with ProcessPoolExecutor(workers) as ex:
        g, l, s, x = (np.stack(v) for v in zip(*ex.map(one_star, lc.to_dict("records"), chunksize=50)))
    np.savez_compressed(INPUTS, g=g, l=l, s=s, x=x, kepid=lc.kepid)
    print("prepared", len(lc), "signals")


def load(splits):
    """Table of signals plus the four model inputs: whole orbit, close-up, second dip, scalars."""
    lc = pd.read_csv(os.path.join(ROOT, "data", "lc_index.csv"))
    with np.load(INPUTS) as z:
        assert (z["kepid"] == lc.kepid).all(), "data/final_model_inputs.npz is out of date: run `prepare` again"
        i = np.flatnonzero(lc.split.isin(splits))
        return lc.iloc[i].reset_index(drop=True), {k: z[k][i] for k in "glsx"}


def pick(d, i):
    return {k: v[i] for k, v in d.items()}


def augment(d, y, copies, rng):
    """Mirror in time (a transit is symmetric), shift by a bin or two, add a little noise."""
    out, n = [], len(y)
    for c in range(copies):
        e = {k: v.copy() for k, v in d.items()}
        if c % 2:
            for k in "gls":
                e[k] = e[k][:, ::-1]
        if c > 1:
            for k, most in (("g", 1), ("l", 2), ("s", 2)):
                move = rng.integers(-most, most + 1, n)
                e[k] = np.stack([np.roll(row, m) for row, m in zip(e[k], move)])
                e[k] = e[k] + rng.normal(0, 1, e[k].shape) * rng.uniform(0, .08, (n, 1))
            e["x"] = e["x"] + rng.normal(0, .02, e["x"].shape)
        out.append(e)
    return {k: np.concatenate([e[k] for e in out]).astype("float32") for k in d}, np.tile(y, copies)


def build(use, x_train, seed):
    """`use` is a string of inputs: g whole orbit, l close-up, s second dip, x scalars."""
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(seed)

    def tower(inp, filters, name):
        x = layers.Reshape((-1, 1), name=f"{name}_in")(inp)
        for i, f in enumerate(filters):
            x = layers.Conv1D(f, 5, padding="same", activation="relu", name=f"{name}_c{i}a")(x)
            x = layers.Conv1D(f, 5, padding="same", activation="relu", name=f"{name}_c{i}b")(x)
            x = layers.MaxPool1D(3, 2, name=f"{name}_p{i}")(x)
        return layers.Flatten()(x)

    inputs, parts = [], []
    for key, name, size, filters in (("g", "whole_orbit", 201, [16, 32, 64]), ("l", "close_up", 61, [16, 32]),
                                     ("s", "second_dip", 61, [8, 16])):
        if key in use:
            inp = layers.Input((size,), name=name)
            inputs.append(inp)
            h = tower(inp, filters, key)
            parts.append(layers.Dropout(.3)(layers.Dense(48, activation="relu")(h)) if "x" in use else h)
    if "x" in use:
        inp = layers.Input((x_train.shape[1],), name="evidence")
        inputs.append(inp)
        norm = layers.Normalization(name="scale")
        norm.adapt(x_train)
        h = layers.Dense(32, activation="relu")(norm(inp))
        parts.append(layers.Dropout(.2)(layers.Dense(32, activation="relu")(h)))
    x = layers.Concatenate()(parts) if len(parts) > 1 else parts[0]
    x = layers.Dropout(.4)(layers.Dense(128 if "x" not in use else 64, activation="relu")(x))
    x = layers.Dropout(.3)(layers.Dense(64 if "x" not in use else 32, activation="relu")(x))
    model = keras.Model(inputs, layers.Dense(1, activation="sigmoid", name="P_planet")(x))
    model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    return model


def fit(use, train, y, val, yv, seed, copies):
    from tensorflow import keras
    big, yb = augment(train, y, copies, np.random.default_rng(seed))
    model = build(use, train["x"], seed)
    inp = lambda d: [d[k] for k in "glsx" if k in use]
    model.fit(inp(big), yb, validation_data=(inp(val), yv), epochs=60, batch_size=64, verbose=0, callbacks=[
        keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=.5, patience=3)])
    return model, inp


def one_job(job):
    """One design, one fold, one seed: scores for the held-out fold."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from sklearn.model_selection import train_test_split
    use, copies, fold, seed, train, y, held = job
    a, b = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=seed)
    model, inp = fit(use, pick(train, a), y[a], pick(train, b), y[b], seed, copies)
    return use, copies, fold, seed, model.predict(inp(held), verbose=0)[:, 0]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def trees():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=250, max_depth=4, learning_rate=.04, subsample=.8, colsample_bytree=.8,
                         reg_lambda=1, random_state=0, n_jobs=4)


DESIGNS = [("gl", 2), ("gl", 4), ("glx", 4), ("gls", 4), ("glsx", 4), ("x", 2)]


def compare(folds=5, seeds=(0,), workers=6, out="screenshots/model_comparison.csv"):
    """Cross-validation on the training + validation stars. The test stars are never loaded here."""
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    lc, d = load(["train", "val"])
    y = lc.label.to_numpy()
    split = list(StratifiedKFold(folds, shuffle=True, random_state=0).split(y, y))
    jobs = [(use, copies, k, seed, pick(d, a), y[a], pick(d, b))
            for use, copies in DESIGNS for seed in seeds for k, (a, b) in enumerate(split)]
    score = {f"{u} x{c}": np.zeros(len(y)) for u, c in DESIGNS}
    with ProcessPoolExecutor(workers) as ex:
        for use, copies, k, seed, s in ex.map(one_job, jobs):
            score[f"{use} x{copies}"][split[k][1]] += s / len(seeds)
    score["trees"] = np.zeros(len(y))
    for a, b in split:
        score["trees"][b] = trees().fit(d["x"][a], y[a]).predict_proba(d["x"][b])[:, 1]
    for name in ("gl x2", "glx x4", "glsx x4"):
        score[f"{name} + trees"] = 1 / (1 + np.exp(-(logit(score[name]) + logit(score["trees"])) / 2))
    pd.DataFrame(score).assign(kepid=lc.kepid, label=y, av=lc.av).to_csv(os.path.join(ROOT, "data", "cv_scores.csv"), index=False)
    rows = []
    for name, s in score.items():
        aucs = [roc_auc_score(y[b], s[b]) for _, b in split]
        rows.append(dict(design=name, ROC_AUC=roc_auc_score(y, s), fold_mean=np.mean(aucs), fold_sd=np.std(aucs)))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(ROOT, out), index=False)
    print(len(y), "stars\n", table.to_string(index=False))


CHOSEN = ("gl", 2)            # the dual-view design; `compare` shows the evidence works better in the trees


def member(job):
    """Train one member of the final model and hand back its weights and held-out scores."""
    use, copies, k, seed, train, y, held = job
    from sklearn.model_selection import train_test_split
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    a, b = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=seed)
    model, inp = fit(use, pick(train, a), y[a], pick(train, b), y[b], seed, copies)
    return k, model.get_weights(), logit(model.predict(inp(held), verbose=0)[:, 0])


def merge(use, weights, x_train):
    """All members in one Keras model: average their raw outputs, then squash to 0-1."""
    from tensorflow import keras
    from tensorflow.keras import layers
    members = []
    for i, w in enumerate(weights):
        m = build(use, x_train, i)
        m.set_weights(w)
        m.layers[-1].activation = keras.activations.linear
        raw = keras.Model(m.inputs, m.outputs[0], name=f"member_{i}")
        members.append(raw)
    inputs = [layers.Input(t.shape[1:], name=t.name) for t in members[0].inputs]
    mean = layers.Average(name="mean")([m(inputs) for m in members])
    return keras.Model(inputs, layers.Activation("sigmoid", name="P_planet")(mean), name="final_cnn")


def train(folds=5, seeds=(1,), workers=5):
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    use, copies = CHOSEN
    lc, d = load(["train", "val"])
    y = lc.label.to_numpy()
    split = list(StratifiedKFold(folds, shuffle=True, random_state=1).split(y, y))
    jobs = [(use, copies, k, s * 10 + k, pick(d, a), y[a], pick(d, b)) for s in seeds for k, (a, b) in enumerate(split)]
    held, weights = np.zeros(len(y)), []
    with ProcessPoolExecutor(workers) as ex:
        for k, w, s in ex.map(member, jobs):
            weights.append(w)
            held[split[k][1]] += s / len(seeds)
    for a, b in split:
        held[b] = (held[b] + logit(trees().fit(d["x"][a], y[a]).predict_proba(d["x"][b])[:, 1])) / 2
    held = 1 / (1 + np.exp(-held))
    # cut-off: best F1 on stars the scoring member had not seen
    p, r, t = precision_recall_curve(y, held)
    cut = float(t[np.argmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9))])
    model = merge(use, weights, d["x"])
    model.save(os.path.join(ROOT, "models", "final_cnn.keras"))
    forest = trees().fit(d["x"], y)
    forest.save_model(os.path.join(ROOT, "models", "final_trees.json"))
    print(f"held-out ROC-AUC on {len(y)} training + validation stars: {roc_auc_score(y, held):.4f}, cut-off {cut:.4f}")

    # ---------------- the test stars, once
    te, dt = load(["test"])
    yt = te.label.to_numpy()
    raw = logit(model.predict([dt[k] for k in "glsx" if k in use], verbose=0)[:, 0])
    s = 1 / (1 + np.exp(-(raw + logit(forest.predict_proba(dt["x"])[:, 1])) / 2))
    flag = s >= cut
    row = {"Precision": precision_score(yt, flag), "Recall": recall_score(yt, flag), "F1": f1_score(yt, flag),
           "ROC_AUC": roc_auc_score(yt, s), "PR_AUC": average_precision_score(yt, s), "threshold": cut,
           "False alarms": int((flag & (yt == 0)).sum())}
    te.assign(score=s, flagged=flag)[["kepid", "tce_plnt_num", "av", "label", "score", "flagged"]].to_csv(
        os.path.join(ROOT, "data", "final_test_scores.csv"), index=False)
    with open(os.path.join(ROOT, "data", "final_model_result.json"), "w") as f:
        json.dump({k: round(float(v), 4) for k, v in row.items()}, f, indent=2)
    print(row)


def publish():
    """Add the final model to screenshots/metrics.json and bootstrap_ci.csv, beside the notebook's results."""
    from sklearn.metrics import roc_auc_score
    from tensorflow import keras
    dual_name = "CNN – dual view"
    shots = os.path.join(ROOT, "screenshots")
    with open(os.path.join(ROOT, "data", "final_model_result.json")) as f:
        row = json.load(f)
    with open(os.path.join(shots, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    for k, v in row.items():
        metrics["lightcurve"][k][FINAL] = v
    with open(os.path.join(shots, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    te, d = load(["test"])
    y = te.label.to_numpy()
    new = pd.read_csv(os.path.join(ROOT, "data", "final_test_scores.csv")).score.to_numpy()
    old = keras.models.load_model(os.path.join(ROOT, "models", "cnn_dual_view.keras")).predict(
        [d["g"][..., None], d["l"][..., None]], verbose=0)[:, 0]
    rng, rows = np.random.default_rng(42), []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        rows.append((roc_auc_score(y[i], new[i]), roc_auc_score(y[i], old[i])))
    new, old = np.array(rows).T
    path = os.path.join(shots, "bootstrap_ci.csv")
    ci = pd.read_csv(path, index_col=0)
    ci.loc[FINAL] = np.quantile(new, [.025, .975])
    ci.loc["final minus dual view"] = np.quantile(new - old, [.025, .975])
    ci.round(4).to_csv(path)
    print(ci.round(4))


if __name__ == "__main__":
    {"prepare": prepare, "compare": compare, "train": train, "publish": publish}[sys.argv[1]]()
