"""Fair comparisons: do the networks beat simple rules, and how much of a difference is luck?

  python src/fair_checks.py simple      simple rules on the same signals -> screenshots/simple_baselines.csv, gain_over_simple.csv
  python src/fair_checks.py repeats     each CNN design trained 5 times, 5-fold, on the training + validation
                                        stars only -> screenshots/repeat_runs.csv (several minutes)
  python src/fair_checks.py short       the final model on ~70-day recordings, with and without NASA's orbit
                                        -> screenshots/short_recordings.csv (a few minutes)
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import final_model as fm

SHOTS = os.path.join(fm.ROOT, "screenshots")
RULE, SIMPLE = "Duration / orbit (one number)", "Logistic regression (11 measurements)"
RATIO = fm.SCALARS.index("log duration / orbit")


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def best_cut(y, s):
    p, r, t = precision_recall_curve(y, s)
    return t[np.argmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9))]


def interval(y, *scores, n=2000):
    """95 % interval of the ROC-AUC, or of the gain of the first score over the second. Resamples the stars only."""
    rng, out = np.random.default_rng(42), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a = [roc_auc_score(y[i], s[i]) for s in scores]
        out.append(a[0] - (a[1] if len(a) > 1 else 0))
    return np.quantile(out, [.025, .975])


def simple_scores():
    """Same recipe as the notebook's models: learn on the training stars, cut-off on validation, score test."""
    (tr, dtr), (va, dva), (te, dte) = (fm.load([s]) for s in ("train", "val", "test"))
    model = logistic().fit(dtr["x"], tr.label)
    score = {RULE: lambda x: -x[:, RATIO], SIMPLE: lambda x: model.predict_proba(x)[:, 1]}   # planets: short dips
    return te.label.to_numpy(), {k: (f(dte["x"]), best_cut(va.label, f(dva["x"]))) for k, f in score.items()}


def simple():
    y, scores = simple_scores()
    av = fm.load(["test"])[0].av
    both, d = fm.load(["train", "val"])
    held = {RULE: -d["x"][:, RATIO], SIMPLE: cross_val_predict(logistic(), d["x"], both.label, method="predict_proba",
            cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]}
    rows = []
    for name, (s, cut) in scores.items():
        flag, (lo, hi) = s >= cut, interval(y, s)
        rows.append({"model": name, "Precision": precision_score(y, flag), "Recall": recall_score(y, flag),
                     "F1": f1_score(y, flag), "ROC_AUC": roc_auc_score(y, s),
                     "PR_AUC": average_precision_score(y, s), "low": lo, "high": hi,
                     "False alarms": int((flag & (y == 0)).sum()), "Found": int((flag & (y == 1)).sum()),
                     "AFP": int((flag & av.eq("AFP")).sum()), "NTP": int((flag & av.eq("NTP")).sum()),
                     "ROC_AUC on 1190": roc_auc_score(both.label, held[name])})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(SHOTS, "simple_baselines.csv"), index=False)
    print(table.to_string(index=False))
    from tensorflow import keras
    d = fm.load(["test"])[1]
    dual = keras.models.load_model(os.path.join(fm.ROOT, "models", "cnn_dual_view.keras")).predict(
        [d["g"][..., None], d["l"][..., None]], verbose=0)[:, 0]
    final = pd.read_csv(os.path.join(fm.ROOT, "data", "final_test_scores.csv")).score.to_numpy()
    plain = scores[SIMPLE][0]
    gains = pd.DataFrame([dict(model=n, gain=roc_auc_score(y, s) - roc_auc_score(y, plain), **dict(zip(("low", "high"), interval(y, s, plain))))
                          for n, s in (("Dual-view CNN", dual), ("Final model", final))]).round(4)
    gains.to_csv(os.path.join(SHOTS, "gain_over_simple.csv"), index=False)
    print("ROC-AUC gain over logistic regression\n", gains.to_string(index=False))


def small_cnn(seed):
    """The CNN from the proposal (slide 5): whole orbit only, two convolution layers."""
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([layers.Input((201,)), layers.Reshape((201, 1)),
                          layers.Conv1D(16, 5, activation="relu", padding="same"), layers.MaxPool1D(3, 2),
                          layers.Conv1D(32, 5, activation="relu", padding="same"), layers.MaxPool1D(3, 2),
                          layers.Flatten(), layers.Dense(64, activation="relu"), layers.Dropout(.4),
                          layers.Dense(1, activation="sigmoid")])
    m.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy")
    return m


def one_run(job):
    import tensorflow as tf
    from tensorflow import keras
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    design, fold, seed, train, y, held = job
    if design == "dual":
        return design, fold, seed, fm.one_job(("gl", 2, fold, seed, train, y, held))[-1]
    a, b = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=seed)
    big, yb = fm.augment(fm.pick(train, a), y[a], 2, np.random.default_rng(seed))
    m = small_cnn(seed)
    m.fit(big["g"], yb, validation_data=(train["g"][b], y[b]), epochs=60, batch_size=64, verbose=0, callbacks=[
        keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=.5, patience=3)])
    return design, fold, seed, m.predict(held["g"], verbose=0)[:, 0]


def repeats(seeds=5, workers=6):
    from concurrent.futures import ProcessPoolExecutor
    lc, d = fm.load(["train", "val"])                        # the test stars are never loaded here
    y = lc.label.to_numpy()
    split = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
    jobs = [(m, k, s, fm.pick(d, a), y[a], fm.pick(d, b))
            for m in ("small", "dual") for s in range(seeds) for k, (a, b) in enumerate(split)]
    raw = {m: np.zeros((seeds, len(y))) for m in ("small", "dual")}
    with ProcessPoolExecutor(workers) as ex:
        for m, k, s, p in ex.map(one_run, jobs):
            raw[m][s, split[k][1]] = fm.logit(p)
    tree = np.zeros(len(y))
    for a, b in split:
        tree[b] = fm.logit(fm.trees().fit(d["x"][a], y[a]).predict_proba(d["x"][b])[:, 1])
    rows = []
    for m, name in (("small", "Slide-5 CNN"), ("dual", "Dual-view CNN")):
        one = [roc_auc_score(y, s) for s in raw[m]]
        rows.append(dict(model=f"{name}, one training", ROC_AUC=np.mean(one), low=min(one), high=max(one), range="5 trainings"))
    five = raw["dual"].mean(0)
    final = (five + tree) / 2
    for name, s in (("Five dual-view CNNs, averaged", five), ("Trees on measurements", tree), ("Five CNNs + trees", final)):
        rows.append(dict(model=name, ROC_AUC=roc_auc_score(y, s), **dict(zip(("low", "high"), interval(y, s))), range="95% interval"))
    for name, a, b in (("gain: dual view over slide-5 (five each)", five, raw["small"].mean(0)),
                       ("gain: adding trees to five CNNs", final, five), ("gain: adding five CNNs to trees", final, tree)):
        rows.append(dict(model=name, ROC_AUC=roc_auc_score(y, a) - roc_auc_score(y, b),
                         **dict(zip(("low", "high"), interval(y, a, b))), range="95% interval"))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(SHOTS, "repeat_runs.csv"), index=False)
    print(table.to_string(index=False))


def one_strip(r):
    """Score inputs from the first ~70 days only, with NASA's orbit and with the orbit our own search finds."""
    from fetch_lightcurves import make_views
    from find_dip import find_dip
    with np.load(os.path.join(fm.ROOT, "data", "lightcurves", f"{r['kepid']}_{r['tce_plnt_num']}.npz")) as z:
        t, f = z["raw_t"].astype(float), z["raw_f"].astype(float)
    out = dict(kepid=r["kepid"], label=r["label"], period=r["period"], days=t[-1] - t[0], found=np.nan, snr=0.)
    for how in ("nasa", "search"):
        try:
            orbit = (r["period"], r["tce_time0bk"], r["duration"] / 24)
            if how == "search":
                *orbit, out["snr"] = find_dip(t, f)
                out["found"] = orbit[0]
            z = make_views(t, f, *orbit)
            out[how] = z["global_view"], z["local_view"], fm.evidence(z, orbit[0], orbit[2])[1]
        except (RuntimeError, ValueError):
            out[how] = None                                   # the app gives no score here: counted as not flagged
    return out


def short(workers=6):
    from concurrent.futures import ProcessPoolExecutor
    from data_utils import load_labelled
    lc = fm.load(["test"])[0].merge(load_labelled()[["kepid", "tce_plnt_num", "tce_time0bk"]], on=["kepid", "tce_plnt_num"])
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(one_strip, lc.to_dict("records"), chunksize=5))
    from tensorflow import keras
    from xgboost import XGBClassifier
    cnn, forest = keras.models.load_model(os.path.join(fm.ROOT, "models", "final_cnn.keras")), XGBClassifier()
    forest.load_model(os.path.join(fm.ROOT, "models", "final_trees.json"))
    cut = pd.read_json(os.path.join(fm.ROOT, "data", "final_model_result.json"), typ="series")["threshold"]
    y, rows = lc.label.to_numpy(), []
    for how, name in (("nasa", "About 70 days, NASA's orbit"), ("search", "About 70 days, our dip search")):
        s = np.zeros(len(y))
        ok = [i for i, o in enumerate(out) if o[how] is not None]
        g, l, x = (np.stack(v) for v in zip(*(out[i][how] for i in ok)))
        raw = fm.logit(cnn.predict([g, l], verbose=0)[:, 0]) + fm.logit(forest.predict_proba(x)[:, 1])
        s[ok] = 1 / (1 + np.exp(-raw / 2))
        flag = s >= cut
        rows.append({"input": name, "ROC_AUC": roc_auc_score(y, s), "Precision": precision_score(y, flag),
                     "Recall": recall_score(y, flag), "False alarms": int((flag & (y == 0)).sum()), "Not scored": len(y) - len(ok)})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(SHOTS, "short_recordings.csv"), index=False)
    print("median days", round(float(np.median([o["days"] for o in out])), 1), "\n", table.to_string(index=False))
    o = pd.DataFrame(out).query("period < 20")
    right = (o.found / o.period - 1).abs() < .01
    clear = o.snr >= 20
    print(f"dip search, orbits under 20 days: right for {right.sum()} of {len(o)}; when clear, {(right & clear).sum()} of {clear.sum()}")


if __name__ == "__main__":
    {"simple": simple, "repeats": repeats, "short": short}[sys.argv[1]]()
