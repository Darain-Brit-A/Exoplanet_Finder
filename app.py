"""
Exoplanet Finder — interactive demo (slide 9: ranked candidates + human-checkable evidence).

Run:  streamlit run app.py
"""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_utils import FEATURES, load_labelled, prep_X

st.set_page_config(page_title="Exoplanet Finder", page_icon="🔭", layout="wide")


@st.cache_resource
def models():
    from tensorflow import keras
    return (keras.models.load_model("models/cnn_dual_view.keras"),
            keras.models.load_model("models/cnn_slide5.keras"),
            keras.models.load_model("models/tce_mlp.keras"),
            joblib.load("models/tce_preprocessor.joblib"))


@st.cache_data
def data():
    return pd.read_csv("data/lc_index.csv"), load_labelled(), json.load(open("screenshots/metrics.json"))


def load_lc(kepid, n):
    return np.load(f"data/lightcurves/{kepid}_{n}.npz")


cnn_dual, cnn_a, mlp, prep = models()
lc, cat, metrics = data()

st.title("🔭 Deep Learning Exoplanet Finder")
st.caption("Detecting planets from Kepler starlight with a 1D CNN — CIA 1 · Component 1.  "
           "Scores support candidate screening; they do **not** confirm a planet.")

tab1, tab2, tab3, tab4 = st.tabs(["🪐 Inspect a signal", "🏆 Ranked candidates", "🧮 Catalogue-feature model", "📊 Model performance"])

# ---------------------------------------------------------------- inspect
with tab1:
    c1, c2 = st.columns([1, 3])
    with c1:
        split = st.radio("Stars from split", ["test", "val", "train"], horizontal=True)
        sub = lc[lc.split == split].reset_index(drop=True)
        labels = sub.apply(lambda r: f"KIC {r.kepid} · TCE {r.tce_plnt_num} · {r.av}", axis=1)
        i = st.selectbox("Threshold-crossing event", range(len(sub)), format_func=lambda k: labels[k])
        r = sub.iloc[i]
        z = load_lc(r.kepid, r.tce_plnt_num)
        g, l_ = z["global_view"][None, :, None], z["local_view"][None, :, None]
        p_dual = float(cnn_dual.predict([g, l_], verbose=0)[0, 0])
        p_a = float(cnn_a.predict(g, verbose=0)[0, 0])
        st.metric("P(planet) — dual-view CNN", f"{p_dual:.3f}")
        st.metric("P(planet) — slide-5 CNN", f"{p_a:.3f}")
        st.metric("BLS SNR (baseline)", f"{float(z['bls_snr']):.1f}")
        st.write(f"**Archive label:** `{r.av}`  |  period **{r.period:.3f} d**, depth **{r.depth:.0f} ppm**, "
                 f"duration **{r.duration:.2f} h**")
        verdict = "planet-like ✅" if p_dual >= 0.5 else "likely false alarm ❌"
        st.info(f"Model screening verdict: **{verdict}**")
    with c2:
        fig, ax = plt.subplots(2, 2, figsize=(12, 6.5))
        ax[0, 0].plot(z["raw_t"], z["raw_f"], ".", ms=1.2, c="k"); ax[0, 0].set_title("Flattened light curve (segment)")
        ax[0, 0].set_xlabel("time [BKJD]"); ax[0, 0].set_ylabel("relative flux")
        ax[0, 1].plot(z["phase"] * 24, z["flux"], ".", ms=1, alpha=.3, c="gray")
        ax[0, 1].set_xlim(-4 * r.duration, 4 * r.duration); ax[0, 1].set_title("Phase-folded, zoom on transit")
        ax[0, 1].set_xlabel("hours from mid-transit")
        ax[1, 0].plot(z["global_view"], c="#2a7de1"); ax[1, 0].set_title("CNN input — global view (201 bins)")
        ax[1, 1].plot(z["local_view"], "o-", ms=3, c="#e8833a"); ax[1, 1].set_title("CNN input — local view (61 bins)")
        fig.tight_layout(); st.pyplot(fig)

# ---------------------------------------------------------------- ranked
with tab2:
    st.subheader("Ranked candidate list — held-out test stars")
    rk = pd.read_csv("screenshots/ranked_candidates_test.csv", index_col=0)
    k = st.slider("Show top-k", 10, len(rk), 25)
    top = rk.head(k)
    a, b, c = st.columns(3)
    a.metric(f"Precision@{k}", f"{(top['true label'] == 'PC').mean():.0%}")
    b.metric("Test TCEs ranked", len(rk))
    c.metric("Real planet candidates in test", int((rk['true label'] == 'PC').sum()))
    st.dataframe(top.style.background_gradient(subset=["P(planet)"], cmap="Blues")
                 .format({"P(planet)": "{:.3f}", "bls_snr": "{:.1f}", "period": "{:.3f}", "depth": "{:.0f}"}),
                 use_container_width=True, height=520)

# ---------------------------------------------------------------- catalogue
with tab3:
    st.subheader("Score a TCE from its catalogue parameters (MLP trained on 15.7k TCEs)")
    pick = st.selectbox("Start from a catalogue TCE", cat.index[:3000],
                        format_func=lambda k: f"KIC {cat.kepid[k]} · TCE {cat.tce_plnt_num[k]} · {cat.av_training_set[k]}")
    row = cat.loc[[pick], FEATURES].copy()
    cols = st.columns(4)
    for j, f in enumerate(["tce_period", "tce_depth", "tce_duration", "tce_model_snr", "tce_prad", "tce_impact",
                           "tce_steff", "tce_sradius"]):
        row[f] = cols[j % 4].number_input(f, value=float(row[f].iloc[0]) if pd.notna(row[f].iloc[0]) else 0.0,
                                          format="%.4f")
    X = prep["scaler"].transform(prep["imputer"].transform(prep_X(row)))
    p = float(mlp.predict(X, verbose=0)[0, 0])
    st.metric("P(planet) — MLP", f"{p:.3f}")
    st.progress(p)
    st.caption(f"True archive label for the starting TCE: **{cat.av_training_set[pick]}**")

# ---------------------------------------------------------------- metrics
with tab4:
    st.subheader("Held-out test-star performance")
    st.markdown("**Light-curve models (1,400 real Kepler light curves)**")
    st.dataframe(pd.DataFrame(metrics["lightcurve"]).round(3), use_container_width=True)
    st.markdown("**Catalogue-feature models (15,737 TCEs)**")
    st.dataframe(pd.DataFrame(metrics["tabular"]).round(3), use_container_width=True)
    c1, c2 = st.columns(2)
    c1.image("screenshots/15_cnn_vs_bls_roc_pr.png", caption="CNN vs BLS baseline")
    c2.image("screenshots/17_false_alarm_breakdown.png", caption="False alarms by type")
