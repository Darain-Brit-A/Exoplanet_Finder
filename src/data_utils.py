"""Shared data loading for the Exoplanet Finder project."""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TCE_CSV = os.path.join(ROOT, "q1_q17_dr24_tce_2026.11.22_04.41.55.csv")
LABEL_CSV = os.path.join(DATA, "dr24_labels.csv")

# Features used by the tabular models. Uncertainty columns are kept because
# poorly-constrained fits are themselves a false-positive signature.
FEATURES = [
    "tce_period", "tce_period_err", "tce_time0bk_err", "tce_impact", "tce_impact_err",
    "tce_duration", "tce_duration_err", "tce_depth", "tce_depth_err", "tce_model_snr",
    "tce_prad", "tce_prad_err", "tce_eqt", "tce_eqt_err", "tce_steff", "tce_steff_err",
    "tce_slogg", "tce_slogg_err", "tce_sradius", "tce_sradius_err", "tce_plnt_num",
]


def load_tce():
    return pd.read_csv(TCE_CSV, comment="#")


def load_labelled():
    """TCE table joined with the DR24 Autovetter training labels.

    PC  (planet candidate)            -> 1
    AFP (astrophysical false positive) -> 0
    NTP (non-transiting phenomenon)    -> 0
    UNK (unknown)                       -> dropped
    """
    tce = load_tce()
    lab = pd.read_csv(LABEL_CSV)
    df = tce.merge(lab, on=["kepid", "tce_plnt_num"], how="inner")
    df = df[df.av_training_set.isin(["PC", "AFP", "NTP"])].copy()
    df["label"] = (df.av_training_set == "PC").astype(int)
    return df.reset_index(drop=True)


LOG_COLS = ["tce_period", "tce_depth", "tce_model_snr", "tce_prad", "tce_duration", "tce_depth_err",
            "tce_prad_err", "tce_period_err", "tce_time0bk_err", "tce_duration_err", "tce_impact_err"]


def prep_X(d):
    """Feature matrix for the tabular models: signed log1p on heavy-tailed columns."""
    import numpy as np
    X = d[FEATURES].copy()
    for c in LOG_COLS:
        X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X.values.astype("float32")
