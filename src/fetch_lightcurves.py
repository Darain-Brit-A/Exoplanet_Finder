"""
Step 1 of the light-curve pipeline (PPT slide 4 + 6).

Downloads real Kepler long-cadence light curves from MAST for a balanced
subset of labelled DR24 TCEs, then applies the preprocessing pipeline:

    raw light curve -> remove outliers -> flatten trend -> normalise -> windows

Each TCE becomes two 1-D CNN inputs (the "flux windows" from slide 5):
    * global view : whole orbit phase-folded, 201 bins
    * local view  : +/- 2 transit durations around the dip, 61 bins

A classical Box Least Squares (BLS) statistic is also computed for every TCE
as the baseline requested on slide 7.

Downloads use the system `curl` (Windows certificate store) because Python's
SSL verification is intercepted on this machine.

Usage:  python src/fetch_lightcurves.py --n-per-class 700 --workers 16
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "lightcurves")
MAST = "https://archive.stsci.edu/missions/kepler/lightcurves"
N_QUARTERS = 4           # ~1 year of data per star
GLOBAL_BINS, LOCAL_BINS = 201, 61


def curl(url, out=None, timeout=90):
    cmd = ["curl", "-sS", "-f", "--retry", "3", "-m", str(timeout), url]
    if os.name == "nt":                      # Windows-only flag (antivirus TLS interception)
        cmd.insert(1, "--ssl-no-revoke")
    if out:
        cmd += ["-o", out]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="ignore")[:200])
    return r.stdout


def load_star(kepid, tmpdir):
    s = f"{int(kepid):09d}"
    base = f"{MAST}/{s[:4]}/{s}/"
    listing = curl(base).decode(errors="ignore")
    files = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", listing)))
    if not files:
        raise RuntimeError("no light curves")
    # take N contiguous quarters from the middle of the mission
    mid = max(0, len(files) // 2 - N_QUARTERS // 2)
    files = files[mid:mid + N_QUARTERS]
    ts, fs = [], []
    for f in files:
        path = os.path.join(tmpdir, f)
        curl(base + f, path)
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            t = np.array(d["TIME"], float)
            fl = np.array(d["PDCSAP_FLUX"], float)
            q = np.array(d["SAP_QUALITY"])
        os.remove(path)
        m = np.isfinite(t) & np.isfinite(fl) & (q == 0)
        t, fl = t[m], fl[m]
        if len(fl) < 100:
            continue
        ts.append(t)
        fs.append(fl / np.nanmedian(fl))      # per-quarter normalisation
    if not ts:
        raise RuntimeError("empty light curve")
    return np.concatenate(ts), np.concatenate(fs)


def preprocess(t, f, period, t0, dur_days):
    """Remove outliers -> flatten trend (transit masked) -> normalise."""
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) < 1.5 * dur_days
    # 1. remove upward outliers (flares, cosmic rays) with a robust sigma clip
    med = np.median(f)
    mad = 1.4826 * np.median(np.abs(f - med))
    keep = f <= med + 5 * mad                    # <= so that noise-free readings stay
    t, f, phase, in_transit = t[keep], f[keep], phase[keep], in_transit[keep]
    # 2. flatten long-term trend with a running median, ignoring in-transit points
    win = 145                                   # ~3 days of 29.4-min cadences
    f_oot = f.copy()
    f_oot[in_transit] = np.interp(t[in_transit], t[~in_transit], f[~in_transit]) \
        if (~in_transit).sum() > 10 else np.median(f)
    trend = median_filter(f_oot, size=win, mode="nearest")
    flat = f / trend
    return t, flat, phase


def bin_view(phase, flux, lo, hi, nbins):
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(phase, edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    view = np.full(nbins, np.nan)
    for b in range(nbins):
        sel = ok & (idx == b)
        if sel.any():
            view[b] = np.median(flux[sel])
    # fill empty bins by interpolation
    good = np.isfinite(view)
    if good.sum() < 3:
        raise RuntimeError("too few bins")
    view[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), view[good])
    return view


def normalise(view):
    """3. normalise: median -> 0, deepest point -> -1 (Shallue & Vanderburg 2018)."""
    v = view - np.median(view)
    depth = -v.min()
    return v / depth if depth > 0 else v


def make_views(t, f, period, t0, dur):
    """Everything the models and charts need from one light curve (all times in days)."""
    t, flat, phase = preprocess(t, f, period, t0, dur)
    # 4. windows: global (full orbit) and local (around transit)
    gview = normalise(bin_view(phase, flat, -0.5 * period, 0.5 * period, GLOBAL_BINS))
    lview = normalise(bin_view(phase, flat, -2 * dur, 2 * dur, LOCAL_BINS))
    # BLS baseline statistic at the catalogued period / duration
    noise = 1.4826 * np.median(np.abs(flat - np.median(flat)))
    bls = BoxLeastSquares(t, flat, dy=np.full_like(flat, max(noise, 1e-6)))
    stats = bls.compute_stats(period, dur, t0)
    depth, depth_err = stats["depth"]
    bls_snr = depth / depth_err if depth_err > 0 else 0.0
    odd, even = stats["depth_odd"][0], stats["depth_even"][0]
    # a raw strip of the flattened light curve for "human-checkable evidence"
    return dict(
        global_view=gview.astype(np.float32), local_view=lview.astype(np.float32),
        bls_snr=np.float32(bls_snr), bls_depth=np.float32(depth),
        odd_even=np.float32(abs(odd - even) / max(depth_err, 1e-9)),
        raw_t=t[:3000], raw_f=flat[:3000].astype(np.float32),    # raw_t: float32 is too coarse for full Julian dates
        phase=phase.astype(np.float32), flux=flat.astype(np.float32))


def process_tce(row, tmpdir):
    out_path = os.path.join(OUT, f"{int(row.kepid)}_{int(row.tce_plnt_num)}.npz")
    if not os.path.exists(out_path):
        t, f = load_star(row.kepid, tmpdir)
        views = make_views(t, f, row.tce_period, row.tce_time0bk, row.tce_duration / 24.0)
        part = out_path[:-4] + ".part.npz"       # rename only when complete: a stopped run leaves no broken file
        np.savez_compressed(part, **views)
        os.replace(part, out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=700)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from data_utils import load_labelled
    df = load_labelled()
    # one TCE per star keeps the star-level split clean; skip very long periods
    df = df[df.tce_period < 120].drop_duplicates("kepid")
    pos = df[df.label == 1].sample(args.n_per_class, random_state=42)
    neg = df[df.label == 0].sample(args.n_per_class, random_state=42)
    subset = pd.concat([pos, neg]).sample(frac=1, random_state=42)
    subset.to_csv(os.path.join(DATA, "lc_subset.csv"), index=False)
    print(f"Fetching {len(subset)} TCEs ({args.n_per_class} per class)", flush=True)

    tmpdir = tempfile.mkdtemp(prefix="kepler_")
    ok, fail, reasons = 0, 0, Counter()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process_tce, r, tmpdir): r for r in subset.itertuples()}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result(); ok += 1
            except Exception as e:  # noqa: BLE001
                fail += 1
                reasons[f"{type(e).__name__}: {str(e).strip()[:100]}"] += 1
            if i % 50 == 0:
                print(f"{i}/{len(subset)}  ok={ok} fail={fail}", flush=True)
    print(f"done ok={ok} fail={fail}")
    for why, n in reasons.most_common(5):
        print(f"  {n} x {why}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
