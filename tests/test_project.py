"""Run with:  python -m pytest tests -q"""
import ast
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

import data_utils
import fetch_lightcurves as fl
from find_dip import find_dip


def star(period=5.0, t0=2.0, duration=0.15, depth=0.002, days=90, noise=2e-4, seed=0):
    """A made-up star: slow brightness waves, noise, a pause in the recording and a repeating dip."""
    t = np.arange(0, days, 0.0204)
    t = t[(t < 40) | (t > 42)]
    f = 1 + 0.003 * np.sin(2 * np.pi * t / 17) + np.random.default_rng(seed).normal(0, noise, len(t))
    f[np.abs((t - t0 + period / 2) % period - period / 2) < duration / 2] -= depth
    return t, f


# ---------------------------------------------------------------- data
def test_no_star_is_in_two_sets():
    lc = pd.read_csv("data/lc_index.csv")
    assert lc.groupby("kepid").split.nunique().max() == 1


def test_training_script_and_app_use_the_same_features():
    tree = ast.parse(open("model_training.py", encoding="utf-8").read())
    lists = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("FEATURES", "LOG_COLS")}
    assert lists["FEATURES"] == data_utils.FEATURES
    assert lists["LOG_COLS"] == data_utils.LOG_COLS


# ---------------------------------------------------------------- cleaning and folding
def test_views_show_the_dip_in_the_middle():
    t, f = star()
    z = fl.make_views(t, f, 5.0, 2.0, 0.15)
    assert z["global_view"].shape == (201,) and z["local_view"].shape == (61,)
    assert abs(int(z["global_view"].argmin()) - 100) <= 2
    assert z["local_view"].min() == pytest.approx(-1)
    assert z["bls_depth"] == pytest.approx(0.002, rel=.1)


def test_a_failed_download_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(fl, "OUT", str(tmp_path))
    monkeypatch.setattr(fl, "load_star", lambda *a: star())
    def stop(path, **k):
        open(path, "wb").close()
        raise KeyboardInterrupt
    monkeypatch.setattr(fl.np, "savez_compressed", stop)
    row = pd.Series(dict(kepid=1, tce_plnt_num=1, tce_period=5.0, tce_time0bk=2.0, tce_duration=3.6))
    with pytest.raises(KeyboardInterrupt):
        fl.process_tce(row, str(tmp_path))
    assert not (tmp_path / "1_1.npz").exists()


def test_full_julian_dates_keep_their_precision():
    t, f = star()
    z = fl.make_views(t + 2458000, f, 5.0, 2458002.0, 0.15)
    assert np.diff(z["raw_t"]).min() == pytest.approx(0.0204, rel=.01)


def test_a_file_without_noise_keeps_its_dip():
    t, _ = star()
    f = np.where(np.abs((t - 2 + 2.5) % 5 - 2.5) < .075, .99, 1.0)      # e.g. typed by hand or rounded
    assert fl.make_views(t, f, 5.0, 2.0, 0.15)["bls_depth"] == pytest.approx(.01, rel=.05)
    assert find_dip(t, f)[0] == pytest.approx(5.0, rel=.005)


def test_training_script_leaves_the_published_models_alone():
    code = open("model_training.py", encoding="utf-8").read()
    saved = re.findall(r"\.save\('([^']+)'\)", code)
    assert len(saved) == 3 and all(p.startswith("models/retrained/") for p in saved)


# ---------------------------------------------------------------- dip search
@pytest.mark.parametrize("period", [1.7, 5.0, 21.3])
def test_search_finds_the_orbit(period):
    t, f = star(period=period)
    p, t0, d, snr = find_dip(t, f)
    assert p == pytest.approx(period, rel=.005)
    assert abs((t0 - 2 + period / 2) % period - period / 2) < .05
    assert snr > 20


def test_search_is_not_fooled_by_noise_or_one_glitch():
    t, f = star(depth=0)
    f[(t > 60) & (t < 60.2)] -= .01
    try:
        assert find_dip(t, f)[3] < 20
    except ValueError:
        pass


def test_search_refuses_a_short_recording():
    with pytest.raises(ValueError):
        find_dip(*star(days=2))


# ---------------------------------------------------------------- models and app
def test_models_reproduce_the_published_scores():
    from tensorflow import keras
    want = json.load(open("screenshots/metrics.json", encoding="utf-8"))["lightcurve"]
    lc = pd.read_csv("data/lc_index.csv").query("split == 'test'")
    views = []
    for k, n in zip(lc.kepid, lc.tce_plnt_num):
        with np.load(f"data/lightcurves/{k}_{n}.npz") as z:
            views.append((z["global_view"], z["local_view"]))
    g, l = (np.stack(v)[..., None] for v in zip(*views))
    score = keras.models.load_model("models/cnn_dual_view.keras").predict([g, l], verbose=0)[:, 0]
    name = next(k for k in want["threshold"] if "dual" in k)
    flagged = score >= want["threshold"][name]
    y = lc.label.to_numpy() == 1
    assert (flagged & y).sum() / flagged.sum() == pytest.approx(want["Precision"][name], abs=1e-3)
    assert (flagged & y).sum() / y.sum() == pytest.approx(want["Recall"][name], abs=1e-3)


def app_code():
    """The app's own functions, without opening a page."""
    path = os.path.join(ROOT, "app.py")
    space = {"__file__": path, "__name__": "app"}
    exec(open(path, encoding="utf-8").read().split("st.navigation(")[0], space)
    return space


def test_final_model_reproduces_its_published_scores_from_raw_light_curves():
    app, want = app_code(), json.load(open("screenshots/metrics.json", encoding="utf-8"))["lightcurve"]
    saved = pd.read_csv("data/final_test_scores.csv")
    flag = saved.score >= want["threshold"]["Final model"]
    assert (flag & (saved.label == 1)).sum() / flag.sum() == pytest.approx(want["Precision"]["Final model"], abs=1e-3)
    lc = pd.read_csv("data/lc_index.csv").set_index("kepid")
    for r in saved.iloc[::15].itertuples():                  # the same way the app scores an uploaded file
        with np.load(f"data/lightcurves/{r.kepid}_{r.tce_plnt_num}.npz") as z:
            z = {k: z[k] for k in z.files}
        x = app["measure"](z, lc.period[r.kepid], lc.duration[r.kepid] / 24)[1][None]
        score = app["final_score"](z["global_view"][None], z["local_view"][None], x)[0]
        assert score == pytest.approx(r.score, abs=2e-3)


def test_reasons_add_up_to_the_score():
    app = app_code()
    with np.load("data/final_model_inputs.npz") as z:
        g, l, x = z["g"][:5], z["l"][:5], z["x"][:5]
    used = sorted(i for group in app["GROUPS"].values() for i in group)
    assert used == list(range(x.shape[1]))                   # every measurement is shown once
    parts = app["tree_parts"](x)
    assert np.abs(parts[:, -1]).max() < .2                   # the part the chart leaves out is small
    raw = app["cnn_raw"](g, l) / 2 + parts.sum(1) / 2
    assert 1 / (1 + np.exp(-raw)) == pytest.approx(app["final_score"](g, l, x))


def test_a_second_dip_is_measured():
    from evidence import SCALARS, evidence
    t, f = star(period=5.0, depth=.004)
    f[np.abs((t - 4.5 + 2.5) % 5 - 2.5) < .075] -= .002       # half an orbit later, half as deep
    x = dict(zip(SCALARS, evidence(fl.make_views(t, f, 5.0, 2.0, .15), 5.0, .15)[1]))
    assert x["second dip / main dip"] == pytest.approx(.5, abs=.12)
    t, f = star(period=5.0, depth=.004)
    x = dict(zip(SCALARS, evidence(fl.make_views(t, f, 5.0, 2.0, .15), 5.0, .15)[1]))
    assert x["second dip / main dip"] < .1


def test_simple_baselines_match_the_published_table():
    from fair_checks import simple_scores
    want = pd.read_csv("screenshots/simple_baselines.csv", index_col=0)
    y, scores = simple_scores()
    for name, (s, cut) in scores.items():
        assert ((s >= cut) & (y == 0)).sum() == want.loc[name, "False alarms"]
        assert ((s >= cut) & (y == 1)).sum() == want.loc[name, "Found"]


def test_app_warns_when_there_is_no_dip():
    app = run_app("check")
    app.segmented_control(key="how").set_value("A light curve file").run()
    app.toggle[0].set_value(True).run()
    app.number_input(key="p-eg").set_value(61.3).run()          # the wrong orbit
    assert not app.exception, app.exception
    assert any("no clear dip" in w.value for w in app.warning)


def test_app_refuses_time_in_seconds():
    t, f = star()
    file = io.BytesIO(pd.DataFrame({"time": t * 86400, "flux": f}).to_csv(index=False).encode())
    file.name = "seconds.csv"
    with pytest.raises(ValueError, match="days"):
        app_code()["read_light_curve"](file)


def upload(data, name):
    file = io.BytesIO(data)
    file.name = name
    return file


def fits_file(time, flux, form="D"):
    from astropy.io import fits
    out = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column("TIME", form, array=time), fits.Column("FLUX", "D", array=flux)])]).writeto(out)
    return out.getvalue()


def test_app_reads_every_common_file_format():
    t, f = star()
    table, read = pd.DataFrame({"time": t, "flux": f}), app_code()["read_light_curve"]
    files = [upload(b"# a comment\n" + table.to_csv(index=False, sep=sep).encode(), "a.csv") for sep in ",;\t "]
    for file in [*files, upload(fits_file(t, f), "a.fits")]:
        time, flux = read(file)
        assert np.allclose(time, t) and np.allclose(flux, f / np.median(f))


def test_app_refuses_files_that_would_freeze_it():
    """Small files that used to hang the app or fill the memory."""
    t, f = star()
    gaps = pd.DataFrame({"time": np.concatenate([t, t + 3e5]), "flux": np.concatenate([f, f])}).to_csv(index=False)
    lists = np.empty(2, object)
    lists[0], lists[1] = np.zeros(1000), np.zeros(1)
    for file, why in [(upload(b',"a' * 20000 + b"\n1,2\n", "a.csv"), "first line"),
                      (upload(gaps.encode(), "a.csv"), "4,000 days"),
                      (upload(fits_file(lists, np.ones(2), "PD()"), "a.fits"), "one number per row")]:
        assert why in app_code()["open_light_curve"](file)[2]


def test_app_refuses_an_impossible_orbit():
    app = run_app("check")
    app.segmented_control(key="how").set_value("A light curve file").run()
    app.toggle[0].set_value(True).run()
    app.number_input(key="d-eg").set_value(1e-6).run()
    app.number_input(key="p-eg").set_value(1e-6).run()
    assert not app.exception and "at least" in app.error[0].value


def test_only_this_computer_can_open_the_app():
    import tomllib
    with open(".streamlit/config.toml", "rb") as f:
        assert tomllib.load(f)["server"]["address"] == "localhost"


def run_app(page):
    """Open one page. AppTest cannot follow st.navigation, so the page function is called directly."""
    from streamlit.testing.v1 import AppTest
    path = os.path.join(ROOT, "app.py")
    source = open(path, encoding="utf-8").read().split("st.navigation(")[0].replace("__file__", repr(path))
    app = AppTest.from_string(f"{source}\n{page}()\n", default_timeout=110).run()
    assert not app.exception, app.exception
    return app


@pytest.mark.parametrize("page", ["candidates", "check", "results", "method"])
def test_every_page_opens(page):
    assert run_app(page).title


def test_app_finds_the_orbit_of_the_example():
    app = run_app("check")
    app.segmented_control(key="how").set_value("A light curve file").run()
    app.toggle[0].set_value(True).run()
    app.number_input(key="p-eg").set_value(None).run()
    next(b for b in app.button if b.label == "Find the dip for me").click().run()
    assert not app.exception, app.exception
    assert app.number_input(key="p-eg").value == pytest.approx(96.915, rel=.001)
    assert "Found a clear dip" in app.success[0].value
