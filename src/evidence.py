"""Extra evidence for the final model, measured from the light curve. The orbit, the time and the duration of the
dip are given: by NASA's search for the project's data, by the user or our own search in the app.

The dual-view CNN sees every dip scaled to the same depth, so it cannot know how deep the dip is, whether
odd and even dips differ, or whether there is a second dip. Those are the classic signs of two stars
eclipsing each other. This file measures them.
"""
import numpy as np

from fetch_lightcurves import LOCAL_BINS, bin_view

SCALARS = ["log depth", "log signal-to-noise", "log odd-even difference", "log orbit", "log duration",
           "log duration / orbit", "second dip / main dip", "log second dip signal-to-noise", "log scatter",
           "V shape", "wing level"]


def second_dip(phase, flux, period, duration, noise):
    """Where the deepest other dip is (as a phase in days), its depth, and its signal-to-noise ratio."""
    away = np.abs(phase) > min(1.5 * duration, .25 * period)
    if away.sum() < 20:
        return .5 * period, 0.0, 0.0
    width = max(duration, period / 400)
    # count from the main dip (0) to the next one (period), so a dip half an orbit later is not cut in two
    slot = np.floor((phase[away] % period) / (width / 2)).astype(int)
    n = np.bincount(slot)
    total = np.bincount(slot, 1 - flux[away])
    n2, total2 = n[:-1] + n[1:], total[:-1] + total[1:]              # windows one duration wide, half overlapping
    if len(n2) == 0:
        return .5 * period, 0.0, 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(n2 >= 4, total2 / np.sqrt(n2) / noise, 0)
    i = int(np.argmax(snr))
    if snr[i] <= 0:
        return .5 * period, 0.0, 0.0
    centre = (i + 1) * width / 2
    return centre - period * (centre > period / 2), float(total2[i] / n2[i]), float(snr[i])


def evidence(z, period, duration):
    """(view of the second dip, scalar features) from the output of make_views. Period and duration in days."""
    phase, flux = np.asarray(z["phase"], float), np.asarray(z["flux"], float)
    noise = max(1.4826 * np.median(np.abs(flux - np.median(flux))), 1e-7)
    depth = max(float(z["bls_depth"]), 1e-7)
    centre, depth2, snr2 = second_dip(phase, flux, period, duration, noise)
    moved = (phase - centre + period / 2) % period - period / 2
    half = min(2 * duration, period / 2)
    try:
        view = bin_view(moved, flux, -half, half, LOCAL_BINS)
        view = np.clip((view - np.median(flux)) / depth, -2, 1)     # on the scale of the main dip
    except RuntimeError:
        view = np.zeros(LOCAL_BINS)
    local = np.asarray(z["local_view"], float)
    middle, side = local[27:34].mean(), np.r_[local[18:22], local[39:43]].mean()
    log = lambda x: float(np.log10(max(x, 1e-9)))
    scalars = [log(depth), log(max(float(z["bls_snr"]), .1)), log(max(float(z["odd_even"]), .01)), log(period),
               log(duration), log(duration / period), float(np.clip(depth2 / depth, 0, 2)), log(max(snr2, .1)), log(noise),
               float(side - middle), float(np.r_[local[:12], local[-12:]].mean())]
    return view.astype("float32"), np.array(scalars, "float32")
