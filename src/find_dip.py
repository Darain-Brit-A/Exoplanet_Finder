"""Find a repeating dip in a light curve when the orbit is not known.

Box Least Squares (BLS) search. The strongest peak is often a fake: Kepler drifts for a day or so after
every pause, and one deep glitch can look like a repeating dip. So readings next to pauses are dropped,
and each candidate orbit is scored by its *weakest* group of dips instead of by all dips together.
"""
import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

LONGEST_DIP = 0.55       # days (13 hours)


def flatten(t, f, window=2.0, edge=1.0):
    """Divide out slow changes (running median) and drop spikes and readings near pauses."""
    size = max(3, int(round(window / np.median(np.diff(t)))))
    flat = f / median_filter(f, size=size, mode="nearest")
    noise = 1.4826 * np.median(np.abs(flat - np.median(flat)))
    starts = np.r_[t[0], t[1:][np.diff(t) > .7]]
    ends = np.r_[t[:-1][np.diff(t) > .7], t[-1]]
    piece = np.searchsorted(starts, t, side="right") - 1
    keep = (t - starts[piece] > edge) & (ends[piece] - t > edge / 2) & (flat <= np.median(flat) + 5 * noise)
    return t[keep], flat[keep], max(noise, 1e-9)


def average(t, f, width):
    """Average neighbouring readings into slots of `width` days (skips gaps)."""
    _, slot = np.unique(np.floor((t - t[0]) / width), return_inverse=True)
    n = np.bincount(slot)
    return np.bincount(slot, t) / n, np.bincount(slot, f) / n, 1 / np.sqrt(n)


def weakest_group(t, flat, noise, period, middle, duration):
    """Signal-to-noise ratio of the weakest group of dips: odd, even, early, late, all but the deepest.

    A real orbit shows the dip in every group. One glitch, or half the true orbit, leaves a group empty.
    """
    number = np.round((t - middle) / period)
    inside = np.abs(t - middle - number * period) < duration / 2
    number, dip = np.unique(number[inside], return_inverse=True)
    n = np.bincount(dip)
    lost = np.bincount(dip, 1 - flat[inside])            # light missing in each single dip
    number, lost, n = number[n >= 2], lost[n >= 2], n[n >= 2]
    if len(n) < 3:
        return 0.0
    late = np.arange(len(n)) >= len(n) / 2
    groups = [number % 2 == 0, number % 2 == 1, late, ~late, np.arange(len(n)) != np.argmax(lost / n)]
    if not all(g.any() for g in groups):
        return 0.0
    return float(min(lost[g].sum() / n[g].sum() for g in groups) * np.sqrt(n.sum()) / noise)


def find_dip(t, f, shortest=0.6):
    """Best orbit, middle of one dip and dip duration (all in days), and the signal-to-noise ratio.

    At least three dips must fit in the recording, so the longest orbit tried is a third of its length.
    """
    t, flat, noise = flatten(np.asarray(t, float), np.asarray(f, float))
    if len(t) < 100 or (t[-1] - t[0]) / 3 <= shortest:
        raise ValueError("The recording is too short to search for a repeating dip. A few weeks work best.")
    span = t[-1] - t[0]
    longest = span / 3
    edges = np.geomspace(shortest, longest, int(np.ceil(np.log2(longest / shortest))) + 1)
    best = (0, 0, 0, -1)
    for low, high in zip(edges, edges[1:]):
        # transits last longer on longer orbits: about 3 hours at 4 days around a Sun-like star
        typical = 0.12 * (low / 4) ** (1 / 3)
        durations = np.unique(np.clip(typical * np.array([.5, 1, 1.7, 2.6]), 0.05, min(LONGEST_DIP, 0.3 * low)))
        # step so that the first and last dip drift apart by less than half the shortest dip
        step = durations.min() / (2 * span * high)
        # long orbits have long dips, so coarser readings are enough and much faster
        x, y, scale = average(t, flat, durations.min() / 2)
        found = BoxLeastSquares(x, y, dy=noise * scale).power(
            1 / np.arange(1 / high, 1 / low, step), durations, objective="snr", oversample=3)
        power = found.power.copy()
        for _ in range(8):                       # the strongest separate peaks of this range of orbits
            i = int(np.argmax(power))
            p, m, d = (float(v[i]) for v in (found.period, found.transit_time, found.duration))
            snr = weakest_group(t, flat, noise, p, m, d)
            if snr > best[3]:
                best = p, m, d, snr
            power[np.abs(found.period / p - 1) < .01] = -np.inf
    # second, finer look around the winner
    p, m, d, snr = best
    if snr <= 0:
        raise ValueError("No repeating dip was found.")
    fine = np.linspace(p - 2 * p * d / span, p + 2 * p * d / span, 300)
    x, y, scale = average(t, flat, d / 8)
    found = BoxLeastSquares(x, y, dy=noise * scale).power(
        fine, np.clip(d * np.array([.6, .8, 1, 1.25, 1.5]), 0.04, min(LONGEST_DIP, .4 * p)), objective="snr", oversample=10)
    i = int(np.argmax(found.power))
    refined = tuple(float(v[i]) for v in (found.period, found.transit_time, found.duration))
    snr2 = weakest_group(t, flat, noise, *refined)
    return (*refined, snr2) if snr2 >= .9 * snr else best
