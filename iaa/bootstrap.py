"""Percentile bootstrap over notes. Row 0 of every array is the original data, rows 1..B are the resamples."""
import warnings

import numpy as np


def bootstrap_weights(n_notes, n_boot, seed):
    """weights[b, d] = how many times note d was drawn in resample b (row 0: every note once)."""
    rng = np.random.default_rng(seed)
    draws = [np.bincount(rng.integers(0, n_notes, size=n_notes), minlength=n_notes) for _ in range(n_boot)]
    return np.vstack([np.ones(n_notes)] + draws).astype(float)


def totals(weights, counts):
    """Add counts per note (first axis = notes) over the notes of every resample."""
    return np.tensordot(weights, counts, axes=(1, 0))


def ratio(num, den):
    """num / den, undefined (nan) where den is 0."""
    out = np.full(np.broadcast(num, den).shape, np.nan)
    return np.divide(num, den, out=out, where=np.asarray(den) > 0)


def mean(x, axis):
    """Mean that leaves undefined values out."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def estimate(values):
    """Point estimate from the original data and 95% CI = 2.5th and 97.5th percentiles of the resamples."""
    boot = values[1:][~np.isnan(values[1:])]
    low, high = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
    return {"estimate": float(values[0]), "ci_low": float(low), "ci_high": float(high)}
