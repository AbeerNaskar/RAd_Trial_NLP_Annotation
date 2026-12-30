"""Decide which spans of two raters agree (Supplementary Section M2)."""
import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 1e-9


def overlap_matrix(spans_a, spans_b):
    """overlap[i, j] = shared characters / length of the longer span. Spans are given as (start, end)."""
    if not spans_a or not spans_b:
        return np.zeros((len(spans_a), len(spans_b)))
    a, b = np.array(spans_a, float), np.array(spans_b, float)
    shared = np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0])
    longer = np.maximum((a[:, 1] - a[:, 0])[:, None], (b[:, 1] - b[:, 0])[None, :])
    return np.clip(shared, 0, None) / longer


def candidates(overlap, tau):
    """True where two spans overlap by at least tau."""
    return (overlap > 0) & (overlap >= tau - EPS)


def pair_one_to_one(overlap, tau, same_label=None):
    """Pair the spans of two raters so that each span is used at most once: as many pairs as possible, then
    (only if same_label is given) as many pairs with the same label as possible, then the largest total overlap.
    Returns [(i, j)]."""
    ok = candidates(overlap, tau)
    if not ok.any():
        return []
    big = min(overlap.shape) + 1.0                       # larger than any possible sum of overlaps
    score = big + overlap if same_label is None else big * (big + 1) + big * same_label + overlap
    rows, cols = linear_sum_assignment(np.where(ok, score, 0.0), maximize=True)
    return [(i, j) for i, j in zip(rows, cols) if ok[i, j]]


def agreeing_spans(overlap, tau, matching):
    """Indices of the spans of each rater that agree.
    one-to-one: a span agrees if it is paired. lenient: a span agrees if any span of the other rater matches it."""
    if matching == "lenient":
        ok = candidates(overlap, tau)
        return set(np.flatnonzero(ok.any(1))), set(np.flatnonzero(ok.any(0)))
    pairs = pair_one_to_one(overlap, tau)
    return {i for i, _ in pairs}, {j for _, j in pairs}


def count_abc(spans_a, spans_b, tau, matching):
    """a = agreements, b = spans of rater B without a match, c = spans of rater A without a match."""
    in_a, in_b = agreeing_spans(overlap_matrix(spans_a, spans_b), tau, matching)
    return (len(in_a) + len(in_b)) / 2, len(spans_b) - len(in_b), len(spans_a) - len(in_a)
