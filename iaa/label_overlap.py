"""Label overlap: which different labels do annotators give to the same text? (Supplementary Section M5)

For labels A and B:  c = matched span pairs in which one annotator used A and the other B
                     u = matched span pairs in which A or B was used
Smoothed Jaccard:    Js = (c + k * J0) / (u + k),   J0 = sum(c) / sum(u) over all label pairs
"""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .bootstrap import ratio, totals
from .data import clean_label, raw_spans, to_level
from .matching import candidates, overlap_matrix


def trim(text, start, end):
    """Remove spaces and punctuation at both ends. None if no letter or digit is left."""
    start, end = max(0, start), min(len(text), end)
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return (start, end) if start < end else None


def spans_at_level(row, level):
    """Spans of one note as (start, end, label), each counted once."""
    out = set()
    for label, s, e in raw_spans(row):
        ends = trim(row["text"], s, e)
        if ends:
            out.add((*ends, to_level(clean_label(label), level)))
    return sorted(out)


def matched_labels(a, b, tau):
    """One-to-one matching of the spans of two annotators, whatever their labels. Priorities: (1) most pairs with the
    same label, (2) most pairs, (3) largest overlap (shared / union). Returns [(label of a, label of b)]."""
    if not a or not b:
        return []
    if a > b:                                                    # fixed order: the result does not depend on who is first
        return [(y, x) for x, y in matched_labels(b, a, tau)]
    ok = candidates(overlap_matrix([x[:2] for x in a], [x[:2] for x in b]), tau)
    k = min(len(a), len(b)) + 1
    score = np.zeros(ok.shape)
    for i, j in np.argwhere(ok):
        shared = min(a[i][1], b[j][1]) - max(a[i][0], b[j][0])
        union = max(a[i][1], b[j][1]) - min(a[i][0], b[j][0])
        score[i, j] = (k * k if a[i][2] == b[j][2] else 0) + k + shared / union
    rows, cols = linear_sum_assignment(score, maximize=True)
    return [(a[i][2], b[j][2]) for i, j in zip(rows, cols) if ok[i, j]]


def label_overlap(phase, annotators, weights, level, tau, k=10):
    """One row per pair of labels with at least one matched pair in which either label was used (u > 0).
    Also returns how often each label was used (for choosing the labels of the heatmap)."""
    spans = {a: [spans_at_level(r, level) for r in phase.rows[a]] for a in annotators}
    used = Counter(x[2] for notes in spans.values() for note in notes for x in note)
    labels = sorted(used)
    index = {lab: i for i, lab in enumerate(labels)}
    first, second = np.triu_indices(len(labels), 1)
    both = np.zeros((phase.n_notes, len(labels), len(labels)))   # matched pairs labelled (A, B), stored with A <= B
    for a, b in combinations(annotators, 2):
        for d in range(phase.n_notes):
            for x, y in matched_labels(spans[a][d], spans[b][d], tau):
                i, j = sorted((index[x], index[y]))
                both[d, i, j] += 1
    same = np.einsum("dii->di", both)
    any_use = both.sum(2) + both.sum(1) - same                   # matched pairs in which the label was used
    c = totals(weights, both[:, first, second])
    n = totals(weights, any_use)
    u = n[:, first] + n[:, second] - c
    j0 = np.nan_to_num(ratio(c.sum(1), u.sum(1)))
    js = (c + k * j0[:, None]) / (u + k)
    low, high = np.percentile(js[1:], [2.5, 97.5], axis=0)
    rows = [{"phase": phase.name, "level": level, "label_1": labels[first[p]], "label_2": labels[second[p]],
             "c": int(c[0, p]), "u": int(u[0, p]), "estimate": js[0, p], "ci_low": low[p], "ci_high": high[p]}
            for p in range(len(first)) if u[0, p] > 0]
    return rows, used


def highest_pairs(rows, n=5):
    """The n label pairs with the highest overlap (at least one matched pair with both labels)."""
    return sorted((r for r in rows if r["c"] > 0),
                  key=lambda r: (-r["estimate"], -r["c"], r["label_1"], r["label_2"]))[:n]
