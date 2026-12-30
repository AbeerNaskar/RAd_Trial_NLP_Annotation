"""Krippendorff's nominal alpha on linked spans (Supplementary Section M4)."""
from itertools import combinations

import numpy as np

from .bootstrap import estimate, mean, totals
from .data import to_level
from .f1 import label_list
from .matching import candidates, overlap_matrix, pair_one_to_one


def link_spans(spans, tau, matching):
    """Group the spans of one note into units, whatever their label. spans = [(annotator, label, start, end)].
    lenient:    all spans that are linked directly or through other spans form one unit.
    one-to-one: the spans of every annotator pair are paired first; the pairs are then merged, largest overlap first,
                and a merge that would put two spans of one annotator in a unit is skipped."""
    overlap = overlap_matrix([x[2:] for x in spans], [x[2:] for x in spans])
    by_annotator = {}
    for i, x in enumerate(spans):
        by_annotator.setdefault(x[0], []).append(i)
    links = []
    for a, b in combinations(sorted(by_annotator), 2):
        ia, ib = by_annotator[a], by_annotator[b]
        part = overlap[np.ix_(ia, ib)]
        if matching == "lenient":
            pairs = np.argwhere(candidates(part, tau))
        else:
            same = np.array([[spans[i][1] == spans[j][1] for j in ib] for i in ia], float)
            pairs = pair_one_to_one(part, tau, same)
        links += [(-part[i, j], ia[i], ib[j]) for i, j in pairs]

    unit_of = {i: {i} for i in range(len(spans))}                    # every span starts as a unit of its own
    for _, i, j in sorted(links):
        u, v = unit_of[i], unit_of[j]
        if u is v:
            continue
        if matching != "lenient" and {spans[k][0] for k in u} & {spans[k][0] for k in v}:
            continue
        u |= v
        for k in v:
            unit_of[k] = u
    return [[spans[i] for i in u] for u in {id(u): u for u in unit_of.values()}.values()]


def alpha(counts, m):
    """alpha = 1 - (n - 1) * sum(n1u * n0u) / ((m - 1) * N1 * N0).
    Last axis of `counts`: number of units, N1 (ratings 'label present'), sum of n1u * n0u over units."""
    units, n1, disagree = np.moveaxis(counts, -1, 0)
    n = units * m
    den = (m - 1) * n1 * (n - n1)
    out = np.full(den.shape, np.nan)
    return np.divide(den - (n - 1) * disagree, den, out=out, where=den > 0)


def krippendorff(phase, annotators, weights, levels, tau, matching):
    """Micro alpha (ratings of all labels together) and macro alpha (mean over labels) at every level."""
    m = len(annotators)
    labels = {lv: {lab: i for i, lab in enumerate(label_list(phase, lv))} for lv in levels}
    counts = {lv: np.zeros((phase.n_notes, len(labels[lv]), 3)) for lv in levels}
    for d in range(phase.n_notes):
        units = link_spans([(a, *x) for a in annotators for x in phase.spans[a][d]], tau, matching)
        for lv in levels:
            counts[lv][d, :, 0] = len(units)
            for unit in units:
                used_by = {}                                         # label -> annotators who used it in this unit
                for a, lab, _, _ in unit:
                    used_by.setdefault(to_level(lab, lv), set()).add(a)
                for lab, who in used_by.items():
                    counts[lv][d, labels[lv][lab], 1:] += len(who), len(who) * (m - len(who))
    rows = []
    for lv in levels:
        info = {"phase": phase.name, "matching": matching, "level": lv, "tau": tau}
        total = totals(weights, counts[lv])
        rows.append({**info, "average": "micro", **estimate(alpha(total.sum(1), m))})
        rows.append({**info, "average": "macro", **estimate(mean(alpha(total, m), 1))})
    return rows
