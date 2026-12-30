"""F1 between annotators and against the adjudicated reference (Supplementary Sections M2 and M3)."""
from itertools import combinations

import numpy as np

from .bootstrap import estimate, mean, ratio, totals
from .data import ADJUDICATED, to_level
from .matching import count_abc


def f1(counts):
    """F1 = 2a / (2a + b + c); the last axis of `counts` holds (a, b, c)."""
    a, b, c = np.moveaxis(counts, -1, 0)
    return ratio(2 * a, 2 * a + b + c)


def spans_by_label(notes, level):
    """For every note: {label at this level: [(start, end), ...]}"""
    out = []
    for spans in notes:
        groups = {}
        for label, s, e in spans:
            groups.setdefault(to_level(label, level), []).append((s, e))
        out.append(groups)
    return out


def counts_per_note(notes_a, notes_b, labels, tau, matching):
    """Array (note, label, 3) with a, b and c of two raters. Only spans with the same label are compared."""
    out = np.zeros((len(notes_a), len(labels), 3))
    for d, (ga, gb) in enumerate(zip(notes_a, notes_b)):
        for i, label in enumerate(labels):
            if label in ga or label in gb:
                out[d, i] = count_abc(ga.get(label, []), gb.get(label, []), tau, matching)
    return out


def label_list(phase, level):
    return sorted({to_level(lab, level) for notes in phase.spans.values() for spans in notes for lab, _, _ in spans})


def between_annotators(phase, weights, level, tau, matching, sets):
    """Agreement between annotators.
    sets = {name of the set: annotators}. Returns three lists of rows:
    overall (micro and macro F1 of every set), per annotator pair, and per label (first set only)."""
    labels = label_list(phase, level)
    groups = {a: spans_by_label(phase.spans[a], level) for a in phase.annotators}
    pairs = {p: totals(weights, counts_per_note(groups[p[0]], groups[p[1]], labels, tau, matching))
             for p in combinations(phase.annotators, 2)}                       # (resample, label, 3) for every pair
    info = {"phase": phase.name, "matching": matching, "level": level, "tau": tau}
    overall, per_pair, per_label = [], [], []

    for p, counts in pairs.items():                                            # one pair: add the labels
        per_pair.append({**info, "pair": f"{p[0]} vs {p[1]}", **estimate(f1(counts.sum(1)))})

    for k, (name, members) in enumerate(sets.items()):
        counts = sum(c for p, c in pairs.items() if set(p) <= set(members))    # add the pairs of the set
        label_f1 = f1(counts)                                                  # one F1 for every label
        overall.append({**info, "set": name, "average": "micro", **estimate(f1(counts.sum(1)))})
        overall.append({**info, "set": name, "average": "macro", **estimate(mean(label_f1, 1))})
        if k == 0:
            for i, label in enumerate(labels):
                support = sum(len(g.get(label, [])) for a in members for g in groups[a])
                if support:
                    per_label.append({**info, "label": label, "support": support, **estimate(label_f1[:, i])})
    return overall, per_pair, per_label


def against_adjudicated(phase, weights, level, tau, matching):
    """Agreement of every annotator with the adjudicated reference, and overall:
    micro = counts added over the annotators, macro = mean of the annotators' macro F1."""
    labels = label_list(phase, level)
    reference = spans_by_label(phase.spans[ADJUDICATED], level)
    counts = np.stack([totals(weights, counts_per_note(reference, spans_by_label(phase.spans[a], level),
                                                       labels, tau, matching)) for a in phase.annotators], 1)
    micro, macro = f1(counts.sum(2)), mean(f1(counts), 2)                      # (resample, annotator)
    info = {"phase": phase.name, "matching": matching, "level": level, "tau": tau}
    rows = []
    for i, a in enumerate(phase.annotators):
        rows.append({**info, "annotator": a, "average": "micro", **estimate(micro[:, i])})
        rows.append({**info, "annotator": a, "average": "macro", **estimate(macro[:, i])})
    rows.append({**info, "annotator": "Overall", "average": "micro", **estimate(f1(counts.sum((1, 2))))})
    rows.append({**info, "annotator": "Overall", "average": "macro", **estimate(mean(macro, 1))})
    return rows
