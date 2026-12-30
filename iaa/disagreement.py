"""Types of label disagreement (Supplementary Section M2 and Figure 12)."""
from itertools import combinations

import numpy as np

from .bootstrap import estimate, ratio, totals
from .data import to_level
from .matching import agreeing_spans, overlap_matrix, pair_one_to_one

TYPES = ("one annotator only", "within-category", "between-category")


def disagreement_type(span, others):
    """Type of a span that has no agreeing span; others = all spans of the other annotator in the same note.
    Any overlap counts, whatever its size. If spans of several labels overlap it, the largest overlap decides
    (ties: within-category). None = overlapped by a span with the same label: only the extent differs, so it is not
    a label disagreement."""
    label, s, e = span
    top, best = to_level(label, "top"), {}
    for other, s2, e2 in others:
        shared = min(e, e2) - max(s, s2)
        if shared <= 0:
            continue
        if other == label:
            return None
        kind = "within-category" if to_level(other, "top") == top else "between-category"
        best[kind] = max(best.get(kind, 0), shared / max(e - s, e2 - s2))
    if not best:
        return "one annotator only"
    return "within-category" if best.get("within-category", -1) >= best.get("between-category", -1) \
        else "between-category"


def disagreement_types(phase, weights, tau, matching):
    """Share of each type among the label disagreements of all annotator pairs."""
    counts = np.zeros((phase.n_notes, len(TYPES)))
    for a, b in combinations(phase.annotators, 2):
        for d, (sa, sb) in enumerate(zip(phase.spans[a], phase.spans[b])):
            agreed_a, agreed_b = set(), set()
            for label in {x[0] for x in sa} & {x[0] for x in sb}:
                ia = [i for i, x in enumerate(sa) if x[0] == label]
                ib = [j for j, x in enumerate(sb) if x[0] == label]
                hit_a, hit_b = agreeing_spans(overlap_matrix([sa[i][1:] for i in ia], [sb[j][1:] for j in ib]),
                                              tau, matching)
                agreed_a |= {ia[i] for i in hit_a}
                agreed_b |= {ib[j] for j in hit_b}
            for own, other, agreed in ((sa, sb, agreed_a), (sb, sa, agreed_b)):
                for i, span in enumerate(own):
                    kind = None if i in agreed else disagreement_type(span, other)
                    if kind:
                        counts[d, TYPES.index(kind)] += 1
    total = totals(weights, counts)
    return [{"phase": phase.name, "matching": matching, "tau": tau, "type": kind, "spans": int(total[0, k]),
             **estimate(ratio(total[:, k], total.sum(1)))} for k, kind in enumerate(TYPES)]


def same_label_overlaps(phase, tau):
    """Every pair of overlapping spans with the same label, with its overlap ratio (Supplementary Figure 6)."""
    rows = []
    for a, b in combinations(phase.annotators, 2):
        for sa, sb in zip(phase.spans[a], phase.spans[b]):
            for label in {x[0] for x in sa} & {x[0] for x in sb}:
                overlap = overlap_matrix([x[1:] for x in sa if x[0] == label], [x[1:] for x in sb if x[0] == label])
                paired = set(pair_one_to_one(overlap, tau))
                for i, j in np.argwhere(overlap > 0):
                    status = "agreed" if (i, j) in paired else "below tau" if overlap[i, j] < tau else "already paired"
                    rows.append({"phase": phase.name, "pair": f"{a} vs {b}", "label": label,
                                 "overlap": overlap[i, j], "status": status})
    return rows
