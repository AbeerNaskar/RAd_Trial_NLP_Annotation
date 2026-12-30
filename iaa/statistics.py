"""Descriptive statistics of the annotations (Supplementary Section R2).
Tokens are space-separated units (the notes are already tokenised); words are tokens with at least one letter."""
import re
from collections import Counter

import numpy as np

from .data import ADJUDICATED, clean_spans, to_level


def words(tokens):
    return sum(any(ch.isalpha() for ch in t) for t in tokens)


def mean_sd(x, digits=1):
    return f"{np.mean(x):.{digits}f} ({np.std(x, ddof=1):.{digits}f})" if len(x) > 1 else "NA"


def median_iqr(x):
    q1, q2, q3 = np.percentile(x, [25, 50, 75]) if len(x) else [np.nan] * 3
    return f"{q2:.4g} ({q1:.4g}-{q3:.4g})"


def percent(part, whole):
    return round(100 * part / whole, 1) if whole else np.nan


def development_phase(phase):
    """One row per annotator and for the adjudicated set."""
    rows, n_adjudicated = [], sum(map(len, phase.spans[ADJUDICATED]))
    for name in phase.annotators + [ADJUDICATED]:
        notes = phase.spans[name]
        per_note = np.array([len(x) for x in notes])
        with_spans = per_note[per_note > 0]
        tokens = [r["text"][s:e].split() for r, spans in zip(phase.rows[name], notes) for _, s, e in spans]
        labels = [lab for spans in notes for lab, _, _ in spans]
        row = {"phase": phase.name, "annotator": name, "notes": len(notes), "spans": int(per_note.sum()),
               "spans per note, median (IQR)": median_iqr(per_note), "spans per note, mean": round(per_note.mean(), 2),
               "spans per annotated note, median (IQR)": median_iqr(with_spans),
               "spans per annotated note, mean (SD)": mean_sd(with_spans, 2),
               "notes without annotation": int((per_note == 0).sum()),
               "notes without annotation (%)": percent((per_note == 0).sum(), len(notes)),
               "span length in tokens, mean (SD)": mean_sd([len(t) for t in tokens]),
               "span length in words, mean (SD)": mean_sd([words(t) for t in tokens]),
               "leaf labels": len(set(labels)), "top-level categories": len({to_level(x, "top") for x in labels}),
               "ratio to adjudicated": round(per_note.sum() / n_adjudicated, 2)}
        top = Counter(to_level(x, "top") for x in labels)
        row.update({f"{t} spans (%)": f"{n} ({percent(n, len(labels))})" for t, n in top.most_common()})
        rows.append(row)
    return rows


# ------------------------------------------------------------------ final annotation set (phase 4)
def unique_spans(row):
    """Spans of one note: exact duplicates counted once, spans without a token dropped."""
    text = row["text"].replace("\n", " ")
    return [x for x in dict.fromkeys(clean_spans(row)) if text[x[1]:x[2]].split()]


def final_set(annotators):
    """One column per annotator: {annotator: {measure: value}}. annotators = {name: [jsonl line]}"""
    out = {}
    for name, rows in annotators.items():
        spans = [unique_spans(r) for r in rows]
        note_tokens = np.array([len(r["text"].split()) for r in rows])
        per_note = np.array([len(x) for x in spans])
        texts = [r["text"][s:e].split() for r, sp in zip(rows, spans) for _, s, e in sp]
        length = np.array([len(t) for t in texts])
        inside = sum(any(s <= m.start() < e for _, s, e in sp)
                     for r, sp in zip(rows, spans) for m in re.finditer(r"\S+", r["text"]))
        overlap = [[y for y in sp if y[0] != x[0] and max(x[1], y[1]) < min(x[2], y[2])] for sp in spans for x in sp]
        flat = [x for sp in spans for x in sp]
        same_ends = sum(any(x[1:] == y[1:] for y in ys) for x, ys in zip(flat, overlap))
        used = Counter(x[0] for x in flat)
        share = np.array(list(used.values())) / max(1, len(flat))
        entropy = -(share * np.log(share)).sum() / np.log(len(share)) if len(share) > 1 else np.nan
        out[name] = {
            "Notes": len(rows), "Tokens, total": int(note_tokens.sum()),
            "Tokens per note, mean (SD)": mean_sd(note_tokens), "Tokens per note, median (IQR)": median_iqr(note_tokens),
            "Words per note, mean (SD)": mean_sd([words(r["text"].split()) for r in rows]),
            "Spans": len(flat), "Spans per note, mean": round(per_note.mean(), 2),
            "Spans per note, median (IQR)": median_iqr(per_note),
            "Spans per 1,000 tokens": round(1000 * len(flat) / note_tokens.sum(), 1),
            "Notes without annotation": int((per_note == 0).sum()),
            "Notes without annotation (%)": percent((per_note == 0).sum(), len(rows)),
            "Tokens inside a span (%)": percent(inside, note_tokens.sum()),
            "Span length, tokens, mean (SD)": mean_sd(length), "Span length, tokens, median (IQR)": median_iqr(length),
            "Span length, words, mean (SD)": mean_sd([words(t) for t in texts]),
            "Single-token spans (%)": percent((length == 1).sum(), len(flat)),
            "Leaf labels used": len(used), "Top-level categories used": len({to_level(x, "top") for x in used}),
            "Leaf labels with < 5 spans": sum(n < 5 for n in used.values()),
            "Label entropy, leaf (0 = one label, 1 = even)": round(entropy, 3),
            "Distinct span texts (%)": percent(len({" ".join(t).lower() for t in texts}), len(flat)),
            "Spans overlapping a span with another label (%)": percent(sum(map(bool, overlap)), len(flat)),
            "Spans with the same boundaries as a span with another label (%)": percent(same_ends, len(flat))}
    return out


def label_counts(annotators, level):
    """Spans and notes per label, all annotators together, most frequent first."""
    spans, notes = Counter(), Counter()
    for rows in annotators.values():
        for r in rows:
            labels = [to_level(x[0], level) for x in unique_spans(r)]
            spans.update(labels)
            notes.update(set(labels))
    return [{"level": level, "label": x, "spans": n, "spans (%)": percent(n, sum(spans.values())), "notes": notes[x]}
            for x, n in sorted(spans.items(), key=lambda t: (-t[1], t[0]))]


def co_occurrence(annotators):
    """Number of notes in which an annotator used both labels anywhere in the note (intermediate level).
    Returns the labels and a symmetric matrix; its diagonal is the number of notes with the label."""
    notes = [{to_level(x[0], "intermediate") for x in unique_spans(r)} for rows in annotators.values() for r in rows]
    family = {"RISK": 0, "MA": 1, "SA": 2, "DISCUSSION": 3}
    n = Counter(x for labels in notes for x in labels)
    order = sorted(n, key=lambda x: (family.get(to_level(x, "top"), 9), -n[x], x))
    present = np.array([[x in labels for x in order] for labels in notes], int)
    return order, present.T @ present
