"""Read the annotation files, line the notes up across annotators, and clean labels and span boundaries.

A span is a tuple (label, start, end); `end` is exclusive, offsets are characters in the note.
"""
import glob
import json
import os
import re

ADJUDICATED = "Adjudicated"


# ------------------------------------------------------------------ reading
def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as err:
                    raise SystemExit(f"{path}, line {number}: not valid JSON ({err})")
    return rows


def raw_spans(row):
    """Spans of one line. Both Doccano export formats are accepted:
    {"entities": [{"label": L, "start_offset": s, "end_offset": e}, ...]}  or  {"label": [[s, e, L], ...]}"""
    if row.get("entities"):
        return [(x["label"], x["start_offset"], x["end_offset"]) for x in row["entities"]]
    return [(lab, s, e) for s, e, lab in row.get("label") or []]


# ------------------------------------------------------------------ labels
def clean_label(label):
    """Give labels from earlier versions of the scheme their full path:
    MH_DISCUSSION -> DISCUSSION_MH, SU_ALCOHOL -> RISK_SU_ALCOHOL."""
    label = re.sub(r"\b(\w+)_DISCUSSION\b", r"DISCUSSION_\1", label.strip())
    return re.sub(r"\b(SR_|SU_|NEURO_|NE_|MH_|OTH|PS_)(\w+)\b", r"RISK_\1\2", label)


def to_level(label, level):
    """leaf: RISK_MH_ANXIETY    intermediate: RISK_MH    top: RISK"""
    parts = label.split("_")
    return {"leaf": label, "intermediate": "_".join(parts[:2]), "top": parts[0]}[level]


# ------------------------------------------------------------------ span boundaries (Supplementary Section M1)
def move_start(text, i):
    """First character of a span: skip leading spaces or punctuation, otherwise go to the start of the word."""
    if i in (0, len(text) - 1):
        return i
    if text[i].isalnum():
        return text.rfind(" ", 0, i) + 1
    j, skip = i, (str.isspace if text[i] == " " else lambda ch: not ch.isalnum())
    while j < len(text) and skip(text[j]):
        j += 1
    return j if j < len(text) else i


def move_end(text, i):
    """Last character of a span: skip trailing spaces, otherwise go to the end of the word."""
    if i in (0, len(text) - 1):
        return i
    if text[i] != " ":
        return (text + " ").find(" ", i) - 1
    while i > 0 and text[i] == " ":
        i -= 1
    return i


def clean_spans(row):
    """Spans of one note with cleaned labels and boundaries. Spans without any word are dropped."""
    text = row["text"].replace("\n", " ")
    spans = [(clean_label(lab), move_start(text, s), move_end(text, e - 1) + 1) for lab, s, e in raw_spans(row)]
    return [x for x in spans if x[2] > x[1]]


# ------------------------------------------------------------------ phases
class Phase:
    """One development phase: every annotator annotated the same notes, and the notes were adjudicated.
    rows[name][d] = jsonl line, spans[name][d] = cleaned spans of note d; note d is the same note for every name."""

    def __init__(self, name, annotator_dir, adjudicated_file, names=None, key_chars=50):
        self.name = name
        files = {ADJUDICATED: adjudicated_file}
        for f in sorted(glob.glob(os.path.join(annotator_dir, "*.jsonl"))):
            if os.path.abspath(f) != os.path.abspath(adjudicated_file):
                files[code_name(f, names)] = f
        self.rows = align({k: read_jsonl(f) for k, f in files.items()}, key_chars, name)
        self.spans = {k: [clean_spans(r) for r in rows] for k, rows in self.rows.items()}
        self.annotators = sorted(k for k in files if k != ADJUDICATED)
        self.n_notes = len(self.rows[ADJUDICATED])
        print(f"[{name}] {self.n_notes} notes, annotators: {', '.join(self.annotators)}")


def read_final_set(annotator_dir, names=None):
    """Final annotation set: every annotator annotated different notes, no adjudication. {annotator: [jsonl line]}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(annotator_dir, "*.jsonl"))):
        seen = {}
        for row in read_jsonl(f):
            seen.setdefault(" ".join(row["text"].split()), row)          # the same note twice: keep the first
        out[code_name(f, names)] = list(seen.values())
    return dict(sorted(out.items()))


def code_name(path, names):
    """Annotator code (A1, A2, ...) = file name without .jsonl, or its entry in the private --names file."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return (names or {}).get(stem, stem)


def align(files, key_chars, phase):
    """Put the notes of every file in the order of the adjudicated file.
    Notes are matched by their first `key_chars` characters (0 = whole text). If two different notes of one file
    start the same way, their whole text is used. Notes that are missing in any file are dropped and reported."""
    def flat(row):
        return " ".join(row["text"].split())

    def short(row):
        return flat(row)[:key_chars or None]

    ambiguous = set()
    for rows in files.values():
        seen = {}
        for r in rows:
            seen.setdefault(short(r), set()).add(flat(r))
        ambiguous |= {k for k, texts in seen.items() if len(texts) > 1}
    keyed = {}
    for name, rows in files.items():
        keyed[name] = {}
        for r in rows:
            keyed[name].setdefault(flat(r) if short(r) in ambiguous else short(r), r)
    common = set.intersection(*(set(k) for k in keyed.values()))
    dropped = len(set.union(*(set(k) for k in keyed.values()))) - len(common)
    if dropped:
        print(f"[{phase}] WARNING: {dropped} notes are not in every file and were dropped")
    if not common:
        raise SystemExit(f"[{phase}] no note is present in all files")
    order = [k for k in keyed[ADJUDICATED] if k in common]
    return {name: [k[o] for o in order] for name, k in keyed.items()}
