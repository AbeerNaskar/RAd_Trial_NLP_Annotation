#!/usr/bin/env python3
"""Inter-annotator agreement of the RAd Health Trial annotation scheme: tables and figures of the paper.

    python run_iaa.py --phase phase1 data/phase1/annotators data/phase1/adjudicated.jsonl \
                      --phase phase2 data/phase2/annotators data/phase2/adjudicated.jsonl \
                      --phase phase3 data/phase3/annotators data/phase3/adjudicated.jsonl \
                      --final data/phase4/annotators --out results

See README.md for the input format and for which output belongs to which table or figure.
"""
import argparse
import json
import os
from itertools import combinations

import pandas as pd

from iaa import figures, statistics
from iaa.bootstrap import bootstrap_weights
from iaa.data import Phase, read_final_set
from iaa.disagreement import disagreement_types, same_label_overlaps
from iaa.f1 import against_adjudicated, between_annotators
from iaa.krippendorff import krippendorff
from iaa.label_overlap import highest_pairs, label_overlap

LEVELS = ("leaf", "top")
MATCHING = ("one-to-one", "lenient")


def arguments():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", nargs=3, action="append", default=[], metavar=("NAME", "ANNOTATOR_DIR", "ADJUDICATED"),
                    help="development phase: all annotators annotated the same notes (repeat for every phase)")
    ap.add_argument("--final", metavar="ANNOTATOR_DIR",
                    help="final annotation set: every annotator annotated different notes, no adjudication")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--names", help='JSON file {"file name without .jsonl": "A1", ...}; keep this file private')
    ap.add_argument("--tau", type=float, default=0.05, help="minimum overlap of two matching spans (default 0.05)")
    ap.add_argument("--tau-sweep", type=float, nargs="+", default=[0.05, 0.3, 0.6, 0.9], help="values for Table S10")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--key-chars", type=int, default=50,
                    help="notes are matched across files by their first N characters, 0 = whole text (default 50)")
    args = ap.parse_args()
    if not args.phase and not args.final:
        ap.error("give at least one --phase or --final")
    if any(not 0 < t <= 1 for t in [args.tau, *args.tau_sweep]):
        ap.error("overlap thresholds must be above 0 and at most 1")
    return args


def analyse_phase(phase, common, args, tables, fig_dir):
    """All agreement results of one development phase."""
    weights = bootstrap_weights(phase.n_notes, args.boot, args.seed)     # the same resamples for every measure
    sets = {f"{len(common)} common annotators": common}
    if set(common) != set(phase.annotators):
        sets[f"all {len(phase.annotators)} annotators"] = phase.annotators
    triplets = {", ".join(t): t for t in combinations(common, 3)} if len(common) > 3 else {}

    for matching in MATCHING:
        for level in LEVELS:
            overall, pairs, labels = between_annotators(phase, weights, level, args.tau, matching, {**sets, **triplets})
            tables["F1_overall"] += [r for r in overall if r["set"] in sets]
            tables["F1_triplets"] += [r for r in overall if r["set"] in triplets and r["average"] == "micro"]
            tables["F1_pairs"] += pairs
            tables["F1_labels"] += labels
            tables["F1_vs_adjudicated"] += against_adjudicated(phase, weights, level, args.tau, matching)
            if level == "leaf":
                shown = [r for r in pairs if set(r["pair"].split(" vs ")) <= set(common)]
                for support in (5, 10):
                    figures.forest(overall[0], shown, [r for r in overall if r["set"] in triplets and r["average"] == "micro"],
                                   labels, f"{phase.name}, {matching} matching, tau = {args.tau:g}, labels with at least "
                                   f"{support} spans", f"{fig_dir}/agreement_{phase.name}_{matching}_min{support}", support)
        tables["Krippendorff"] += krippendorff(phase, common, weights, LEVELS, args.tau, matching)

    for tau in args.tau_sweep:
        first_set = dict(list(sets.items())[:1])
        tables["F1_tau_sweep"] += between_annotators(phase, weights, "leaf", tau, "one-to-one", first_set)[0]

    tables["Disagreement_types"] += disagreement_types(phase, weights, args.tau, "one-to-one")
    dots = same_label_overlaps(phase, args.tau)
    tables["Same_label_overlaps"] += dots
    figures.overlap_dots(dots, args.tau, phase.name, f"{fig_dir}/same_label_overlap_{phase.name}")

    for level in ("top", "leaf"):
        rows, used = label_overlap(phase, common, weights, level, args.tau)
        tables["Label_overlap"] += rows
        tables["Label_overlap_highest"] += highest_pairs(rows)
        figures.label_overlap_heatmap(rows, used, f"{fig_dir}/label_overlap_{phase.name}_{level}")
    tables["Annotation_statistics"] += statistics.development_phase(phase)


def analyse_final_set(annotators, tables, fig_dir):
    """Descriptive statistics of the final annotation set (phase 4)."""
    stats = pd.DataFrame(statistics.final_set(annotators))
    tables["Final_set_statistics"] = stats.rename_axis("measure").reset_index().to_dict("records")
    for level in LEVELS:
        rows = statistics.label_counts(annotators, level)
        tables["Final_set_labels"] += rows
        figures.label_bars(rows, f"{fig_dir}/final_labels_{level}")
    labels, matrix = statistics.co_occurrence(annotators)
    tables["Final_set_co_occurrence"] = pd.DataFrame(matrix, labels, labels).rename_axis("label").reset_index().to_dict("records")
    figures.co_occurrence_heatmaps(labels, matrix, fig_dir)


def main():
    args = arguments()
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    names = None
    if args.names:
        with open(args.names, encoding="utf-8") as fh:
            names = json.load(fh)
    sheets = ("F1_overall", "Krippendorff", "F1_vs_adjudicated", "F1_tau_sweep", "F1_pairs", "F1_triplets", "F1_labels",
              "Disagreement_types", "Label_overlap_highest", "Label_overlap", "Same_label_overlaps",
              "Annotation_statistics", "Final_set_statistics", "Final_set_labels", "Final_set_co_occurrence")
    tables = {s: [] for s in sheets}

    phases = [Phase(name, folder, adjudicated, names, args.key_chars) for name, folder, adjudicated in args.phase]
    if phases:
        common = sorted(set.intersection(*(set(p.annotators) for p in phases)))
        if len(common) < 2:
            raise SystemExit("fewer than two annotators took part in every phase")
        for phase in phases:
            analyse_phase(phase, common, args, tables, fig_dir)
            print(f"[{phase.name}] done")
        figures.disagreement_bars(tables["Disagreement_types"], f"{fig_dir}/disagreement_types")
    if args.final:
        analyse_final_set(read_final_set(args.final, names), tables, fig_dir)

    path = os.path.join(args.out, "iaa_tables.xlsx")
    with pd.ExcelWriter(path) as writer:
        for sheet, rows in tables.items():
            if rows:
                pd.DataFrame(rows).round(4).to_excel(writer, sheet_name=sheet, index=False)
    print(f"tables: {path}\nfigures: {fig_dir}")


if __name__ == "__main__":
    main()
