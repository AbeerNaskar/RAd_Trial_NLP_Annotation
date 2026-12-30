# RAd Health Trial: annotation agreement

Code for the inter-annotator agreement analysis of the hierarchical annotation scheme for adolescent and young-adult
risk behaviours in Australian general practice notes, developed for the RAd Health Trial.

The code reads span annotations of clinical notes and produces the agreement tables and figures of the paper and its
supplement: F1 between annotators and against the adjudicated reference, Krippendorff's alpha, types of disagreement,
label overlap, and descriptive statistics of the annotations.

**The clinical notes and annotations are not in this repository and cannot be shared.** The folder `example/` holds a
few synthetic notes, so that the code can be tried.

## Quick start

Python 3.9 or later.

```bash
pip install -r requirements.txt

python run_iaa.py \
    --phase phase1 example/phase1/annotators example/phase1/adjudicated.jsonl \
    --phase phase2 example/phase2/annotators example/phase2/adjudicated.jsonl \
    --final example/phase4/annotators \
    --out results_example
```

The scores of the example have no meaning; the notes only show the format.

## Input

One JSON Lines file per annotator and one adjudicated file per phase. The notes are tokenised before annotation
(tokens separated by spaces).

```
data/
  phase1/annotators/A1.jsonl  A2.jsonl  ...     all annotators annotated the same notes
  phase1/adjudicated.jsonl
  phase2/ ...
  phase4/annotators/A1.jsonl  A2.jsonl  ...     every annotator annotated different notes, not adjudicated
```

Each line is one note. Both export formats of [Doccano](https://github.com/doccano/doccano) are accepted:

```json
{"text": "smokes daily , low mood", "entities": [{"label": "RISK_SU_TOBACCO", "start_offset": 0, "end_offset": 12}]}
{"text": "smokes daily , low mood", "label": [[0, 12, "RISK_SU_TOBACCO"]]}
```

- Offsets are characters; the end is exclusive.
- A label holds its full path, for example `RISK_MH_ANXIETY`: top level `RISK`, intermediate level `RISK_MH`.
- Files of one phase do not need the same order. Notes are matched by their first 50 characters (`--key-chars`), and
  notes that are missing in any file are dropped with a warning.
- The file name is the annotator's name in all outputs. To replace real names with codes, pass a private JSON file:
  `--names names.json` with `{"file_name_without_jsonl": "A1", ...}`. Do not upload that file.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--phase NAME DIR FILE` | | development phase: folder of annotator files and adjudicated file (repeat per phase) |
| `--final DIR` | | final annotation set without adjudication |
| `--out DIR` | `results` | output folder |
| `--tau` | 0.05 | minimum overlap of two matching spans |
| `--tau-sweep` | 0.05 0.3 0.6 0.9 | thresholds for Supplementary Table 10 |
| `--boot`, `--seed` | 2000, 42 | bootstrap resamples and random seed |
| `--names FILE` | | private list of annotator codes |

## Output

`iaa_tables.xlsx` and `figures/` (PDF and PNG). The outputs hold labels and numbers, no note text.

| Sheet | Paper |
|---|---|
| `F1_overall`, `Krippendorff` | Table 3, Supplementary Table 11 |
| `F1_vs_adjudicated` | Table 4, Supplementary Table 12 |
| `F1_tau_sweep` | Supplementary Table 10 |
| `F1_pairs`, `F1_triplets`, `F1_labels` | Figure 6, Supplementary Figures 8–11 |
| `Label_overlap_highest`, `Label_overlap` | Supplementary Table 13, Figure 5 |
| `Disagreement_types` | Supplementary Figure 12 |
| `Same_label_overlaps` | Supplementary Figure 6 |
| `Annotation_statistics` | Supplementary Tables 6 and 9 |
| `Final_set_statistics`, `Final_set_labels` | Supplementary Tables 7 and 8, Supplementary Figures 3 and 5 |
| `Final_set_co_occurrence` | Figure 4, Supplementary Figure 4 |

| Figure file | Paper |
|---|---|
| `agreement_<phase>_<matching>_min<support>` | Figure 6, Supplementary Figures 8–11 |
| `label_overlap_<phase>_<level>` | Figure 5 |
| `co_occurrence_*` | Figure 4, Supplementary Figure 4 |
| `same_label_overlap_<phase>` | Supplementary Figure 6 |
| `disagreement_types` | Supplementary Figure 12 |
| `final_labels_<level>` | Supplementary Figures 3 and 5 |

## Method in short

1. **Boundaries.** Leading spaces and punctuation and trailing spaces are removed, and spans are extended to whole words.
2. **Matching.** Overlap = shared characters / length of the longer span. Two spans can agree if they have the same label
   and overlap by at least tau.
   *One-to-one*: each span is paired at most once (most pairs first, then largest total overlap).
   *Lenient*: a span agrees if any span of the other annotator matches it.
3. **F1** = 2a / (2a + b + c), with a = agreements, b and c = spans of each annotator without a match.
   Micro = counts added over labels and annotator pairs. Macro = mean of the F1 of each label.
   Against the adjudicated set, overall micro adds the counts of all annotators, and overall macro is the mean of the
   annotators' macro F1.
4. **Krippendorff's alpha.** Overlapping spans are linked into units, whatever their label. For each label, every
   annotator either used it in the unit or did not, and nominal alpha is computed from these ratings.
5. **Types of disagreement.** A span without an agreeing span is tagged by one annotator only, or overlaps a different
   label of the same (within-category) or another (between-category) top-level category.
6. **Label overlap.** Smoothed Jaccard index of two labels over matched spans of different annotators.
7. **Confidence intervals.** 95% percentile bootstrap over notes, with the same resamples for every measure of a phase.

## Code

| File | Content |
|---|---|
| `run_iaa.py` | command line; runs every analysis and writes the outputs |
| `iaa/data.py` | reading, aligning notes, labels, span boundaries |
| `iaa/matching.py` | overlap, one-to-one and lenient matching |
| `iaa/f1.py` | F1 between annotators and against the adjudicated set |
| `iaa/krippendorff.py` | Krippendorff's alpha on linked spans |
| `iaa/disagreement.py` | types of disagreement, overlap of same-label spans |
| `iaa/label_overlap.py` | label overlap (smoothed Jaccard index) |
| `iaa/statistics.py` | descriptive statistics |
| `iaa/bootstrap.py` | bootstrap and confidence intervals |
| `iaa/figures.py` | figures |

The script that selects notes at random from the corpus and tokenises them before annotation will be added separately.

## Licence and citation

See `LICENSE`. Please cite the paper if you use this code (reference to be added after publication).
