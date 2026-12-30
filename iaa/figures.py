"""Figures. Every function saves one figure as PDF and PNG (`path` has no extension). No figure shows note text."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY, PURPLE, GREEN, BLACK = "#2f7ed8", "#e8743b", "#5f6b7a", "#6a51c7", "#2a9d5c", "#111111"


def save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def forest(overall, pairs, triplets, labels, title, path, min_support, n_labels=5):
    """Micro-F1 of the labels of highest and lowest agreement, every pair, every triplet and all annotators
    (Figure 6, Supplementary Figures 8-11)."""
    def by_f1(rows):
        return sorted(rows, key=lambda r: -r["estimate"])
    ranked = by_f1(r for r in labels if r["support"] >= min_support and not np.isnan(r["estimate"]))
    n_labels = min(n_labels, len(ranked) // 2)                          # a label is never shown in both lists
    groups = [("Highest agreement", [(f"{r['label']} (n={r['support']})", r) for r in ranked[:n_labels]], BLUE),
              ("Lowest agreement", [(f"{r['label']} (n={r['support']})", r) for r in ranked[len(ranked) - n_labels:]], ORANGE),
              ("Annotator pairs", [(r["pair"], r) for r in by_f1(pairs)], GREY),
              ("Triplets", [(r["set"], r) for r in by_f1(triplets)], PURPLE),
              ("All annotators", [("Overall", overall)], BLACK)]
    rows = []
    for name, items, colour in groups:
        if items:
            rows += [(name, None, None)] + [(lab, r, colour) for lab, r in items]
    fig, ax = plt.subplots(figsize=(8, 0.27 * len(rows) + 1))
    for y, (_, r, colour) in enumerate(rows):
        if r:
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=colour, lw=1.5)
            ax.plot(r["estimate"], y, "o", color=colour, ms=5)
            ax.text(1.03, y, f"{r['estimate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_fontweight("normal" if r[1] else "bold")
    ax.set(xlim=(0, 1), ylim=(len(rows) - 0.5, -0.5), xlabel="Micro-F1 (95% CI)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", color="0.9")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, path)


def heatmap(values, rows, cols, path, fmt, bar_label, highest_text=0.6):
    """Heat map with the value in every cell; nan = empty cell (Figures 4 and 5, Supplementary Figure 4)."""
    values = np.asarray(values, float)
    top = np.nanmax(values) if np.isfinite(values).any() else 1
    size = 7 if max(values.shape) > 8 else 9
    fig, ax = plt.subplots(figsize=(0.55 * len(cols) + 2.8, 0.45 * len(rows) + 2))
    image = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=top or 1, aspect="auto")
    for i, j in zip(*np.nonzero(np.isfinite(values))):
        ax.text(j, i, format(values[i, j], fmt), ha="center", va="center", fontsize=size,
                color="white" if values[i, j] > highest_text * top else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", rotation_mode="anchor", fontsize=size)
    ax.set_yticks(range(len(rows)), rows, fontsize=size)
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, label=bar_label, shrink=0.8)
    save(fig, path)


def label_overlap_heatmap(rows, used, path, n_labels=15):
    """Smoothed Jaccard for the most frequently used labels (Figure 5)."""
    labels = sorted(used, key=lambda x: (-used[x], x))[:n_labels]
    value = {frozenset((r["label_1"], r["label_2"])): r["estimate"] for r in rows}
    grid = [[value.get(frozenset((a, b)), np.nan) if j < i else np.nan for j, b in enumerate(labels)]
            for i, a in enumerate(labels)]
    if len(labels) > 1:
        heatmap(np.array(grid)[1:, :-1], labels[1:], labels[:-1], path, ".2f", "Smoothed Jaccard index")


def co_occurrence_heatmaps(labels, matrix, folder):
    """Risk labels against each other group of labels (Figure 4) and all labels (Supplementary Figure 4)."""
    name = [f"{x} ({matrix[i, i]})" for i, x in enumerate(labels)]
    lower = np.where(np.tri(len(labels), k=-1, dtype=bool), matrix, np.nan)
    if len(labels) > 1:
        heatmap(lower[1:, :-1], name[1:], name[:-1], f"{folder}/co_occurrence_all", ".0f", "notes")
    group = {g: [i for i, x in enumerate(labels) if x.split("_")[0] == g] for g in ("RISK", "DISCUSSION", "SA", "MA")}
    risk = group["RISK"]
    for g, idx in group.items():
        if risk and idx and g != "RISK":
            heatmap(matrix[np.ix_(risk, idx)], [name[i] for i in risk], [name[i] for i in idx],
                    f"{folder}/co_occurrence_RISK_{g}", ".0f", "notes")
    if len(risk) > 1:
        heatmap(lower[np.ix_(risk[1:], risk[:-1])], [name[i] for i in risk[1:]], [name[i] for i in risk[:-1]],
                f"{folder}/co_occurrence_RISK_RISK", ".0f", "notes")


def label_bars(rows, path):
    """Number of spans per label (Supplementary Figures 3 and 5)."""
    fig, ax = plt.subplots(figsize=(7, 0.2 * len(rows) + 1))
    bars = ax.barh([r["label"] for r in rows], [r["spans"] for r in rows], color=BLUE)
    ax.bar_label(bars, [f"{r['spans']} ({r['spans (%)']}%)" for r in rows], fontsize=7, padding=2)
    ax.invert_yaxis()
    ax.margins(x=0.15, y=0.01)
    ax.set_xlabel("Spans")
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, path)


def disagreement_bars(rows, path):
    """Types of label disagreement in every phase (Supplementary Figure 12)."""
    phases, types = list(dict.fromkeys(r["phase"] for r in rows)), list(dict.fromkeys(r["type"] for r in rows))
    fig, ax = plt.subplots(figsize=(1.9 * len(phases) + 2, 3.4))
    for k, (kind, colour) in enumerate(zip(types, (GREY, GREEN, ORANGE))):
        sel = [next(r for r in rows if r["phase"] == p and r["type"] == kind) for p in phases]
        y = 100 * np.array([[r["estimate"], r["ci_low"], r["ci_high"]] for r in sel])
        error = np.clip([y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], 0, None)
        x = np.arange(len(phases)) + 0.27 * (k - 1)
        ax.bar(x, y[:, 0], 0.25, color=colour, label=kind)
        ax.errorbar(x, y[:, 0], error, fmt="none", ecolor="black", elinewidth=1, capsize=3)
    ax.set_xticks(range(len(phases)), phases)
    ax.set_ylabel("% of label disagreements")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1))
    save(fig, path)


def overlap_dots(rows, tau, title, path):
    """One dot per pair of overlapping same-label spans, stacked by overlap ratio (Supplementary Figure 6)."""
    style = {"agreed": (BLUE, BLUE), "below tau": (ORANGE, ORANGE), "already paired": ("white", ORANGE)}
    fig, ax = plt.subplots(figsize=(8, 2.8))
    height = {}
    for r in sorted(rows, key=lambda r: list(style).index(r["status"])):
        x = min(49, int(r["overlap"] * 50))
        height[x] = height.get(x, 0) + 1
        face, edge = style[r["status"]]
        ax.plot((x + 0.5) / 50, height[x], "o", ms=4, mfc=face, mec=edge, label=r["status"])
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))
    ax.legend(handles.values(), handles.keys(), frameon=False, fontsize=8, loc="upper left")
    ax.axvline(tau, color="black", lw=1, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, None), xlabel="Overlap (shared characters / longer span)", ylabel="Span pairs")
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, path)
