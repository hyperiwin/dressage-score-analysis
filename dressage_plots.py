"""Static plots from the dressage model, rendered as browser-ready PNG bytes.

Each figure is owned by its call (no pyplot global state) for hosted use.
"""
from io import BytesIO
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

STYLES = {6: ("#214a88", "-"), 7: ("#b74704", "--"), 8: ("#00806d", "-.")}


def _png(fig: Figure) -> bytes:
    buffer = BytesIO()
    fig.savefig(buffer, dpi=150, format="png", bbox_inches="tight")
    return buffer.getvalue()


def plot_sweep(a: dict) -> bytes:
    results = a["results"]
    focus = a["focus"]
    settings = a["settings"]
    fig = Figure(figsize=(12, 10.5), layout="constrained")
    axes = fig.subplots(3, 2)
    fig.suptitle(
        f"{settings['test']} · {settings['model']} · B = {settings['B']:.2%} · "
        f"{settings['movements']} movements", weight="bold"
    )
    specs = [
        ("tau", "Required training adjustment (marks)"),
        ("training_disadvantage", "Training disadvantage vs. gait 6 (marks)"),
        ("variance_pp2", "Variance (pp²)"),
        ("skewness", "Skewness"),
        ("prob_gt_63", "Probability of exceeding 63%"),
        ("W1_vs6_pp", "Wasserstein distance from gait 6 (pp)"),
    ]
    for ax, (col, title) in zip(axes.flat, specs):
        for gait in (6, 7, 8):
            if gait == 6 and col in ("training_disadvantage", "W1_vs6_pp"):
                continue
            frame = results[(results.gait == gait) & results.matched]
            if frame.empty:
                continue
            color, style = STYLES[gait]
            ax.plot(frame.tau6, frame[col], style, color=color, lw=2,
                    label=f"Gait {gait}", marker="o" if len(frame) == 1 else None)
        ax.axvline(focus, color="#617488", ls=":", lw=1)
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel("Reference training adjustment τ₆")
        ax.grid(alpha=.17)
        ax.spines[["top", "right"]].set_visible(False)
        if col == "prob_gt_63":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            frame = results[results.prob_gt_63.between(.001, .999)]
            if len(frame) and frame.tau6.max() > frame.tau6.min():
                pad = max(.03, (frame.tau6.max() - frame.tau6.min())*.1)
                ax.set_xlim(frame.tau6.min() - pad, frame.tau6.max() + pad)
                ax.set_title(title + " · detail", loc="left", weight="bold", fontsize=11)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9)
        else:
            ax.text(.5, .5, "No feasible comparison", transform=ax.transAxes, ha="center")
    return _png(fig)


def plot_distributions(a: dict) -> bytes:
    fig = Figure(figsize=(12, 4), layout="constrained")
    axs = fig.subplots(1, 2)
    scores = a["scores"]
    focus = a["focus"]
    for ax, frame, title in zip(
        axs, [a["neutral"], a["curves"]],
        ["Equal training (τ = 0)", f"Matched means at τ₆ = {focus:.4g}"]
    ):
        for gait, (color, style) in STYLES.items():
            key = f"gait_{gait}"
            if key not in frame:
                continue
            p = frame[key].to_numpy()
            use = p > 1e-8
            ax.plot(scores[use], 100*p[use], style, marker=".", ms=4, color=color,
                    label=f"Gait {gait}")
        ax.set(xlabel="Movement total (%)", ylabel="Probability at each score (%)")
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(alpha=.18)
        if len(frame.columns) > 1:
            ax.legend(frameon=False)
        else:
            ax.text(.5, .5, "Neutral training infeasible", transform=ax.transAxes, ha="center")
    return _png(fig)


def plot_training_offsets(a: dict) -> bytes:
    """Three gait-specific panels for fixed +delta training adjustments.

    Offset interpretation is explicit: tau_g = reference_tau + delta.
    It is not the equal-mean-parity calculation or a cross-gait training gap.
    """
    fig = Figure(figsize=(12, 10), layout="constrained")
    axes = fig.subplots(3, 1)
    scores = a["scores"]
    offsets = a["offsets"]
    offsets_used = set()
    for gait, ax in zip((6, 7, 8), axes):
        for delta, p in offsets[gait].items():
            offsets_used.add(delta)
            use = p > 1e-7
            ax.plot(scores[use], 100*p[use], lw=1.65, label=f"Δτ = +{delta:g}")
        ax.set_title(f"Gait {gait}", loc="left", weight="bold")
        ax.set(xlabel="Movement total (%)", ylabel="Probability at score (%)")
        ax.grid(alpha=.17)
        if offsets[gait]:
            ax.legend(frameon=False, ncol=5, fontsize=9)
        else:
            ax.text(.5, .5, "Offsets infeasible for this scenario", transform=ax.transAxes, ha="center")
    fig.suptitle("Effect of extra training at fixed gait — τ = τ_reference + Δτ", weight="bold")
    return _png(fig)


def plot_parity_by_test(frame) -> bytes:
    """Training advantage needed by gait 6 for parity with gait 7/8, by test."""
    fig = Figure(figsize=(15, 5.7), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(frame))
    for col, gait in [("gap_7", 7), ("gap_8", 8)]:
        ax.plot(x, frame[col].to_numpy(), marker="o", lw=1.8,
                color=STYLES[gait][0], label=f"vs. gait {gait}")
    ax.set_xticks(x, frame["test"].str.replace("USEF ", "").str.replace("FEI ", ""),
                  rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Required extra training by gait 6 (τ₆ − τ_g), marks")
    ax.set_xlabel("Test (shown in workbook order, roughly by level)")
    ax.set_title("Training advantage required for equal expected test score", loc="left", weight="bold")
    ax.axhline(0, ls=":", color="#777777")
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False, loc="lower right")
    return _png(fig)
