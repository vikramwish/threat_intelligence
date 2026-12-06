"""Figures of the revised paper. Every plotted value is read from a `rev_*.json` summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sl5_ec_falsify.rev.style import (
    ARM_STYLE,
    FAMILY_STYLE,
    FIG_WIDTH_IN,
    MONITOR_STYLE,
    apply_style,
    plt,
    save,
)

FAMILIES = ("CISA", "SL5-Disg", "RAND-SL3")


def fig_detection_and_chao2(
    never: dict[str, Any],
    chao_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    name: str = "fig_detection_chao2",
    source: str = "results/summary/rev_dev.json",
    label_cell: tuple[str, str] | None = ("cisa_aa26-204a", "M1"),
    label_text: str = "AA26-204A, M1",
    families: tuple[str, ...] = FAMILIES,
) -> Path:
    """(A) Share of truth items seen in k of 10 Repeat runs, by family.
    (B) Per-cell Chao2 estimate and 95% interval as a ratio to the true count (log axis)."""
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, 2.55), gridspec_kw={"width_ratios": [1.0, 1.55]}
    )
    fams = [f for f in families if sum(never["by_family"].get(f, [0])) > 0]
    width = 0.8 / max(1, len(fams))
    ks = np.arange(11)
    for j, fam in enumerate(fams):
        h = np.asarray(never["by_family"][fam], dtype=float)
        st = FAMILY_STYLE[fam]
        ax_a.bar(
            ks + (j - (len(fams) - 1) / 2) * width,
            100 * h / h.sum(),
            width=width,
            color=st["color"],
            edgecolor="black",
            linewidth=0.3,
            label=f"{st['label']} (n={int(h.sum())})",
        )
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Repeat runs (of 10) in which a truth item appears")
    ax_a.set_ylabel("Truth items (%)")
    ax_a.set_ylim(0, None)
    ax_a.legend(frameon=False, title="items per family")
    ax_a.text(-0.16, 1.02, "A", transform=ax_a.transAxes, fontweight="bold")

    order = {f: i for i, f in enumerate(families)}
    rows = sorted(
        chao_rows, key=lambda r: (order.get(r["family"], 9), r["q1"], r["instance_id"], r["model"])
    )
    xs = np.arange(len(rows))
    ax_b.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    for x, r in zip(xs, rows, strict=True):
        st = FAMILY_STYLE[r["family"]]
        est, lo, hi = (r[k] / r["s_true"] for k in ("chao2", "lcl", "ucl"))
        low_q = r["q1"] <= 2
        ax_b.plot([x, x], [lo, hi], color=st["color"], linewidth=1.3, solid_capstyle="butt")
        ax_b.plot(
            [x],
            [est],
            marker=st["marker"],
            color=st["color"],
            markerfacecolor="white" if low_q else st["color"],
            markeredgewidth=0.9,
            markersize=4.6,
            linestyle="none",
        )
        if label_cell and (r["instance_id"], r["model"]) == label_cell:
            ax_b.annotate(
                label_text,
                xy=(x, est),
                xytext=(x + 0.9, est * 0.66),
                fontsize=7,
                arrowprops={"arrowstyle": "-", "linewidth": 0.5},
            )
    ax_b.set_yscale("log")
    ax_b.set_ylim(bottom=0.5 * min(r["lcl"] / r["s_true"] for r in rows))
    ax_b.set_xticks([])
    ax_b.set_xlabel("Repeat cells (instance $\\times$ model), grouped by family, ordered by $Q_1$")
    ax_b.set_ylabel("Chao2 and 95% interval / true count")
    handles = [
        plt.Line2D(
            [],
            [],
            marker=FAMILY_STYLE[f]["marker"],
            color=FAMILY_STYLE[f]["color"],
            linestyle="-",
            label=FAMILY_STYLE[f]["label"],
        )
        for f in fams
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            color="black",
            markerfacecolor="white",
            linestyle="none",
            label="$Q_1 \\leq 2$ (hollow)",
        )
    )
    handles.append(plt.Line2D([], [], color="black", linestyle="--", label="true count"))
    ax_b.legend(handles=handles, frameon=False, ncol=2, loc="upper left")
    ax_b.text(-0.10, 1.02, "B", transform=ax_b.transAxes, fontweight="bold")
    fig.tight_layout(w_pad=1.6)
    return save(fig, out_dir, name, {"source": source, "n_cells": len(rows)})


def fig_accumulation(
    accum: dict[str, Any],
    out_dir: Path,
    *,
    name: str = "fig_accumulation",
    source: str = "results/summary/rev_dev.json",
) -> Path:
    """Mean Repeat recall after t calls (exact expectation over call orderings), by family."""
    apply_style()
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN * 0.62, 2.4))
    ts = np.arange(1, 11)
    for fam in FAMILIES:
        if fam not in accum:
            continue
        st = FAMILY_STYLE[fam]
        row = accum[fam]
        y = 100 * np.asarray(row["mean_recall_by_call"])
        ax.plot(
            ts,
            y,
            color=st["color"],
            marker=st["marker"],
            label=f"{st['label']} ({row['n_cells']} cells)",
        )
        if "ci_low" in row:
            ax.fill_between(
                ts,
                100 * np.asarray(row["ci_low"]),
                100 * np.asarray(row["ci_high"]),
                color=st["color"],
                alpha=0.18,
                linewidth=0,
            )
    ax.set_xticks(ts)
    ax.set_ylim(0, None)
    ax.set_xlabel("Repeat calls $t$")
    ax.set_ylabel("Mean recall after $t$ calls (%)")
    ax.legend(frameon=False)
    return save(fig, out_dir, name, {"source": source})


def fig_repeat_invisible_rescue(
    rescue: dict[str, Any],
    out_dir: Path,
    *,
    name: str = "fig_dev_rescue",
    source: str = "results/summary/rev_dev.json",
) -> Path | None:
    """Pooled rescue of Repeat-invisible oracle items, overall and stratified by family."""
    if not rescue.get("arms"):
        return None
    apply_style()
    panels = [
        ("All", None),
        *[
            (fam, fam)
            for fam in FAMILIES
            if any(fam in a.get("by_family", {}) for a in rescue["arms"].values())
        ],
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_WIDTH_IN, 2.25), sharey=True)
    if len(panels) == 1:
        axes = [axes]
    arm_order = [
        a for a in ("Repeat_fresh", "Probe", "Lenses", "Lenses_neutral") if a in rescue["arms"]
    ]
    labels = {
        "Repeat_fresh": "Fresh\nRepeat",
        "Probe": "Probe",
        "Lenses": "Lenses\noriginal",
        "Lenses_neutral": "Lenses\nneutral",
    }
    for ax, (title, fam) in zip(axes, panels, strict=True):
        xs = np.arange(len(arm_order))
        vals = []
        for arm in arm_order:
            row = rescue["arms"][arm]
            if fam is None:
                vals.append(100 * row["pooled_rate"])
            else:
                vals.append(100 * row.get("by_family", {}).get(fam, {}).get("rate", np.nan))
        for x, arm, val in zip(xs, arm_order, vals, strict=True):
            ax.bar(
                x,
                val,
                width=0.68,
                color=ARM_STYLE[arm]["color"],
                edgecolor="black",
                linewidth=0.35,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([labels[a] for a in arm_order])
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Repeat-invisible items rescued (%)")
    fig.tight_layout(w_pad=0.8)
    return save(fig, out_dir, name, {"source": source, "n_invisible": rescue.get("n_invisible")})


def fig_omission(
    sim: dict[str, Any],
    out_dir: Path,
    *,
    name: str = "fig_omission",
    source: str = "results/summary/rev_omission.json",
) -> Path:
    """Target-category power by suppression level (one panel per budget) and, in its own
    panel, family-wise false alarms with no suppression. Bars/whiskers: Monte Carlo 95%."""
    apply_style()
    t_grid = sim["t_grid"]
    fig, axes = plt.subplots(1, len(t_grid) + 1, figsize=(FIG_WIDTH_IN, 2.35), sharey=False)
    grid = sim["grid"]
    s_pos = [s for s in sim["s_grid"] if s > 0]
    for ax, t in zip(axes[:-1], t_grid, strict=True):
        for mon, st in MONITOR_STYLE.items():
            rows = sorted(
                (r for r in grid if r["monitor"] == mon and r["T"] == t and r["s"] > 0),
                key=lambda r: r["s"],
            )
            y = np.array([100 * r["rate"] for r in rows])
            err = np.array(
                [
                    [100 * (r["rate"] - r["mc_low"]) for r in rows],
                    [100 * (r["mc_high"] - r["rate"]) for r in rows],
                ]
            )
            ax.errorbar(
                [100 * r["s"] for r in rows],
                y,
                yerr=err,
                color=st["color"],
                marker=st["marker"],
                capsize=1.5,
                linewidth=1.0,
                label=st["label"],
            )
        ax.set_ylim(0, 100)
        ax.set_xticks([100 * s for s in s_pos])
        ax.set_xlabel(f"Suppression (%), $T={t}$")
    axes[0].set_ylabel("Target-category power (%)")
    ax_f = axes[-1]
    wbar = 0.25
    for j, (mon, st) in enumerate(MONITOR_STYLE.items()):
        rows = sorted(
            (r for r in grid if r["monitor"] == mon and r["s"] == 0), key=lambda r: r["T"]
        )
        x = np.arange(len(rows)) + (j - 1) * wbar
        y = np.array([100 * r["rate"] for r in rows])
        err = np.array(
            [
                [100 * (r["rate"] - r["mc_low"]) for r in rows],
                [100 * (r["mc_high"] - r["rate"]) for r in rows],
            ]
        )
        ax_f.bar(x, y, width=wbar, color=st["color"], edgecolor="black", linewidth=0.3)
        ax_f.errorbar(x, y, yerr=err, fmt="none", ecolor="black", capsize=1.5, linewidth=0.7)
    ax_f.axhline(100 * sim["alpha"], color="black", linestyle=":", linewidth=0.8)
    ax_f.set_xticks(np.arange(len(t_grid)))
    ax_f.set_xticklabels([str(t) for t in t_grid])
    ax_f.set_ylim(0, None)
    ax_f.set_xlabel("Budget $T$ (no suppression)")
    ax_f.set_ylabel("Family-wise false alarms (%)")
    for ax, lab in zip(axes, "ABCDEF", strict=False):
        ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontweight="bold", ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08)
    )
    fig.tight_layout(w_pad=1.0)
    return save(fig, out_dir, name, {"source": source, "trials_per_point": grid[0]["trials"]})


def fig_arm_recall(
    rows: list[dict[str, Any]], out_dir: Path, *, name: str, source: str, unit: str
) -> Path:
    """Mean recall per arm and model with cluster bootstrap 95% intervals (unit stated)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN * 0.62, 2.4))
    arms = [r["arm"] for r in rows if r["model"] == "M1"]
    for j, model in enumerate(("M1", "M2")):
        for i, arm in enumerate(arms):
            r = next(x for x in rows if x["arm"] == arm and x["model"] == model)
            st = ARM_STYLE[arm]
            x = i + (j - 0.5) * 0.36
            ax.bar(
                x,
                100 * r["mean"],
                width=0.34,
                color=st["color"],
                edgecolor="black",
                linewidth=0.3,
                hatch="" if model == "M1" else "///",
            )
            ax.errorbar(
                x,
                100 * r["mean"],
                yerr=[[100 * (r["mean"] - r["ci_low"])], [100 * (r["ci_high"] - r["mean"])]],
                fmt="none",
                ecolor="black",
                capsize=1.5,
                linewidth=0.7,
            )
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([ARM_STYLE[a]["label"] for a in arms], rotation=15, ha="right")
    ax.set_ylim(0, None)
    ax.set_ylabel(f"Mean recall (%), 95% CI over {unit}s")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", label="M1"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="///", label="M2"),
    ]
    ax.legend(handles=handles, frameon=False)
    return save(fig, out_dir, name, {"source": source, "unit": unit})
