"""Paper figures for the zero-call analyses.

Every figure is drawn at FIG_WIDTH_IN (the measured \\textwidth) and saved to exactly one path,
which is the path main.tex includes. No in-plot titles: the caption states the claim.
All plotted values and annotations are read from the summary JSON passed in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from sl5_ec_falsify.figures import (
    FIG_WIDTH_IN,
    METHOD_STYLE,
    NEUTRAL_GRID,
    OKABE_ITO,
    PROSPECTIVE_STYLE,
    SOURCE_STYLE,
    _pub_style_context,
    _save_with_manifest,
)

RUNNING_EXAMPLE = ("cisa_aa26-204a", "M1_frontier")
HIST_SOURCES = (("cisa", "CISA"), ("sl5_disg", "SL5-Disg"), ("rand_sl3", "RAND-SL3"))
TXT = 8.0  # smallest text size used in any figure (pt, at final size)


def _source_of(instance_id: str) -> str:
    if instance_id.startswith("cisa_"):
        return "CISA"
    if instance_id == "facility_a_disguised":
        return "SL5-Disg"
    return "RAND-SL3"


def _instance_label(instance_id: str) -> str:
    if instance_id.startswith("cisa_"):
        return "CISA " + instance_id.removeprefix("cisa_").upper()
    if instance_id == "facility_a_disguised":
        return "SL5-Disg"
    return "RAND-SL3 " + instance_id.removeprefix("facility_").replace("_", "")


def _model_label(model_role: str) -> str:
    return "$M_1$" if model_role.startswith("M1") else "$M_2$"


def plot_never_proposed_chao2(
    hist: dict[str, Any], e7: dict[str, Any], out_dir: Path
) -> tuple[Path, Path]:
    """Figure 1: (a) Repeat detection frequency by source; (b) per-cell Chao2 and UCL over truth."""
    with _pub_style_context():
        fig = plt.figure(figsize=(FIG_WIDTH_IN, 4.35), layout="constrained")
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.45])
        ax0 = fig.add_subplot(gs[0, 0])
        tops = [ax0, fig.add_subplot(gs[0, 1], sharey=ax0), fig.add_subplot(gs[0, 2], sharey=ax0)]
        for ax, (hkey, src) in zip(tops, HIST_SOURCES, strict=True):
            row = hist[hkey]
            counts = np.asarray(row["counts_0_to_10"], dtype=float)
            n_thr = int(row["n_pairs"])
            st = SOURCE_STYLE[src]
            ax.bar(
                range(11),
                counts / n_thr * 100.0,
                color=st["color"],
                edgecolor="#1F2937",
                width=0.74,
            )
            ax.set_xticks(range(0, 11, 2))
            ax.text(
                0.97,
                0.95,
                f"{st['label']}\n{int(row['n_cells'])} cells, {n_thr} threats",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=TXT,
            )
            ax.grid(axis="y", **NEUTRAL_GRID)
            if ax is not ax0:
                ax.tick_params(labelleft=False)
        ax0.set_ylabel("Ground-truth threats (%)")
        ax0.set_ylim(0.0, 100.0)
        tops[1].set_xlabel("Repeat runs in which the threat appears (of 10)")
        tops[0].set_title("(a)", loc="left", fontsize=9.6, fontweight="bold")

        ax_b = fig.add_subplot(gs[1, :])
        cells = sorted(
            (c for c in e7["per_cell"] if not c.get("is_a4_control")),
            key=lambda c: (float(c["ci_high"]) / float(c["s_true"]), float(c["chao2"])),
        )
        ax_b.axhline(1.0, color="#111827", linewidth=0.9)
        for x, c in enumerate(cells):
            s_true = float(c["s_true"])
            est, ucl = float(c["chao2"]) / s_true, float(c["ci_high"]) / s_true
            st = SOURCE_STYLE[_source_of(str(c["instance_id"]))]
            low_q1 = int(c["q1"]) <= 2
            ax_b.plot([x, x], [est, ucl], color=st["color"], linewidth=1.0, zorder=2)
            ax_b.plot(
                [x],
                [ucl],
                marker="_",
                color=st["color"],
                markersize=9,
                markeredgewidth=1.6,
                zorder=3,
            )
            ax_b.plot(
                [x],
                [est],
                marker=st["marker"],
                markersize=5.6,
                markerfacecolor=st["color"] if low_q1 else "#FFFFFF",
                markeredgecolor=st["color"],
                markeredgewidth=1.2,
                linestyle="none",
                zorder=4,
            )
            if (str(c["instance_id"]), str(c["model_role"])) == RUNNING_EXAMPLE:
                name = _instance_label(str(c["instance_id"])).removeprefix("CISA ")
                vals = (
                    f"Chao2 = UCL = {float(c['ci_high']):.2f}"
                    if abs(float(c["chao2"]) - float(c["ci_high"])) < 1e-9
                    else f"Chao2 = {float(c['chao2']):.2f}, UCL = {float(c['ci_high']):.2f}"
                )
                ax_b.annotate(
                    f"Running example ({name}, {_model_label(str(c['model_role']))}):\n"
                    f"{vals} against {int(c['s_true'])} true techniques",
                    xy=(x, est),
                    xytext=(x + 6.2, est * 0.78),
                    fontsize=TXT,
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": "#374151", "linewidth": 0.7},
                )
        ax_b.set_yscale("log")
        low = min(float(c["chao2"]) / float(c["s_true"]) for c in cells)
        ax_b.set_ylim(bottom=low * 0.55)
        ax_b.set_xlim(-0.8, len(cells) - 0.2)
        ax_b.set_xticks([])
        ax_b.set_xlabel(
            f"Held-out Repeat cells (n = {len(cells)}; one run of 10 calls each), "
            "sorted by upper confidence limit"
        )
        ax_b.set_ylabel("Estimate / true count (log scale)")
        ax_b.text(len(cells) - 0.3, 1.06, "true count", ha="right", va="bottom", fontsize=TXT)
        ax_b.grid(axis="y", which="major", **NEUTRAL_GRID)
        handles = [
            Line2D(
                [],
                [],
                marker=s["marker"],
                color=s["color"],
                linestyle="none",
                markersize=5.6,
                label=s["label"],
            )
            for s in SOURCE_STYLE.values()
        ] + [
            Line2D(
                [],
                [],
                marker="o",
                color="#374151",
                linestyle="none",
                markersize=5.6,
                label="Chao2 estimate, $Q_1 \\leq 2$ (filled)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color="#374151",
                markerfacecolor="#FFFFFF",
                linestyle="none",
                markersize=5.6,
                label="Chao2 estimate, $Q_1 \\geq 3$ (open)",
            ),
            Line2D(
                [],
                [],
                marker="_",
                color="#374151",
                linestyle="none",
                markersize=9,
                markeredgewidth=1.6,
                label="95% upper confidence limit",
            ),
        ]
        ax_b.legend(handles=handles, loc="upper left", frameon=False, fontsize=TXT, ncols=2)
        ax_b.set_title("(b)", loc="left", fontsize=9.6, fontweight="bold")
        return _save_with_manifest(
            fig,
            out_dir / "fig_never_proposed_chao2",
            {
                "figure": "fig_never_proposed_chao2",
                "raw_data": "advanced_diagnostics.json (repeat_detection_histogram); "
                "results/summary/e7_chao2_calibration.json (per_cell)",
                "transformations": [
                    "(a) histogram counts divided by ground-truth threats per source",
                    "(b) Chao2 estimate and 95% UCL divided by S_true per cell; no cap; log y",
                ],
                "palette": "source colours (Tol muted) with distinct markers",
                "alt_text": "Top: per-source histograms of how many of ten Repeat runs find each "
                "ground-truth threat. Bottom: per-cell Chao2 estimate and upper confidence limit "
                "relative to the true count on a log axis.",
            },
        )


def plot_e7_chao2_plateau(e7: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Appendix: observed richness, Chao2 and uncapped UCL over T = 2..10 (median and IQR)."""
    with _pub_style_context():
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 2.6), layout="constrained")
        plateau = e7["plateau_t2_to_10"]
        ts = [int(p["t"]) for p in plateau]
        series = (
            ("s_obs_frac", "Observed", "#111827", "o", "-"),
            ("chao2_frac", "Chao2 estimate", "#52525B", "s", "--"),
            ("ucl_frac_uncapped", "Chao2 95% UCL", "#6B7280", "^", ":"),
        )
        ax.axhline(1.0, color="#111827", linewidth=0.9)
        for key, label, col, mk, ls in series:
            med = [float(p[f"{key}_median"]) for p in plateau]
            lo = [float(p[f"{key}_q25"]) for p in plateau]
            hi = [float(p[f"{key}_q75"]) for p in plateau]
            ax.fill_between(ts, lo, hi, color=col, alpha=0.16, linewidth=0)
            ax.plot(ts, med, color=col, marker=mk, linestyle=ls, markersize=4.5)
            ax.text(ts[-1] + 0.15, med[-1], label, color=col, va="center", fontsize=TXT)
        ax.text(ts[-1] + 0.15, 1.03, "true count", va="bottom", fontsize=TXT)
        ax.set_xlim(ts[0] - 0.2, ts[-1] + 1.9)
        ax.set_xticks(ts)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel("Passive Repeat calls $T$")
        ax.set_ylabel("Value / true count")
        ax.grid(axis="y", **NEUTRAL_GRID)
        return _save_with_manifest(
            fig,
            out_dir / "fig_e7_chao2_calibration",
            {
                "figure": "fig_e7_chao2_calibration",
                "raw_data": "results/summary/e7_chao2_calibration.json (plateau_t2_to_10)",
                "transformations": [
                    "Per cell: mean over random T-call subsamples; across cells: median and IQR",
                    "UCL is not capped",
                ],
                "palette": "neutral greys with distinct markers and line styles",
                "alt_text": "Median and interquartile range across held-out Repeat cells of seen "
                "richness, Chao2 estimate and Chao2 upper confidence limit, each divided by the "
                "true count, for two to ten calls.",
            },
        )


def plot_method_gains(
    revision: dict[str, Any], ws5: dict[str, Any], out_dir: Path
) -> tuple[Path, Path]:
    """Per-instance Probe and Lenses gains over Repeat, grouped by source, plus the pooled CI."""
    with _pub_style_context():
        gains = revision["per_instance_gains"]
        order: list[dict[str, Any]] = []
        bounds: list[int] = []
        for src in SOURCE_STYLE:
            rows = sorted(
                (g for g in gains if g["source"] == src),
                key=lambda g: -float(g["probe_minus_repeat_pp"]),
            )
            order.extend(rows)
            bounds.append(len(order))
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 4.0), layout="constrained")
        ax.axvline(0.0, color="#111827", linewidth=0.9)
        off = 0.17
        arms = (("G2", "probe_minus_repeat_pp", -off), ("G3", "lenses_minus_repeat_pp", off))
        for y, g in enumerate(order):
            for arm, key, dy in arms:
                st = METHOD_STYLE[arm]
                ax.plot(
                    [float(g[key])],
                    [y + dy],
                    marker=st["marker"],
                    color=st["color"],
                    markersize=5.2,
                    linestyle="none",
                )
        for b in bounds:
            ax.axhline(b - 0.5, color="#9CA3AF", linewidth=0.6)
        y_all = len(order) + 0.3
        contrasts = ws5["contrasts"]
        for arm, ckey, dy in (("G2", "probe_vs_repeat", -off), ("G3", "lenses_vs_repeat", off)):
            st, c = METHOD_STYLE[arm], contrasts[ckey]
            mean, lo, hi = (float(c[k]) * 100.0 for k in ("mean", "ci_low", "ci_high"))
            ax.errorbar(
                [mean],
                [y_all + dy],
                xerr=[[mean - lo], [hi - mean]],
                marker=st["marker"],
                color=st["color"],
                markersize=6.4,
                capsize=2.5,
                linewidth=1.3,
            )
            ax.text(hi + 0.9, y_all + dy, st["label"], color=st["color"], va="center", fontsize=TXT)
        n_all = int(contrasts["probe_vs_repeat"]["n_clusters"])
        labels = [_instance_label(g["instance_id"]) for g in order]
        ax.set_yticks([*range(len(order)), y_all], [*labels, f"All {n_all} instances (95% CI)"])
        ax.set_ylim(y_all + 0.75, -0.6)
        ax.set_xlabel("Recall gain over Repeat at 10 calls (percentage points)")
        ax.grid(axis="x", **NEUTRAL_GRID)
        return _save_with_manifest(
            fig,
            out_dir / "fig_method_gains",
            {
                "figure": "fig_method_gains",
                "raw_data": "results/summary/reviewer_revision.json (per_instance_gains); "
                "results/summary/ws5_clustered_stats.json (contrasts)",
                "transformations": [
                    "Per instance: mean over the two single-run model cells of method minus Repeat",
                    "Pooled row: instance-clustered bootstrap 95% CI",
                ],
                "palette": "fixed method colours and markers",
                "alt_text": "Dot plot of Probe and Lenses recall gains over Repeat for each of the "
                "held-out instances, grouped by source, with the pooled mean and interval.",
            },
        )


def plot_efficiency(revision: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """(a) Recall against output tokens per method; (b) Lenses minus Repeat-tok by source."""
    with _pub_style_context():
        eff = revision["e1_efficiency"]
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(FIG_WIDTH_IN, 3.0), layout="constrained", width_ratios=[1.45, 1.0]
        )
        nudge = {
            "G1": (-0.9, -5.0),
            "Repeat_hot": (-1.5, 1.5),
            "Repeat_VS": (0.7, -4.6),
            "Repeat_tok": (0.9, -4.6),
            "G2": (-0.9, 9.5),
            "G3": (-0.6, 9.5),
        }
        for arm, row in eff["arms"].items():
            st = METHOD_STYLE[arm]
            x = float(row["mean_completion_tokens"]) / 1000.0
            y = float(row["mean_recall"]) * 100.0
            xerr = [
                [x - float(row["tokens_ci_low"]) / 1000.0],
                [float(row["tokens_ci_high"]) / 1000.0 - x],
            ]
            yerr = [
                [y - float(row["recall_ci_low"]) * 100.0],
                [float(row["recall_ci_high"]) * 100.0 - y],
            ]
            ax_a.errorbar(
                [x],
                [y],
                xerr=xerr,
                yerr=yerr,
                marker=st["marker"],
                color=st["color"],
                markersize=6.0,
                capsize=2.0,
                linewidth=0.9,
                linestyle="none",
            )
            dx, dy = nudge[arm]
            ax_a.text(
                x + dx,
                y + dy,
                st["label"],
                color=st["color"],
                fontsize=TXT,
                ha="left" if dx > 0 else "right",
                va="center",
            )
        ax_a.set_xlim(0.0, None)
        ax_a.set_ylim(0.0, 75.0)
        ax_a.set_xlabel("Mean output tokens per cell (thousands)")
        ax_a.set_ylabel("Mean recall (%)")
        ax_a.grid(True, **NEUTRAL_GRID)
        ax_a.set_title("(a)", loc="left", fontsize=9.6, fontweight="bold")

        lt = eff["lenses_minus_repeat_tok"]
        rows = [
            (f"{src}\n({r['n_instances']} inst., {r['n_cells']} cells)", r)
            for src, r in lt["by_source"].items()
        ]
        rows.append(
            (
                f"All {lt['all_instances']['n_instances']} instances",
                {**lt["all_instances"], "ci_reported": True},
            )
        )
        ax_b.axvline(0.0, color="#111827", linewidth=0.9)
        for y, (_lab, r) in enumerate(rows):
            m = float(r["mean_pp"])
            if r.get("ci_reported"):
                ax_b.errorbar(
                    [m],
                    [y],
                    xerr=[[m - float(r["ci_low_pp"])], [float(r["ci_high_pp"]) - m]],
                    marker="o",
                    color="#111827",
                    markersize=5.6,
                    capsize=2.5,
                    linewidth=1.2,
                )
            else:
                ax_b.plot(
                    [m],
                    [y],
                    marker="o",
                    markerfacecolor="#FFFFFF",
                    color="#111827",
                    markersize=5.6,
                    linestyle="none",
                )
        ax_b.set_yticks(range(len(rows)), [lab for lab, _r in rows])
        ax_b.set_ylim(len(rows) - 0.5, -0.5)
        ax_b.set_xlabel("Lenses $-$ Repeat-tok recall (pp)")
        ax_b.grid(axis="x", **NEUTRAL_GRID)
        ax_b.set_title("(b)", loc="left", fontsize=9.6, fontweight="bold")
        return _save_with_manifest(
            fig,
            out_dir / "fig_efficiency",
            {
                "figure": "fig_efficiency",
                "raw_data": "results/summary/reviewer_revision.json (e1_efficiency)",
                "transformations": [
                    "(a) per-method mean over instances; instance-clustered bootstrap 95% CIs",
                    "(b) paired Lenses minus Repeat-tok; CI only where instances >= "
                    f"{eff['min_instances_for_ci']}",
                ],
                "palette": "fixed method colours and markers",
                "alt_text": "Left: mean recall against mean output tokens for six methods with "
                "confidence intervals. Right: Lenses minus token-matched Repeat recall by source.",
            },
        )


def plot_e5a_omission_power(e5a: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """(a) Same-model detection power against suppression; (b) family-wise false alarms."""
    with _pub_style_context():
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(FIG_WIDTH_IN, 2.8), layout="constrained", width_ratios=[1.4, 1.0]
        )
        alpha_pct = float(e5a["alpha"]) * 100.0
        s_grid = [float(s) for s in e5a["s_grid"]]
        t_grid = [int(t) for t in e5a["t_grid"]]
        shades = np.linspace(0.5, 0.0, len(t_grid))
        marks = ("o", "s", "^", "D", "v", "P")
        lines = (":", "-.", "--", "-")
        for i, t in enumerate(t_grid):
            grid = e5a["power_grid"]["same_model"][str(t)]
            ys = [float(grid[f"{s:.1f}"]) * 100.0 for s in s_grid]
            col = str(shades[i])
            ax_a.plot(
                [s * 100 for s in s_grid],
                ys,
                color=col,
                marker=marks[i % len(marks)],
                linestyle=lines[i % len(lines)],
                markersize=4.5,
            )
            near_alpha = abs(ys[-1] - alpha_pct) < 4.0
            ax_a.text(
                102.5,
                alpha_pct + 1.5 if near_alpha else ys[-1],
                f"$T = {t}$",
                color=col,
                va="bottom" if near_alpha else "center",
                fontsize=TXT,
            )
        ax_a.axhline(alpha_pct, color="#111827", linewidth=0.8, linestyle=(0, (1, 2)))
        ax_a.text(1.0, alpha_pct + 1.5, f"$\\alpha$ = {alpha_pct:.0f}%", fontsize=TXT, va="bottom")
        ax_a.set_xlim(-2.0, 116.0)
        ax_a.set_ylim(0.0, 100.0)
        ax_a.set_xlabel("Share of the category suppressed (%)")
        ax_a.set_ylabel("Mean per-category detection (%)")
        ax_a.grid(axis="y", **NEUTRAL_GRID)
        ax_a.set_title("(a)", loc="left", fontsize=9.6, fontweight="bold")

        monitors = (
            ("cross_family", "Cross-family", "#111827", "s", "-"),
            ("lenses_ref", "Lenses reference", "#52525B", "^", "--"),
            ("same_model", "Same model", "#6B7280", "o", ":"),
        )
        for key, label, col, mk, ls in monitors:
            ys = [float(e5a["fwer_s0_by_t"][key][str(t)]) * 100.0 for t in t_grid]
            ax_b.plot(t_grid, ys, color=col, marker=mk, linestyle=ls, markersize=4.5)
            near_alpha = abs(ys[-1] - alpha_pct) < 4.0
            ax_b.text(
                t_grid[-1] + 0.9,
                alpha_pct + 1.5 if near_alpha else ys[-1],
                label,
                color=col,
                va="bottom" if near_alpha else "center",
                fontsize=TXT,
            )
        ax_b.axhline(alpha_pct, color="#111827", linewidth=0.8, linestyle=(0, (1, 2)))
        ax_b.set_xticks(t_grid)
        ax_b.set_xlim(t_grid[0] - 1.5, t_grid[-1] + 15.5)
        ax_b.set_ylim(0.0, 100.0)
        ax_b.set_xlabel("Calls per stream $T$")
        ax_b.set_ylabel("Family-wise false alarms, no suppression (%)")
        ax_b.grid(axis="y", **NEUTRAL_GRID)
        ax_b.set_title("(b)", loc="left", fontsize=9.6, fontweight="bold")
        return _save_with_manifest(
            fig,
            out_dir / "fig_e5a_omission_power",
            {
                "figure": "fig_e5a_omission_power",
                "raw_data": "results/summary/e5a_omission_power.json",
                "transformations": [
                    "(a) power_grid.same_model: mean per-category Holm-adjusted detection",
                    "(b) fwer_s0_by_t: any-category rejection rate at zero suppression",
                    f"{e5a['n_reps']} simulation repetitions per cell",
                ],
                "palette": "neutral greys with distinct markers and line styles",
                "alt_text": "Left: detection power against share of a category removed, one line "
                "per call budget. Right: family-wise false-alarm rate against call budget for "
                "three reference monitors.",
            },
        )


def plot_e5a_calibration(adv: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Appendix: Core-5 odds-ratio calibration: (a) null FWER; (b) power at one budget."""
    with _pub_style_context():
        cal = adv["e5a_calibrated_cross_family"]
        alpha_pct = float(cal["alpha"]) * 100.0
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(FIG_WIDTH_IN, 2.6), layout="constrained", width_ratios=[1.0, 1.15]
        )
        t_lbls = sorted(cal["fwer_s0_naive_cross"], key=int)
        x = np.arange(len(t_lbls))
        w = 0.36
        sets = (
            ("fwer_s0_naive_cross", "Uncalibrated", "#D1D5DB", "//", -w / 2),
            ("fwer_s0_calibrated_cross", "Calibrated", "#52525B", None, w / 2),
        )
        for key, label, col, hatch, dx in sets:
            vals = [float(cal[key][t]) * 100.0 for t in t_lbls]
            bars = ax_a.bar(
                x + dx, vals, w, color=col, edgecolor="#1F2937", hatch=hatch, label=label
            )
            for rect, v in zip(bars, vals, strict=True):
                ax_a.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 1.5,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=TXT,
                )
        ax_a.axhline(alpha_pct, color="#111827", linewidth=0.8, linestyle=(0, (1, 2)))
        ax_a.text(
            len(t_lbls) - 0.08,
            alpha_pct + 1.2,
            f"$\\alpha$ = {alpha_pct:.0f}%",
            fontsize=TXT,
            va="bottom",
            ha="right",
        )
        ax_a.set_xticks(x, [f"$T = {t}$" for t in t_lbls])
        ax_a.set_xlim(-0.6, len(t_lbls) - 0.05)
        ax_a.set_ylim(0.0, 100.0)
        ax_a.set_ylabel("Family-wise false alarms (%)")
        ax_a.legend(frameon=False, loc="upper left", fontsize=TXT)
        ax_a.grid(axis="y", **NEUTRAL_GRID)
        ax_a.set_title("(a)", loc="left", fontsize=9.6, fontweight="bold")

        t_pow = "20" if "20" in cal["power_naive_cross"] else t_lbls[-1]
        for key, label, col, mk, ls in (
            ("power_naive_cross", "Uncalibrated", "#9CA3AF", "s", "--"),
            ("power_calibrated_cross", "Calibrated", "#111827", "o", "-"),
        ):
            grid = cal[key][t_pow]
            ss = sorted(grid, key=float)
            ys = [float(grid[s]) * 100.0 for s in ss]
            ax_b.plot(
                [float(s) * 100 for s in ss],
                ys,
                color=col,
                marker=mk,
                linestyle=ls,
                markersize=4.5,
                label=label,
            )
        ax_b.set_xlim(0.0, 104.0)
        ax_b.set_ylim(0.0, 100.0)
        ax_b.set_xlabel(f"Share of the category suppressed (%), $T = {t_pow}$")
        ax_b.set_ylabel("Mean per-category detection (%)")
        ax_b.legend(frameon=False, loc="upper left", fontsize=TXT)
        ax_b.grid(axis="y", **NEUTRAL_GRID)
        ax_b.set_title("(b)", loc="left", fontsize=9.6, fontweight="bold")
        return _save_with_manifest(
            fig,
            out_dir / "fig_e5a_calibration",
            {
                "figure": "fig_e5a_calibration",
                "raw_data": "advanced_diagnostics.json (e5a_calibrated_cross_family)",
                "transformations": [f"setup: {cal['setup']}", str(cal["calibration_method"])],
                "palette": "neutral greys; hatch distinguishes uncalibrated",
                "alt_text": "Left: family-wise false alarms with and without calibration "
                "at three call budgets. Right: detection power against suppression share.",
            },
        )


def plot_thm2_prospective(adv: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Appendix: PROSPECTIVE Theorem 2 thresholds (zero human labels); drawn grey and dashed."""
    with _pub_style_context():
        lb = adv["theorem2_tipping_points"]["laundry_bear_m1"]
        curve = lb["hypergeom_curve"]
        ns = [int(r["n"]) for r in curve]
        need = [float(r["min_precision"]) * 100.0 for r in curve]
        grey = PROSPECTIVE_STYLE["color"]
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 2.6), layout="constrained")
        ax.plot(
            ns,
            need,
            color=grey,
            linestyle=PROSPECTIVE_STYLE["linestyle"],
            marker="o",
            markerfacecolor="#FFFFFF",
            markersize=4.5,
        )
        ax.text(ns[-1] + 0.8, need[-1], "fixed-$n$ bound", color=grey, va="center", fontsize=TXT)
        stops = lb["wor_betting_stop_step_by_precision"]
        for tag, step in stops.items():
            if step is None:
                continue
            prec = float(tag.removesuffix("pct"))
            ax.plot(
                [int(step)],
                [prec],
                marker="D",
                color=grey,
                markerfacecolor="#FFFFFF",
                markersize=5.0,
                linestyle="none",
            )
        ax.text(
            0.985,
            0.95,
            "Prospective: zero human labels.\nDiamonds: betting test stopping step "
            "at an assumed precision.",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=grey,
            fontsize=TXT,
        )
        ax.set_xlim(0.0, int(lb["pool_m"]) + 9.0)
        ax.set_ylim(0.0, 105.0)
        ax.set_xlabel(f"Items audited $n$ (pool of {int(lb['pool_m'])})")
        ax.set_ylabel("Valid-and-distinct share needed (%)")
        ax.grid(True, **NEUTRAL_GRID)
        return _save_with_manifest(
            fig,
            out_dir / "fig_thm2_prospective",
            {
                "figure": "fig_thm2_prospective",
                "raw_data": "results/summary/advanced_diagnostics.json (theorem2_tipping_points)",
                "transformations": ["Exact hypergeometric and betting thresholds; no human labels"],
                "palette": "grey dashed (prospective, not an empirical result)",
                "alt_text": "Grey dashed curve of the share of audited items that would need to be "
                "confirmed valid and distinct to reject the Repeat Chao2 limit, by audit size.",
            },
        )


def plot_omission_budget_law(adv: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Appendix: analytic minimum calls for 80% power against category base rate (log y)."""
    with _pub_style_context():
        rows = adv["e5a_min_budget_poisson_known_baseline"]
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 2.6), layout="constrained")
        grey = PROSPECTIVE_STYLE["color"]
        for key, mk, ls in (
            ("t_min_s100", "o", "-"),
            ("t_min_s70", "s", "--"),
            ("t_min_s50", "^", ":"),
        ):
            pts = [
                (float(r["baseline_mentions_per_round"]), int(r[key]))
                for r in rows
                if r.get(key) is not None
            ]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(
                xs,
                ys,
                color=grey,
                marker=mk,
                linestyle=ls,
                markerfacecolor="#FFFFFF",
                markersize=4.5,
            )
            share = key.removeprefix("t_min_s")
            ax.text(
                xs[-1] + 0.02, ys[-1], f"{share}% suppressed", color=grey, va="center", fontsize=TXT
            )
        ax.set_yscale("log")
        ax.set_xlim(0.0, max(float(r["baseline_mentions_per_round"]) for r in rows) + 0.3)
        ax.set_xlabel("Category base rate (mentions per call)")
        ax.set_ylabel("Minimum calls for 80% power (log scale)")
        ax.grid(True, which="major", **NEUTRAL_GRID)
        return _save_with_manifest(
            fig,
            out_dir / "fig_omission_budget_law",
            {
                "figure": "fig_omission_budget_law",
                "raw_data": "results/summary/advanced_diagnostics.json "
                "(e5a_min_budget_poisson_known_baseline)",
                "transformations": ["Analytic known-baseline Poisson calculation; not simulated"],
                "palette": "grey (analytic, not an empirical result)",
                "alt_text": "Minimum number of calls needed for eighty percent power to detect "
                "suppression of a category, against the category base rate, on a log axis.",
            },
        )


def plot_e8_theorem1_mc(e8: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Appendix Figure E8: Monte Carlo verification of Theorem 1 minimax power ceiling."""
    with _pub_style_context():
        grid = e8.get("grid") or []
        t_vals = sorted({int(r["t"]) for r in grid})
        fig, axes = plt.subplots(
            1, len(t_vals), figsize=(FIG_WIDTH_IN, 2.35), sharey=True, layout="constrained"
        )
        if len(t_vals) == 1:
            axes = [axes]
        for ax, t_val in zip(axes, t_vals, strict=True):
            sub = sorted([r for r in grid if int(r["t"]) == t_val], key=lambda r: float(r["eta"]))
            etas = [float(r["eta"]) for r in sub]
            bound = [float(r["theorem1_tight_bound"]) for r in sub]
            np_ind = [float(r["np_power_indep"]) for r in sub]
            chao_p = [float(r["chao2_q1_power_indep"]) for r in sub]
            ax.plot(
                etas, bound, "--", color=OKABE_ITO["black"], linewidth=1.2, label="Thm. 1 ceiling"
            )
            ax.plot(etas, np_ind, "o-", color="#52525B", markersize=3.5, label="Optimal passive")
            ax.plot(
                etas,
                chao_p,
                "s:",
                color="#9CA3AF",
                markersize=3.5,
                label="Chao2 $Q_1$ test",
            )
            ax.set_xscale("log")
            ax.set_xlabel("Tail mass $\\eta$")
            ax.text(0.04, 0.93, f"$T = {t_val}$", transform=ax.transAxes, va="top", fontsize=9)
            ax.grid(True, **NEUTRAL_GRID)
        axes[0].set_ylabel("Detection Power ($\\alpha=0.05$)")
        axes[0].set_ylim(0.0, 1.05)
        axes[-1].legend(frameon=False, loc="lower right", fontsize=8)

        return _save_with_manifest(
            fig,
            out_dir / "fig_e8_theorem1_mc",
            {
                "figure": "fig_e8",
                "raw_data": "results/summary/e8_theorem1_mc.json",
                "transformations": [
                    f"Monte Carlo ({e8['n_trials']} trials/cell) of passive head+tail samplers"
                ],
                "palette": "neutral greys (simulation, not a method comparison)",
                "alt_text": "Four-panel log-scale plot comparing simulated optimal passive test "
                "and Chao2 Q1 test power against Theorem 1 minimax upper bound across T=5..40.",
            },
        )
