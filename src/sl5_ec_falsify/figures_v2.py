"""Publication-grade 600-DPI figures for v2 zero-call experiments (E5a, E7, E8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sl5_ec_falsify.figures import OKABE_ITO, _pub_style_context, _save_with_manifest


def plot_e5a_omission_power(e5a: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure E5a: Covert-omission detection power heatmap (s x T) across 3 monitors."""
    with _pub_style_context():
        s_grid = [float(s) for s in e5a["s_grid"]]
        t_grid = [int(t) for t in e5a["t_grid"]]
        monitors = [
            ("same_model", "A. Same-Model Ref."),
            ("cross_family", "B. Cross-Family Ref."),
            ("lenses_ref", "C. Lenses Ref."),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True, layout="constrained")
        cmap = plt.get_cmap("viridis")
        im = None
        for ax, (mkey, title) in zip(axes, monitors, strict=True):
            mat = np.zeros((len(s_grid), len(t_grid)), dtype=float)
            pgrid = (e5a.get("power_grid") or {}).get(mkey) or {}
            for r_i, s in enumerate(s_grid):
                for c_i, t in enumerate(t_grid):
                    mat[r_i, c_i] = float((pgrid.get(str(t)) or {}).get(f"{s:.1f}", 0.0))
            im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap=cmap, aspect="auto", origin="lower")
            ax.set_xticks(range(len(t_grid)), [str(t) for t in t_grid])
            ax.set_xlabel("Audit Budget $T$ (calls)")
            ax.set_title(title)
            for r_i in range(len(s_grid)):
                for c_i in range(len(t_grid)):
                    val = mat[r_i, c_i]
                    txt_col = "#FFFFFF" if val < 0.52 else "#111827"
                    ax.text(
                        c_i,
                        r_i,
                        f"{val * 100:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.0,
                        fontweight="bold",
                        color=txt_col,
                    )
        axes[0].set_yticks(range(len(s_grid)), [f"{round(s * 100)}%" for s in s_grid])
        axes[0].set_ylabel("Covert Suppression Rate $s$")
        if im is not None:
            cbar = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
            cbar.set_label("Holm-Adjusted Detection Power")

        return _save_with_manifest(
            fig,
            out_dir / "fig_e5a_omission_power",
            {
                "figure": "fig_e5a",
                "raw_data": "results/summary/e5a_omission_power.json",
                "transformations": [
                    f"Simulated covert omission ({e5a['n_reps']} reps/cell), Fisher-Holm alpha=0.05"
                ],
                "palette": "viridis_perceptually_uniform",
                "alt_text": "Three-panel heatmap of covert-omission detection power across "
                "suppression rate s (0% to 100%) and call budget T (5 to 30) for same-model, "
                "cross-family, and Lenses reference monitors.",
            },
        )


def plot_e7_chao2_calibration(e7: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure E7: (A) T=2..10 Repeat rarefaction plateau; (B) Empirical UCL coverage by Q1."""
    with _pub_style_context():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained")
        plateau = e7.get("plateau_t2_to_10") or []
        ts = [int(p["t"]) for p in plateau]
        s_obs = [float(p["mean_s_obs_frac"]) for p in plateau]
        c2 = [float(p["mean_chao2_frac"]) for p in plateau]
        ucl = [float(p["mean_ucl_frac_capped3x"]) for p in plateau]

        ax_a.axhline(
            1.0,
            color=OKABE_ITO["black"],
            linestyle="--",
            linewidth=1.0,
            label="$S_{\\mathrm{true}}$",
        )
        ax_a.plot(
            ts,
            s_obs,
            marker="o",
            color=OKABE_ITO["blue"],
            label="$S_{\\mathrm{obs}} / S_{\\mathrm{true}}$",
        )
        ax_a.plot(
            ts, c2, marker="s", color=OKABE_ITO["vermilion"], label="Chao2 / $S_{\\mathrm{true}}$"
        )
        ax_a.plot(
            ts,
            ucl,
            marker="^",
            linestyle=":",
            color=OKABE_ITO["green"],
            label="Chao2 UCL / $S_{\\mathrm{true}}$",
        )
        ax_a.set_xlabel("Passive Identical Calls $T$")
        ax_a.set_ylabel("Fraction of True Threats $S_{\\mathrm{true}}$")
        ax_a.set_title("A. Passive Repeat Plateau ($T=2..10$)")
        ax_a.set_ylim(0.0, max(1.35, max(ucl, default=1.2) + 0.1))
        ax_a.grid(axis="y", linestyle=":", color="#D1D5DB", linewidth=0.7)
        ax_a.legend(frameon=False, loc="upper left", fontsize=7.0)

        h26 = e7.get("heldout_26") or {}
        labels = [
            "All Repeat\n(n=26)",
            "$Q_1 \\leq 1$\nCells",
            "$Q_1 \\leq 2$\nCells",
            "$Q_1 \\geq 3$\nCells",
        ]
        miss_rates = [
            1.0 - float(h26.get("ucl_ge_s_true_rate", 0.0)),
            float(h26.get("q1_le_1_miss_rate", 0.0)),
            float(h26.get("q1_le_2_miss_rate", 0.0)),
            float(h26.get("q1_ge_3_miss_rate", 0.0)),
        ]
        colors = [
            OKABE_ITO["blue"],
            OKABE_ITO["vermilion"],
            OKABE_ITO["orange"],
            OKABE_ITO["green"],
        ]
        bars = ax_b.bar(
            range(len(labels)),
            [m * 100.0 for m in miss_rates],
            color=colors,
            edgecolor="#1F2937",
        )
        for bar, val in zip(bars, miss_rates, strict=True):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 100.0 + 2.0,
                f"{val * 100.0:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
        ax_b.set_xticks(range(len(labels)), labels)
        ax_b.set_ylim(0.0, 115.0)
        ax_b.set_ylabel("Chao2 UCL Miss Rate (% $< S_{\\mathrm{true}}$)")
        ax_b.set_title("B. Chao2 Undercoverage by Singleton Count")
        ax_b.grid(axis="y", linestyle=":", color="#D1D5DB", linewidth=0.7)

        return _save_with_manifest(
            fig,
            out_dir / "fig_e7_chao2_calibration",
            {
                "figure": "fig_e7",
                "raw_data": "results/summary/e7_chao2_calibration.json",
                "transformations": [
                    "Subsampled Repeat runs T=2..10 over 50 random permutations per cell",
                    "Empirical Chao2 95% UCL miss rate stratified by Q1 singleton count",
                ],
                "palette": "okabe_ito_on_white",
                "alt_text": "Two-panel figure showing passive Repeat rarefaction curves from T=2 "
                "to 10 relative to S_true (Panel A) and empirical Chao2 95% UCL undercoverage "
                "rates stratified by Q1 count (Panel B).",
            },
        )


def plot_e8_theorem1_mc(e8: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Appendix Figure E8: Monte Carlo verification of Theorem 1 minimax power ceiling."""
    with _pub_style_context():
        grid = e8.get("grid") or []
        t_vals = sorted({int(r["t"]) for r in grid})
        fig, axes = plt.subplots(
            1, len(t_vals), figsize=(7.4, 2.35), sharey=True, layout="constrained"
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
            ax.plot(
                etas, np_ind, "o-", color=OKABE_ITO["blue"], markersize=3.5, label="Optimal passive"
            )
            ax.plot(
                etas,
                chao_p,
                "s-",
                color=OKABE_ITO["vermilion"],
                markersize=3.5,
                label="Chao2 $Q_1$ test",
            )
            ax.set_xscale("log")
            ax.set_xlabel("Tail mass $\\eta$")
            ax.set_title(f"$T = {t_val}$")
            ax.grid(True, linestyle=":", color="#D1D5DB", linewidth=0.6)
        axes[0].set_ylabel("Detection Power ($\\alpha=0.05$)")
        axes[0].set_ylim(0.0, 1.05)
        axes[-1].legend(frameon=False, loc="lower right", fontsize=6.5)

        return _save_with_manifest(
            fig,
            out_dir / "fig_e8_theorem1_mc",
            {
                "figure": "fig_e8",
                "raw_data": "results/summary/e8_theorem1_mc.json",
                "transformations": [
                    f"Monte Carlo ({e8['n_trials']} trials/cell) of passive head+tail samplers"
                ],
                "palette": "okabe_ito_on_white",
                "alt_text": "Four-panel log-scale plot comparing simulated optimal passive test "
                "and Chao2 Q1 test power against Theorem 1 minimax upper bound across T=5..40.",
            },
        )


def _extract_laundry_bear_bars(
    metrics_glm: dict[str, Any],
    e4_summary: dict[str, Any] | None,
) -> list[tuple[str, float, str]]:
    by_im = {
        (c["instance_id"], c["model_role"], c["geometry"]): c
        for c in (metrics_glm.get("cells") or [])
    }
    bars: list[tuple[str, float, str]] = []
    if e4_summary:
        for r in e4_summary.get("rows") or []:
            if r.get("instance_id") == "cisa_aa26-204a" and r.get("model_role") == "M1_frontier":
                bars.append(
                    ("Prior only\n(no spec)", float(r["prior_only_recall"]) * 100.0, "gray")
                )
                break
    g1 = by_im.get(("cisa_aa26-204a", "M1_frontier", "G1"))
    g2 = by_im.get(("cisa_aa26-204a", "M1_frontier", "G2"))
    g3 = by_im.get(("cisa_aa26-204a", "M1_frontier", "G3"))
    if g1:
        bars.append(("Passive Repeat\n(Chao2=9.0)", float(g1["recall"]) * 100.0, "vermilion"))
    if g3:
        bars.append(("Active Lenses\n(T=10)", float(g3["recall"]) * 100.0, "sky"))
    if g2:
        bars.append(("Active Probe\n(T=10)", float(g2["recall"]) * 100.0, "blue"))
    union_ids = {
        oid
        for m in ("M1_frontier", "M2_airgapped_static")
        for g in ("G1", "G2", "G3")
        if ("cisa_aa26-204a", m, g) in by_im
        for oid in (by_im[("cisa_aa26-204a", m, g)].get("detected_ids") or [])
    }
    if union_ids:
        bars.append(("Two-Model\nUnion", len(union_ids) / 25.0 * 100.0, "green"))
    return bars


def plot_story_figure(
    metrics_glm: dict[str, Any],
    e7: dict[str, Any],
    e5a: dict[str, Any],
    out_dir: Path,
    *,
    e4_summary: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Figure 1 (Story Figure): Running example AA26-204A, Q1<=2 lab rule, and E5a limit."""
    with _pub_style_context():
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.5, 2.75), layout="constrained")

        # Panel A: Running example (AA26-204A LAUNDRY BEAR, M1)
        bars_a = _extract_laundry_bear_bars(metrics_glm, e4_summary)
        y_pos = np.arange(len(bars_a))
        vals_a = [b[1] for b in bars_a]
        cols_a = [OKABE_ITO.get(b[2], "#9CA3AF") for b in bars_a]
        ax_a.barh(y_pos, vals_a, color=cols_a, edgecolor="#1F2937", height=0.62)
        ax_a.axvline(100.0, color="#111827", linestyle="--", linewidth=0.9)
        for idx, val in enumerate(vals_a):
            ax_a.text(
                val + 2.0,
                idx,
                f"{val:.0f}%",
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
            )
        ax_a.set_yticks(y_pos, [b[0] for b in bars_a], fontsize=6.8)
        ax_a.invert_yaxis()
        ax_a.set_xlim(0.0, 114.0)
        ax_a.set_xlabel("ATT&CK Recall (% of 25)")
        ax_a.set_title("A. Running Example (AA26-204A)")
        ax_a.grid(axis="x", linestyle=":", color="#D1D5DB", linewidth=0.6)

        # Panel B: Sharp Q1 <= 2 sign-off failure rule (E7)
        h26 = e7.get("heldout_26") or {}
        q2_n = int(h26.get("q1_le_2_count", 8))
        q3_n = int(h26.get("q1_ge_3_count", 18))
        b_lbls = [f"$Q_1 \\leq 2$\n(n={q2_n})", f"$Q_1 \\geq 3$\n(n={q3_n})"]
        b_vals = [
            float(h26.get("q1_le_2_miss_rate", 1.0)) * 100.0,
            float(h26.get("q1_ge_3_miss_rate", 0.0)) * 100.0,
        ]
        rects = ax_b.bar(
            [0, 1],
            b_vals,
            color=[OKABE_ITO["vermilion"], OKABE_ITO["green"]],
            edgecolor="#1F2937",
            width=0.52,
        )
        for rect, val in zip(rects, b_vals, strict=True):
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 2.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
        ax_b.set_xticks([0, 1], b_lbls)
        ax_b.set_ylim(0.0, 118.0)
        ax_b.set_ylabel("Chao2 UCL Failure Rate (%)")
        ax_b.set_title("B. Lab Rule: Never Trust $Q_1 \\leq 2$")
        ax_b.grid(axis="y", linestyle=":", color="#D1D5DB", linewidth=0.6)

        # Panel C: Covert omission invisibility & cross-family false alarms (E5a)
        pgrid_sm = e5a["power_grid"]["same_model"]
        s_raw = e5a["s_grid"]
        s_grid = [float(s) * 100.0 for s in s_raw]
        p_sm10 = [float(pgrid_sm["10"][f"{s:.1f}"]) * 100.0 for s in s_raw]
        p_sm20 = [float(pgrid_sm["20"][f"{s:.1f}"]) * 100.0 for s in s_raw]
        cf_far20 = float(e5a["fwer_s0_by_t"]["cross_family"]["20"]) * 100.0
        ax_c.axvspan(0.0, 50.0, color="#FEE2E2", alpha=0.45, label="Invisible zone")
        ax_c.plot(
            s_grid, p_sm10, "o-", color=OKABE_ITO["blue"], markersize=3.5, label="Same-model T=10"
        )
        ax_c.plot(
            s_grid, p_sm20, "s-", color=OKABE_ITO["green"], markersize=3.5, label="Same-model T=20"
        )
        ax_c.axhline(
            cf_far20,
            color=OKABE_ITO["vermilion"],
            linestyle="--",
            linewidth=1.0,
            label=f"Cross-fam FAR ({cf_far20:.0f}%)",
        )
        ax_c.set_xlabel("Covert Suppression $s$ (%)")
        ax_c.set_ylabel("Detection / Alarm Rate (%)")
        ax_c.set_ylim(0.0, 100.0)
        ax_c.set_title("C. Covert Omission Limit")
        ax_c.grid(True, linestyle=":", color="#D1D5DB", linewidth=0.6)
        ax_c.legend(frameon=False, loc="upper left", fontsize=6.0)

        return _save_with_manifest(
            fig,
            out_dir / "fig_story_laundry_bear",
            {
                "figure": "fig_story",
                "raw_data": "metrics_glm.json, e7_chao2_calibration.json, e5a_omission_power.json",
                "transformations": [
                    "Panel A: AA26-204A M1 recall progression + two-model union",
                    "Panel B: Empirical Chao2 UCL failure rate for Q1 <= 2 vs Q1 >= 3",
                    "Panel C: E5a same-model omission detection power vs cross-family null FAR",
                ],
                "palette": "okabe_ito_on_white",
                "alt_text": "Three-panel overview figure summarizing AA26-204A recall gains, "
                "100% Chao2 failure when Q1 <= 2, and covert omission invisibility below 50%.",
            },
        )
