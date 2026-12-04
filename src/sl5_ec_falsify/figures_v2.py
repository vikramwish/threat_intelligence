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
            "$Q_1 \\le 1$\nCells",
            "$Q_1 \\le 2$\nCells",
            "$Q_1 \\ge 3$\nCells",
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
        ax_b.set_ylabel("Chao2 UCL Miss Rate (\\% $< S_{\\mathrm{true}}$)")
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
