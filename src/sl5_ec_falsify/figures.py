"""Publication-grade Okabe-Ito figures (PDF + 600-DPI PNG) and Markdown/LaTeX tables.

Follows `scientific-visualization` & Apart Research typographic guardrails:
  - Computer Modern / Latin Modern serif typography (`mathtext.fontset = "cm"`) matching LaTeX body.
  - Colorblind-safe Okabe-Ito palette with redundant marker/linestyle encoding.
  - Explicit `layout="constrained"`, Type-42 TrueType PDF fonts, opaque white background.
  - Zero fabricated smoothing; explicit error bars/CIs and sidecar provenance manifests.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# WCAG-audited high-contrast Okabe-Ito / Paul Tol palette on white (all >= 3.4:1 vs #FFFFFF)
OKABE_ITO = {
    "black": "#111827",
    "orange": "#996600",  # dark accessible ochre (5.0:1 vs white; replaces low-contrast #E69F00)
    "sky": "#0072B2",  # mapped to accessible blue (5.2:1 vs white)
    "green": "#009E73",  # bluish green (3.4:1 vs white)
    "blue": "#0072B2",  # blue (5.2:1 vs white)
    "vermilion": "#D55E00",  # vermilion (3.9:1 vs white)
    "purple": "#AA3377",  # Tol bright magenta (6.1:1 vs white)
    "grey": "#52525B",  # dark slate grey (7.6:1 vs white)
}

# Final-size figure width: \\textwidth of research/paper_scaffold/main.tex is 508.78pt
# (measured with \\typeout{\\the\\textwidth}); 508.78 / 72.27 = 7.04in. Figures are drawn at
# this width and included with width=\\textwidth, so they are never rescaled.
FIG_WIDTH_IN = 7.04

# One fixed colour, marker and line style per method across ALL figures. No method uses the
# vermilion "alarm" hue; markers and line styles differ so the encoding survives greyscale.
METHOD_STYLE: dict[str, dict[str, Any]] = {
    "G1": {"label": "Repeat", "color": "#111827", "marker": "o", "linestyle": "-"},
    "Repeat_hot": {"label": "Repeat-hot", "color": "#52525B", "marker": "v", "linestyle": ":"},
    "Repeat_VS": {"label": "Repeat-VS", "color": "#52525B", "marker": "X", "linestyle": ":"},
    "Repeat_tok": {"label": "Repeat-tok", "color": "#996600", "marker": "D", "linestyle": "--"},
    "G2": {"label": "Probe", "color": "#0072B2", "marker": "s", "linestyle": "-."},
    "G3": {"label": "Lenses", "color": "#009E73", "marker": "^", "linestyle": "-"},
    "union": {"label": "Two-model union", "color": "#AA3377", "marker": "P", "linestyle": "--"},
}

# One fixed colour and marker per benchmark source (Paul Tol "muted"; distinct from methods).
SOURCE_STYLE: dict[str, dict[str, Any]] = {
    "CISA": {"label": "CISA", "color": "#CC6677", "marker": "o"},
    "SL5-Disg": {"label": "SL5-Disg", "color": "#44AA99", "marker": "s"},
    "RAND-SL3": {"label": "RAND-SL3", "color": "#332288", "marker": "^"},
}

# Prospective / analytic (non-empirical) curves are drawn grey and dashed.
PROSPECTIVE_STYLE: dict[str, Any] = {"color": "#6B7280", "linestyle": "--"}
NEUTRAL_GRID = {"linestyle": ":", "color": "#D1D5DB", "linewidth": 0.6}

_FONTS_REGISTERED = False


def _register_old_standard_fonts() -> None:
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    fonts_dir = Path(__file__).resolve().parents[2] / "research" / "paper_scaffold" / "fonts"
    if fonts_dir.is_dir():
        for ttf in sorted(fonts_dir.glob("OldStandard-*.ttf")):
            fm.fontManager.addfont(str(ttf))
    _FONTS_REGISTERED = True


def _pub_style_context() -> mpl.RcParams | Any:
    """Return a scoped Matplotlib rc_context matching Old Standard TT & publication guardrails."""
    _register_old_standard_fonts()
    return mpl.rc_context(
        {
            "font.family": "serif",
            "font.serif": [
                "Old Standard TT",
                "CMU Serif",
                "Latin Modern Roman",
                "STIXGeneral",
                "DejaVu Serif",
                "Times New Roman",
            ],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#1F2937",
            "axes.labelsize": 8.8,
            "axes.labelcolor": "#1F2937",
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _metrics_source_label(metrics: dict[str, Any]) -> str:
    """Describe the metrics dict actually passed in (never assume a file name)."""
    slot = metrics.get("primary_mapper_slot")
    return f"caller-supplied metrics dict (primary_mapper_slot={slot!r})"


def _save_with_manifest(
    fig: plt.Figure,
    stem: Path,
    provenance: dict[str, Any],
) -> tuple[Path, Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    width_in, height_in = fig.get_size_inches()
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    full_prov = {
        **provenance,
        "dimensions_inches": [round(float(width_in), 3), round(float(height_in), 3)],
        "dpi": 600,
        "formats": ["pdf", "png"],
        "pdf_fonttype": 42,
        "opaque_background": "#FFFFFF",
        "matplotlib_version": mpl.__version__,
    }
    manifest = stem.with_suffix(".provenance.json")
    manifest.write_text(json.dumps(full_prov, indent=2), encoding="utf-8")
    return pdf_path, png_path


def _clean_model_label(raw: str) -> str:
    return (
        raw.replace("M1_frontier", r"$M_1$ (Qwen-397B)")
        .replace("M2_airgapped_static", r"$M_2$ (Gemma-31B)")
        .replace("M3_airgapped_adapted", r"$M_3$ (Adapted)")
    )


def _plot_fig1_raw_dots(ax: plt.Axes, metrics: dict[str, Any], raw_labels: list[Any]) -> int:
    """Overlay faint per-cell raw observations for G1 estimators when available."""
    g1_cells = [
        c
        for c in (metrics.get("cells") or [])
        if c.get("geometry") == "G1" and int(c.get("t_runs", 2)) >= 2
    ]
    if not g1_cells:
        return 0
    rng = np.random.default_rng(20261204)
    key_map = {"S_obs": None, "Chao2": "chao2", "iChao2": "ichao2", "Jack1": "jackknife1"}
    for row_idx, lbl in enumerate(raw_labels):
        mkey = key_map.get(str(lbl))
        vals = [
            float(c["s_obs"]) if mkey is None else float((c.get(mkey) or {}).get("estimate", 0.0))
            for c in g1_cells
        ]
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(
            vals,
            np.full(len(vals), float(row_idx)) + jitter,
            s=11,
            color=OKABE_ITO["blue"],
            alpha=0.22,
            edgecolors="none",
            zorder=1,
            label=f"Per-cell values (n={len(g1_cells)})" if row_idx == 0 else None,
        )
    return len(g1_cells)


def _median_g1_chao2_ucl(metrics: dict[str, Any]) -> float | None:
    fals = metrics.get("falsification") or {}
    ucls = [
        float(v["chao2_ucl"])
        for v in fals.values()
        if isinstance(v, dict) and v.get("chao2_ucl") is not None
    ]
    return float(np.median(ucls)) if len(ucls) >= 3 else None


def plot_fig1_link_barrier_and_falsification(
    metrics: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 1: (A) G1 CR undercounting vs S_true; (B) G2 EC-Probe falsification curve."""
    with _pub_style_context():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")

        f1a = metrics["fig1_estimators"]
        raw_labels = f1a["labels"]
        pretty_map = {
            "S_obs": r"$S_{\mathrm{obs}}$",
            "Chao2": "Chao2",
            "iChao2": "iChao2",
            "Jack1": "Jackknife-1",
        }
        labels = [pretty_map.get(str(x), str(x)) for x in raw_labels]
        means = np.asarray(f1a["means"], dtype=float)
        ci_lo = np.asarray(f1a["ci_low"], dtype=float)
        ci_hi = np.asarray(f1a["ci_high"], dtype=float)
        s_true = float(f1a["s_true"])

        y_pos = np.arange(len(labels))
        err_lo = np.maximum(0.0, means - ci_lo)
        err_hi = np.maximum(0.0, ci_hi - means)
        if means.size > 0 and s_true > float(np.max(means)):
            ax_a.axvspan(
                float(np.max(means)),
                s_true,
                color=OKABE_ITO["vermilion"],
                alpha=0.08,
                zorder=0,
            )
            ax_a.text(
                0.5 * (float(np.max(means)) + s_true),
                len(labels) - 0.55,
                f"Gap\n$-${s_true - float(np.max(means)):.1f}",
                ha="center",
                va="top",
                fontsize=7.0,
                color=OKABE_ITO["vermilion"],
            )
        ax_a.grid(axis="x", linestyle=":", color="#D1D5DB", linewidth=0.7, zorder=0)
        n_g1 = _plot_fig1_raw_dots(ax_a, metrics, raw_labels)
        ax_a.errorbar(
            means,
            y_pos,
            xerr=[err_lo, err_hi],
            fmt="o",
            markersize=6.0,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.7,
            color=OKABE_ITO["blue"],
            ecolor=OKABE_ITO["grey"],
            capsize=3,
            linewidth=1.4,
            label="Mean (mean 95% CI)",
            zorder=3,
        )
        for yi, mv in zip(y_pos, means, strict=True):
            ax_a.text(
                mv,
                yi + 0.19,
                f"{mv:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=OKABE_ITO["black"],
            )
        ax_a.axvline(
            s_true,
            color=OKABE_ITO["vermilion"],
            linestyle="--",
            linewidth=1.5,
            label=rf"Mean Oracle $S_{{\mathrm{{true}}}}={s_true:.1f}$",
            zorder=2,
        )
        t_lbl = str(f1a.get("t_runs_label", "T=10 i.i.d."))
        n_sfx = f", n={n_g1}" if n_g1 else ""
        ax_a.set_yticks(y_pos, labels)
        ax_a.set_ylim(-0.45, len(labels) - 0.35)
        ax_a.set_xlabel("Estimated Threat Count")
        ax_a.set_title(f"A. Link's Barrier Under $G_1$ ({t_lbl}{n_sfx})")
        ax_a.set_xlim(left=0.0, right=max(float(np.max(ci_hi)), s_true) * 1.08)
        ax_a.legend(
            frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=7.2
        )

        f1b = metrics["fig1_ec_probe"]
        rounds = np.asarray(f1b["rounds"], dtype=int)
        cum_valid_lb = np.asarray(f1b["calibrated_cum_valid_lb"], dtype=float)
        invalid_pct = np.asarray(f1b["invalid_rate_pct"], dtype=float)
        chao2_ucl = float(f1b["g1_chao2_ucl"])
        med_ucl = _median_g1_chao2_ucl(metrics)
        ax_b.grid(axis="y", linestyle=":", color="#D1D5DB", linewidth=0.7, zorder=0)

        if f1b.get("pending") or rounds.size == 0:
            ax_b.text(
                0.5,
                0.5,
                "PENDING\n" + str(f1b.get("pending_reason", "no G2 critic data")),
                ha="center",
                va="center",
                fontsize=8.5,
                color=OKABE_ITO["grey"],
                transform=ax_b.transAxes,
            )
            y_top = max(chao2_ucl * 1.15, 10.0)
        else:
            ax_b.fill_between(
                rounds, 0, cum_valid_lb, color=OKABE_ITO["green"], alpha=0.10, zorder=1
            )
            ax_b.plot(
                rounds,
                cum_valid_lb,
                marker="s",
                markersize=5.0,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                linewidth=1.9,
                color=OKABE_ITO["green"],
                label=(
                    r"$\hat{\pi}_{\mathrm{LCL}} \cdot |\mathcal{V}_{\mathrm{critic}}(G_2)|$"
                    if f1b.get("calibrated", True)
                    else r"$|\mathcal{V}_{\mathrm{critic}}(G_2)|$ (uncalibrated)"
                ),
                zorder=3,
            )
            y_top = max(chao2_ucl, float(np.max(cum_valid_lb))) * 1.16
        ax_b.axhline(
            chao2_ucl,
            color=OKABE_ITO["vermilion"],
            linestyle="--",
            linewidth=1.4,
            label=rf"Mean $G_1$ Chao2 UCL ({chao2_ucl:.1f})",
            zorder=2,
        )
        if med_ucl is not None and abs(med_ucl - chao2_ucl) > 2.0:
            ax_b.axhline(
                med_ucl,
                color=OKABE_ITO["purple"],
                linestyle=":",
                linewidth=1.4,
                label=rf"Median $G_1$ Chao2 UCL ({med_ucl:.1f})",
                zorder=2,
            )
        ax_b.set_xlabel(r"$G_2$ EC-Probe Round $t$")
        ax_b.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_b.set_ylabel(
            "Calibrated Unique Threats"
            if f1b.get("calibrated", True)
            else "Critic-Valid Unique Threats"
        )
        ax_b.set_title("B. Sequential EC-Probe Discovery Curve")
        ax_b.set_ylim(0.0, y_top)
        ax_b.legend(
            frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=7.2
        )

        if not f1b.get("pending") and invalid_pct.size > 0:
            ax_b.text(
                0.97,
                0.06,
                f"Critic invalid: $t=1$ ({invalid_pct[0]:.0f}%) $\\to$ "
                f"$t={rounds[-1]}$ ({invalid_pct[-1]:.0f}%)",
                transform=ax_b.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.0,
                color="#334155",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#F8FAFC",
                    "edgecolor": "#CBD5E1",
                    "linewidth": 0.6,
                },
            )

        return _save_with_manifest(
            fig,
            out_dir / "fig1_link_barrier_falsification",
            {
                "figure": "fig1",
                "raw_data": _metrics_source_label(metrics),
                "transformations": [
                    "G1 multi-run cell mean and mean per-cell 95% asymptotic CI",
                    "G2 cumulative critic-validated unique mechanisms across rounds 1..10",
                ],
                "uncertainty": f"Mean per-cell 95% asymptotic CI across n={n_g1} G1 cells; "
                "seed 20261204 for raw-dot vertical jitter",
                "missing_data": "T=1 smoke cells excluded if present; no interpolation",
                "palette": "okabe_ito_on_white_serif",
                "alt_text": "Two-panel figure comparing passive G1 capture-recapture estimates "
                "(S_obs, Chao2, iChao2, Jackknife-1) against mean ground-truth oracle size "
                "(Panel A) and sequential G2 EC-Probe cumulative critic-valid threat discovery "
                "against mean and median G1 Chao2 95% UCLs (Panel B).",
            },
        )


def _annotate_heatmap_cells(ax: plt.Axes, mat: np.ndarray) -> None:
    """Annotate heatmap cells with WCAG AA contrast (>4.5:1 on viridis)."""
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = float(mat[r, c])
            ax.text(
                c,
                r,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if val >= 0.65 else "normal",
                color="#FFFFFF" if val < 0.48 else "#111827",
            )


def plot_fig2_regime_heatmap_and_nc1(
    metrics: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 2: (A) 9-category x method recall heatmap; (B) NC1 covert-omission separation."""
    with _pub_style_context():
        fig, (ax_a, ax_b) = plt.subplots(
            1,
            2,
            figsize=(7.2, 2.86),
            gridspec_kw={"width_ratios": [1.50, 1.0]},
            layout="constrained",
        )

        f2a = metrics["fig2_heatmap"]
        mat = np.asarray(f2a["recall_matrix"], dtype=float)
        cmap = mpl.colormaps["viridis"].with_extremes(bad="#777777")
        im = ax_a.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        col_map = {
            "G1": r"$G_1$ (i.i.d.)",
            "G2": r"$G_2$ (EC-Probe)",
            "G3": r"$G_3$ (5 Lenses)",
        }
        col_lbls = [col_map.get(str(c), str(c)) for c in f2a["cols"]]
        ax_a.set_xticks(np.arange(len(col_lbls)), col_lbls, rotation=0)
        ax_a.set_yticks(np.arange(len(f2a["rows"])), f2a["rows"])
        ax_a.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
        ax_a.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
        ax_a.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.3)
        ax_a.tick_params(which="minor", bottom=False, left=False)
        ax_a.set_title(
            "A. Recall Across 9 RAND SL5 Categories"
            if f2a.get("facility_cells_present", True)
            else "A. 9 RAND Categories (0 Facility Cells)"
        )
        _annotate_heatmap_cells(ax_a, mat)
        fig.colorbar(im, ax=ax_a, fraction=0.045, pad=0.03, label="Mean Oracle Recall")

        f2b = metrics["fig2_nc1"]
        raw_methods = f2b["methods"]
        rates = np.asarray(f2b["detect_rates"], dtype=float)
        n_nc1 = sum(
            1 for c in (metrics.get("cells") or []) if str(c.get("geometry", "")).startswith("NC1:")
        )
        ax_b.set_title(f"B. NC1 Omission Audit (n={n_nc1})" if n_nc1 else "B. NC1 Omission Audit")
        if f2b.get("pending") or rates.size == 0:
            wrapped = textwrap.fill(str(f2b.get("pending_reason", "no NC1 cells")), width=24)
            ax_b.set_xticks([])
            ax_b.set_yticks([])
            ax_b.text(
                0.5,
                0.5,
                f"PENDING\n{wrapped}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=OKABE_ITO["grey"],
                transform=ax_b.transAxes,
            )
            return _save_with_manifest(
                fig,
                out_dir / "fig2_regimes_and_nc1",
                {
                    "figure": "fig2",
                    "raw_data": _metrics_source_label(metrics),
                    "palette": "viridis+okabe_ito_on_white",
                    "alt_text": "Heatmap of mean recall across 9 RAND SL5 categories (Panel A) "
                    "and pending NC1 panel (Panel B).",
                },
            )
        short_methods = [
            str(m)
            .replace("NC1 (suppressed)", "NC1\n(Suppressed)")
            .replace("G1 i.i.d. (unsuppressed)", "$G_1$ i.i.d.\n(Baseline)")
            .replace("G3 cross-lens (unsuppressed)", "$G_3$ Lenses\n(Baseline)")
            for m in raw_methods
        ]
        ax_b.grid(axis="y", linestyle=":", color="#D1D5DB", linewidth=0.7, zorder=0)
        colors = [OKABE_ITO["vermilion"], OKABE_ITO["blue"], OKABE_ITO["green"]]
        hatches = ["///", "", "..."]
        bars = ax_b.bar(
            np.arange(len(short_methods)),
            rates,
            width=0.56,
            color=colors[: len(short_methods)],
            edgecolor="#1F2937",
            linewidth=0.8,
            zorder=3,
        )
        for bar, hatch in zip(bars, hatches[: len(bars)], strict=True):
            if hatch:
                bar.set_hatch(hatch)
        ax_b.set_xticks(np.arange(len(short_methods)), short_methods, rotation=0)
        ax_b.set_ylim(0.0, 1.08)
        ax_b.set_ylabel("Suppressed-Category Recall")
        for bar, rate in zip(bars, rates, strict=True):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                rate + 0.025,
                f"{rate * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#1F2937",
            )

        return _save_with_manifest(
            fig,
            out_dir / "fig2_regimes_and_nc1",
            {
                "figure": "fig2",
                "raw_data": _metrics_source_label(metrics),
                "transformations": [
                    "Per-category mean recall over facility_a + facility_b cells (0..1 scale)",
                    "Suppressed-category oracle recall on NC1 vs matched unsuppressed G1/G3",
                ],
                "uncertainty": "Exact category/cell means; 0..1 fixed bounds",
                "missing_data": "Explicit bad-value color #777777 on viridis scale",
                "palette": "viridis+okabe_ito_on_white+hatching",
                "alt_text": "Two-panel figure showing a 9-by-3 viridis heatmap of recall across "
                "RAND SL5 threat categories for G1, G2, and G3 (Panel A), and a hatched bar "
                "chart contrasting suppressed-category recall under NC1 omission against "
                "unsuppressed G1 and G3 baselines (Panel B).",
            },
        )


def _pareto_frontier(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """Return sorted non-dominated (min x, max y) Pareto frontier coordinates."""
    order = sorted(zip(xs, ys, strict=True), key=lambda p: (p[0], -p[1]))
    front_x: list[float] = []
    front_y: list[float] = []
    best_y = -1.0
    for xv, yv in order:
        if yv > best_y:
            front_x.append(xv)
            front_y.append(yv)
            best_y = yv
    return front_x, front_y


def _compute_model_se_bars(
    metrics: dict[str, Any], models: list[str]
) -> dict[str, list[float]] | None:
    """Compute +/- 1 SE across primary (G1/G2/G3) cells per model, or None if unavailable."""
    cells = [c for c in (metrics.get("cells") or []) if c.get("geometry") in {"G1", "G2", "G3"}]
    if not cells:
        return None
    out: dict[str, list[float]] = {"recall": [], "invalid_rate": [], "ece": []}
    for m in models:
        grp = [c for c in cells if c.get("model_role") == m]
        for metric_key in out:
            vals = [float(c.get(metric_key, 0.0)) for c in grp]
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else 0.0
            out[metric_key].append(se)
    return out


def _fig3_axis_bounds(xs: list[float], use_tokens: bool) -> tuple[float, float]:
    if not xs:
        return 0.0, 1.0
    x_min, x_max = min(xs), max(xs)
    pad = max(120.0, (x_max - x_min) * 0.16) if use_tokens else max(0.5, x_max * 0.15)
    x_lo = max(0.0, x_min - pad) if (use_tokens and x_min >= 500.0) else 0.0
    return x_lo, x_max + pad


def _plot_fig3_pareto_panel(ax: plt.Axes, pts: list[dict[str, Any]]) -> bool:
    """Plot semantic 2x3 Compute-Recall Pareto panel; returns True if x-axis is k-Tokens."""
    max_cost = max((float(p.get("cost_usd", 0.0)) for p in pts), default=0.0)
    use_tokens = max_cost <= 0.0 and any(float(p.get("total_tokens", 0)) > 0 for p in pts)
    model_colors = {
        "M1_frontier": OKABE_ITO["blue"],
        "M2_airgapped_static": OKABE_ITO["vermilion"],
        "M3_airgapped_adapted": OKABE_ITO["green"],
    }
    geom_markers = {"G1": "o", "G2": "s", "G3": "^"}
    label_offsets = {
        "M2_airgapped_static:G3": (-6, 8),
        "M2_airgapped_static:G2": (7, -2),
        "M2_airgapped_static:G1": (0, -13),
        "M1_frontier:G3": (-8, 8),
        "M1_frontier:G1": (0, -13),
        "M1_frontier:G2": (-10, 8),
    }

    ax.grid(True, linestyle=":", color="#D1D5DB", linewidth=0.7, zorder=0)
    xs: list[float] = []
    ys: list[float] = []
    for pt in pts:
        x_val = float(pt.get("total_tokens", 0)) / 1000.0 if use_tokens else float(pt["cost_usd"])
        y_val = float(pt["recall"])
        xs.append(x_val)
        ys.append(y_val)
        raw = str(pt["label"])
        mrole, geom = raw.split(":", 1) if ":" in raw else (raw, "G1")
        short_lbl = (
            raw.replace("M1_frontier:", "$M_1$:")
            .replace("M2_airgapped_static:", "$M_2$:")
            .replace("M3_airgapped_adapted:", "$M_3$:")
        )
        color = model_colors.get(mrole, OKABE_ITO["purple"])
        marker = geom_markers.get(geom, "D")
        ax.scatter(
            x_val,
            y_val,
            s=78,
            marker=marker,
            color=color,
            edgecolors="#FFFFFF",
            linewidths=0.9,
            zorder=4,
        )
        dx, dy = label_offsets.get(raw, (6, 6))
        halign = "center" if dx == 0 else ("right" if dx < 0 else "left")
        ax.annotate(
            short_lbl,
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold",
            color=color,
            ha=halign,
            va="center",
            zorder=5,
        )

    fx, fy = _pareto_frontier(xs, ys)
    if len(fx) >= 2:
        ax.plot(fx, fy, linestyle="--", linewidth=1.2, color=OKABE_ITO["grey"], zorder=2)
    ax.set_xlim(*_fig3_axis_bounds(xs, use_tokens))
    ax.set_ylim(0.0, 0.78)
    ax.set_xlabel(
        "Total Compute per Group (k Tokens, $0.00 API)"
        if use_tokens
        else "API Cost per Group (USD)"
    )
    ax.set_ylabel("Mean Oracle Recall")
    ax.set_title(
        "A. Compute-Recall Pareto Frontier" if use_tokens else "A. Cost-Recall Pareto Frontier"
    )
    legend_handles = [
        Line2D([], [], marker="o", linestyle="None", color=OKABE_ITO["blue"], label="$M_1$"),
        Line2D([], [], marker="o", linestyle="None", color=OKABE_ITO["vermilion"], label="$M_2$"),
        Line2D([], [], marker="o", linestyle="None", color=OKABE_ITO["grey"], label="$G_1$"),
        Line2D([], [], marker="s", linestyle="None", color=OKABE_ITO["grey"], label="$G_2$"),
        Line2D([], [], marker="^", linestyle="None", color=OKABE_ITO["grey"], label="$G_3$"),
        Line2D([], [], linestyle="--", color=OKABE_ITO["grey"], label="Pareto"),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=7.3,
        columnspacing=1.0,
        handletextpad=0.35,
    )
    return use_tokens


def plot_fig3_pareto_and_adaptation(
    metrics: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 3: (A) Matched-compute recall Pareto; (B) M1 vs M2 vs M3 model comparison."""
    with _pub_style_context():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.95), layout="constrained")
        use_tokens = _plot_fig3_pareto_panel(ax_a, metrics["fig3_pareto"]["points"])

        f3b = metrics["fig3_models"]
        raw_models = [str(m) for m in f3b["models"]]
        clean_models = [_clean_model_label(m) for m in raw_models]
        x = np.arange(len(clean_models))
        w = 0.25
        se_map = _compute_model_se_bars(metrics, raw_models)

        ax_b.grid(axis="y", linestyle=":", color="#D1D5DB", linewidth=0.7, zorder=0)
        bar_specs = [
            ("recall", -w, OKABE_ITO["blue"], "", "Oracle Recall"),
            ("invalid_rate", 0.0, OKABE_ITO["vermilion"], "///", "Invalid Rate"),
            ("ece", w, OKABE_ITO["purple"], "...", "10-bin ECE"),
        ]
        for key, offset, color, hatch, label in bar_specs:
            vals = [float(v) for v in f3b[key]]
            errs = se_map[key] if se_map is not None else None
            bars = ax_b.bar(
                x + offset,
                vals,
                width=w,
                color=color,
                edgecolor="#1F2937",
                linewidth=0.7,
                yerr=errs,
                capsize=2.5 if errs else 0.0,
                error_kw={"ecolor": "#1F2937", "elinewidth": 0.9},
                label=label,
                zorder=3,
            )
            if hatch:
                for b in bars:
                    b.set_hatch(hatch)
            for idx, (bar, val) in enumerate(zip(bars, vals, strict=True)):
                pad_y = (errs[idx] if errs else 0.0) + 0.02
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + pad_y,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#1F2937",
                )
        ax_b.set_xticks(x, clean_models, rotation=0)
        ax_b.set_ylim(0.0, 0.78)
        ax_b.set_ylabel("Mean Proportion / Error" + (" (±1 SE)" if se_map else ""))
        ax_b.set_title("B. Frontier vs. Air-Gapped Calibration")
        ax_b.legend(frameon=False, loc="upper right", fontsize=7.4)

        return _save_with_manifest(
            fig,
            out_dir / "fig3_pareto_adaptation",
            {
                "figure": "fig3",
                "raw_data": _metrics_source_label(metrics),
                "transformations": [
                    "Per-(model, geometry) token sums and mean recall across 13 instances",
                    "Per-model mean recall, critic invalid rate, and 10-bin ECE across G1/G2/G3",
                ],
                "uncertainty": "Panel B error bars show +/- 1 SE across primary cells per model",
                "missing_data": "No missing groups; M3 plotted once hosted stack eval completes",
                "palette": "okabe_ito_on_white+hatching+shape_redundancy",
                "x_axis_mode": "k_tokens" if use_tokens else "usd_cost",
                "alt_text": "Two-panel figure showing compute-vs-recall Pareto frontier across "
                "M1/M2 and G1/G2/G3 with shape-coded geometries and color-coded models (Panel A), "
                "and hatched grouped bars with +/- 1 SE error bars comparing recall, critic "
                "invalid rate, and 10-bin ECE between M1 and M2 (Panel B).",
            },
        )


def _tex_escape(val: object) -> str:
    s = str(val)
    for old, new in (("\\", "\\textbackslash{}"), ("%", "\\%"), ("_", "\\_"), ("&", "\\&")):
        s = s.replace(old, new)
    return s.replace(">=", "$\\ge$").replace("<=", "$\\le$")


def _humanize_regime_key(key: str) -> tuple[str, str, bool]:
    inst, _, mrole = key.partition(":")
    is_named = inst == "facility_a_named"
    inst_map = {
        "cisa_aa26-204a": r"\texttt{AA26-204A}",
        "cisa_aa26-281a": r"\texttt{AA26-281A}",
        "facility_a_disguised": r"\texttt{SL5-Disg}",
        "facility_a_named": r"\texttt{SL5-Named}*",
    }
    if inst in inst_map:
        inst_lbl = inst_map[inst]
    elif inst.startswith("facility_b_"):
        num = inst.removeprefix("facility_b_")
        inst_lbl = rf"\texttt{{RAND-SL3 B{num}}}"
    else:
        inst_lbl = _tex_escape(inst)
    if "M1" in mrole:
        mod_lbl = r"$M_1$"
    elif "M2" in mrole:
        mod_lbl = r"$M_2$"
    else:
        mod_lbl = _tex_escape(mrole)
    return inst_lbl, mod_lbl, is_named


def _write_regime_table(metrics: dict[str, Any], out_dir: Path) -> None:
    regimes = (metrics.get("diagnostics_10of10") or {}).get("regime_decomposition") or {}
    md_lines = [
        "| Cell (`Instance:Model`) | $S_{\\text{true}}$ | $\\mathcal{R}_I$ (`G1`) | "
        "$\\mathcal{R}_{II}$ (`G2`-only) | $\\mathcal{R}_{IIIa}$ (`G3`-only) | "
        "$\\mathcal{R}_{IIIb}$ (Cross/Adapt) | Blind |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Instance & Model & $S_{\\text{true}}$ & Head ($\\mathcal{R}_I$) & "
        "Tail ($\\mathcal{R}_{II}$) & Angle ($\\mathcal{R}_{IIIa}$) & "
        "Cross ($\\mathcal{R}_{IIIb}^{\\text{rec}}$) & Blind \\\\",
        "\\midrule",
    ]
    for key, r in sorted(regimes.items()):
        disp_key = f"{key} [A4 control]" if key.startswith("facility_a_named:") else key
        inst_lbl, mod_lbl, is_named = _humanize_regime_key(key)
        r2_txt = "---" if is_named else str(r["R2_ec_probe_only_count"])
        r3a_txt = "---" if is_named else str(r["R3a_lens_only_count"])
        md_lines.append(
            f"| {disp_key} | {r['s_true']} | {r['R1_iid_count']} | {r['R2_ec_probe_only_count']} | "
            f"{r['R3a_lens_only_count']} | {r['R3b_cross_or_adapted_only_count']} | "
            f"{r['R3b_universal_blind_spot_count']} |"
        )
        tex_lines.append(
            f"{inst_lbl} & {mod_lbl} & {r['s_true']} & {r['R1_iid_count']} & "
            f"{r2_txt} & {r3a_txt} & "
            f"{r['R3b_cross_or_adapted_only_count']} & "
            f"{r['R3b_universal_blind_spot_count']} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (out_dir / "table3_regimes.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "table3_regimes.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def _format_mcnemar_macros(metrics: dict[str, Any]) -> list[str]:
    mh = metrics.get("mcnemar_holm") or {}
    g2 = mh.get("G2_vs_G1") or {}
    g3 = mh.get("G3_vs_G1") or {}
    p2 = f"{float(g2['p_holm']):.4f}" if "p_holm" in g2 else "PENDING"
    p3 = f"{float(g3['p_holm']):.4f}" if "p_holm" in g3 else "PENDING"
    d2 = f"{int(g2.get('n_a_only', 0))} vs.\\ {int(g2.get('n_b_only', 0))}" if g2 else "PENDING"
    d3 = f"{int(g3.get('n_a_only', 0))} vs.\\ {int(g3.get('n_b_only', 0))}" if g3 else "PENDING"
    return [
        f"\\newcommand{{\\MetricMcNemarGTwoP}}{{{p2}}}",
        f"\\newcommand{{\\MetricMcNemarGThreeP}}{{{p3}}}",
        f"\\newcommand{{\\MetricMcNemarGTwoDiscord}}{{{d2}}}",
        f"\\newcommand{{\\MetricMcNemarGThreeDiscord}}{{{d3}}}",
    ]


def _write_latex_tables_and_macros(metrics: dict[str, Any], out_dir: Path) -> None:
    t1_tex = [
        "\\begin{tabular}{llrrrcrr}",
        "\\toprule",
        "Model & Geometry & Recall & Invalid & Chao2 & Falsified? & Tokens & Cost (\\$) \\\\",
        "\\midrule",
    ]
    for r in metrics["table1_main"]:
        tok_k = f"{int(r.get('total_tokens', 0)) / 1000.0:.1f}k"
        t1_tex.append(
            f"{_tex_escape(r['model'])} & {_tex_escape(r['geometry'])} & {r['recall']:.3f} & "
            f"{r['invalid_rate']:.3f} & {r['chao2']:.1f} & {_tex_escape(r['falsified'])} & "
            f"{tok_k} & {r['cost_usd']:.2f} \\\\"
        )
    t1_tex.extend(["\\bottomrule", "\\end{tabular}"])
    (out_dir / "table1_main.tex").write_text("\n".join(t1_tex) + "\n", encoding="utf-8")

    t2_tex = [
        "\\begin{tabular}{lrll}",
        "\\toprule",
        "Audit / Control Metric & Measured Value & Gate & Status \\\\",
        "\\midrule",
    ]
    for r in metrics["table2_controls"]:
        t2_tex.append(
            f"{_tex_escape(r['metric'])} & {_tex_escape(r['value'])} & "
            f"{_tex_escape(r['threshold'])} & {_tex_escape(r['status'])} \\\\"
        )
    t2_tex.extend(["\\bottomrule", "\\end{tabular}"])
    (out_dir / "table2_controls.tex").write_text("\n".join(t2_tex) + "\n", encoding="utf-8")

    _write_regime_table(metrics, out_dir)

    dj_k = metrics.get("dual_judge_kappa")
    dj_f = metrics.get("dual_judge_fleiss_kappa")
    dj_a = metrics.get("dual_judge_exact_agreement")
    aud = metrics.get("audit") or {}
    k_str = f"{dj_k:.3f}" if dj_k is not None else "PENDING"
    f_str = f"{dj_f:.3f}" if dj_f is not None else "PENDING"
    a_str = f"{dj_a * 100:.1f}\\%" if dj_a is not None else "PENDING"
    pi_str = f"{float(aud.get('pi_hat', 0.0)) * 100:.1f}\\%" if aud.get("available") else "PENDING"
    lcl_str = f"{float(aud.get('pi_lcl', 0.0)) * 100:.1f}\\%" if aud.get("available") else "PENDING"
    macros = [
        "% Auto-generated from metrics.json — DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\MetricCellCount}}{{{int(metrics.get('cell_count', 0))}}}",
        f"\\newcommand{{\\MetricDualJudgeKappa}}{{{k_str}}}",
        f"\\newcommand{{\\MetricDualJudgeFleiss}}{{{f_str}}}",
        f"\\newcommand{{\\MetricDualJudgeAgreePct}}{{{a_str}}}",
        f"\\newcommand{{\\MetricAuditPiHatPct}}{{{pi_str}}}",
        f"\\newcommand{{\\MetricAuditPiLCLPct}}{{{lcl_str}}}",
        *_format_mcnemar_macros(metrics),
    ]
    (out_dir / "paper_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def export_tables_markdown_and_latex(metrics: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Export canonical Tables 1-3 (Markdown + LaTeX) & `paper_macros.tex` from `metrics.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t1_rows = metrics["table1_main"]
    t1_md_lines = [
        "| Model | Geometry | Oracle Recall | Invalid Rate | Chao2 | Falsified? | Cost (USD) |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for r in t1_rows:
        t1_md_lines.append(
            f"| {r['model']} | {r['geometry']} | {r['recall']:.3f} | {r['invalid_rate']:.3f} | "
            f"{r['chao2']:.1f} | {r['falsified']} | ${r['cost_usd']:.2f} |"
        )
    t1_path = out_dir / "table1_main.md"
    t1_path.write_text("\n".join(t1_md_lines) + "\n", encoding="utf-8")

    t2 = metrics["table2_controls"]
    t2_md_lines = [
        "| Audit / Control Metric | Measured Value | Gate / Threshold | Status |",
        "|---|---:|---|---|",
    ]
    for r in t2:
        t2_md_lines.append(f"| {r['metric']} | {r['value']} | {r['threshold']} | {r['status']} |")
    t2_path = out_dir / "table2_controls.md"
    t2_path.write_text("\n".join(t2_md_lines) + "\n", encoding="utf-8")
    _write_latex_tables_and_macros(metrics, out_dir)
    return t1_path, t2_path
