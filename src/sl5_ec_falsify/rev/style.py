"""One fixed colour and marker per arm and per benchmark family, for every figure.

Colours are sampled from viridis (arms) and cividis (families): colour-blind safe, no
"hero" colour, and markers differ so the encoding survives greyscale printing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
FIG_WIDTH_IN = 7.04
_V = matplotlib.colormaps["viridis"]
_C = matplotlib.colormaps["cividis"]

ARM_STYLE: dict[str, dict[str, Any]] = {
    "Repeat": {"color": _V(0.02), "marker": "o", "label": "Repeat"},
    "Repeat_fresh": {"color": _V(0.08), "marker": "o", "label": "Fresh Repeat"},
    "Repeat_tok": {"color": _V(0.16), "marker": "X", "label": "Repeat (token-matched)"},
    "Repeat_hot": {"color": _V(0.10), "marker": "P", "label": "Repeat-hot"},
    "Repeat_VS": {"color": _V(0.22), "marker": "*", "label": "Repeat-VS"},
    "Probe": {"color": _V(0.36), "marker": "s", "label": "Probe"},
    "Lenses": {"color": _V(0.56), "marker": "D", "label": "Lenses-original"},
    "Lenses_neutral": {"color": _V(0.74), "marker": "^", "label": "Lenses-neutral"},
    "Adaptive": {"color": _V(0.90), "marker": "v", "label": "Adaptive"},
}
FAMILY_STYLE: dict[str, dict[str, Any]] = {
    "CISA": {"color": _C(0.05), "marker": "o", "label": "CISA"},
    "SL5-Disg": {"color": _C(0.50), "marker": "s", "label": "SL5-Disg"},
    "RAND-SL3": {"color": _C(0.92), "marker": "^", "label": "RAND-SL3"},
}
MONITOR_STYLE: dict[str, dict[str, Any]] = {
    "same_model": {"color": _C(0.05), "marker": "o", "label": "Same model (idealised)"},
    "cross_naive": {"color": _C(0.50), "marker": "s", "label": "Cross-family, uncalibrated"},
    "cross_calib": {"color": _C(0.92), "marker": "^", "label": "Cross-family, calibrated"},
}


def apply_style() -> None:
    font_dir = ROOT / "research" / "paper_scaffold" / "fonts"
    family = "DejaVu Serif"
    for f in sorted(font_dir.glob("OldStandard-*.ttf")) if font_dir.exists() else []:
        font_manager.fontManager.addfont(str(f))
        family = "Old Standard TT"
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.0,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "mathtext.fontset": "stix",
        }
    )


def save(fig: Any, out_dir: Path, name: str, provenance: dict[str, Any]) -> Path:
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    (out_dir / f"{name}.provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )
    plt.close(fig)
    return pdf
