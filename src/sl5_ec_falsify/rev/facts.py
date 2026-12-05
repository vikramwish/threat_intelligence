"""Registered facts: every paper number is declared once with its key, macro and source."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_MACRO_RE = re.compile(r"^[A-Za-z]+$")


@dataclass
class Facts:
    """Collects `{key, latex_macro, value, formatted, n, ci}` rows for `results/registry.json`."""

    source_file: str
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(
        self,
        key: str,
        macro: str,
        value: Any,
        formatted: str,
        *,
        n: int | None = None,
        ci: list[float] | None = None,
    ) -> None:
        if not _MACRO_RE.match(macro):
            raise ValueError(f"LaTeX macro names must be letters only: {macro!r}")
        if key in self.rows or any(r["latex_macro"] == macro for r in self.rows.values()):
            raise ValueError(f"Duplicate fact key/macro: {key} / {macro}")
        self.rows[key] = {
            "key": key,
            "latex_macro": macro,
            "value": value,
            "formatted": formatted,
            "ci": ci,
            "n": n,
            "source_file": self.source_file,
        }

    def pct(self, key: str, macro: str, frac: float, *, d: int = 1, **kw: Any) -> None:
        self.add(key, macro, round(float(frac), 6), f"{100.0 * frac:.{d}f}\\%", **kw)

    def pp(self, key: str, macro: str, frac: float, *, d: int = 1, **kw: Any) -> None:
        self.add(key, macro, round(float(frac), 6), f"{100.0 * frac:+.{d}f}~pp", **kw)

    def upp(self, key: str, macro: str, frac: float, *, d: int = 1, **kw: Any) -> None:
        """Unsigned percentage points (spreads, standard deviations)."""
        self.add(key, macro, round(float(frac), 6), f"{100.0 * frac:.{d}f}~pp", **kw)

    def pp_ci(self, key: str, macro: str, lo: float, hi: float, *, d: int = 1) -> None:
        self.add(
            key,
            macro,
            [round(float(lo), 6), round(float(hi), 6)],
            f"[{100.0 * lo:+.{d}f}, {100.0 * hi:+.{d}f}]~pp",
        )

    def pct_ci(self, key: str, macro: str, lo: float, hi: float, *, d: int = 1) -> None:
        self.add(
            key,
            macro,
            [round(float(lo), 6), round(float(hi), 6)],
            f"[{100.0 * lo:.{d}f}\\%, {100.0 * hi:.{d}f}\\%]",
        )

    def num(self, key: str, macro: str, val: float, *, d: int = 0, **kw: Any) -> None:
        self.add(key, macro, val, f"{val:.{d}f}" if d else f"{int(round(val))}", **kw)

    def pval(self, key: str, macro: str, p: float) -> None:
        self.add(key, macro, round(float(p), 6), "<0.001" if p < 0.001 else f"{p:.3f}")

    def frac(self, key: str, macro: str, k: int, n: int) -> None:
        self.add(key, macro, [int(k), int(n)], f"{int(k)}/{int(n)}", n=int(n))

    def text(self, key: str, macro: str, s: str) -> None:
        self.add(key, macro, s, s)
