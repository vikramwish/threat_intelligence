"""Regenerate Figure 1 with the panel-B legend outside the plotting area.

Uses the frozen plotting implementation but overrides only legend placement; values are read
from results/summary/rev_dev.json. This is a presentational post-processing step.
"""

import inspect
import json
from pathlib import Path

from sl5_ec_falsify.rev import figures

src = inspect.getsource(figures.fig_detection_and_chao2)
old = 'ax_b.legend(handles=handles, frameon=False, ncol=2, loc="upper left")'
new = (
    'ax_b.legend(handles=handles, frameon=False, ncol=3, loc="lower left", '
    "bbox_to_anchor=(0.0, 1.01), borderaxespad=0.0)"
)
assert old in src
src = src.replace(old, new)
ns = dict(figures.__dict__)
exec(src, ns)
out = json.loads(Path("results/summary/rev_dev.json").read_text())
path = ns["fig_detection_and_chao2"](
    out["never_detected"],
    out["chao2_cells"],
    Path("results/paper/figures"),
    name="fig_dev_detection_chao2",
)
print(path)
