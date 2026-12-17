"""Draw docs/figures/*.png from docs/results.json."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mxqat.plots import ALL_FIGURES  # noqa: E402

results = json.loads((ROOT / "docs" / "results.json").read_text())
out = ROOT / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)
for name, make in ALL_FIGURES.items():
    make(results).savefig(out / f"{name}.png")
    print("wrote", out / f"{name}.png")
