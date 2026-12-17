"""Evaluate every shipped checkpoint in every format, plus the analyses.

    python scripts/run_experiments.py [--float-baseline path/to/float_resnet8.pth]

Writes docs/results.json; scripts/make_figures.py turns it into plots.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mxqat import build_model, load_checkpoint  # noqa: E402
from mxqat.analysis import conversion_ablation, layer_sensitivity, weight_error  # noqa: E402
from mxqat.data import cifar100  # noqa: E402
from mxqat.mx import MODES  # noqa: E402
from mxqat.train import evaluate  # noqa: E402

CHECKPOINTS = {
    "qat_mx8": ROOT / "checkpoints" / "resnet8_qat_mx8.pth",
    "qat_mx4": ROOT / "checkpoints" / "resnet8_qat_mx4.pth",
    "nested": ROOT / "checkpoints" / "resnet8_nested_mx8_mx4.pth",
}

ap = argparse.ArgumentParser()
ap.add_argument("--float-baseline", help="float ResNet-8 the QAT runs started from")
ap.add_argument("--data", default=str(ROOT / "data"))
ap.add_argument("--workers", type=int, default=0)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
_, _, test = cifar100(args.data, 256, args.workers)
ckpts = dict(CHECKPOINTS)
if args.float_baseline:
    ckpts = {"float": Path(args.float_baseline), **ckpts}

results = {"accuracy": {}, "weight_rel_rms": {}, "conversion_rules": {}, "layer_sensitivity": {}}
for name, path in ckpts.items():
    model = load_checkpoint(build_model("resnet8", quantized=True), path).to(device)
    results["accuracy"][name] = {m: evaluate(model, test, device, m) for m in MODES}
    results["weight_rel_rms"][name] = {m: weight_error(model, m) for m in ("mx8", "mx4", "mx8to4")}
    if name in ("qat_mx8", "nested"):
        results["conversion_rules"][name] = conversion_ablation(model, test, device)
        results["layer_sensitivity"][name] = layer_sensitivity(model, test, device)
    print(name, results["accuracy"][name], flush=True)

out = ROOT / "docs" / "results.json"
out.write_text(json.dumps(results, indent=2))
print("wrote", out)
