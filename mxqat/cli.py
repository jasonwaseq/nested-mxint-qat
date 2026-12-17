"""Command line: ``python -m mxqat {train,eval,analyze} ...``"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .mx import CONVERSIONS, MODES
from .models import MODELS, build_model, load_checkpoint
from .train import OBJECTIVES, TrainConfig, evaluate, fit


def _device(name: str | None) -> str:
    return name or ("cuda" if torch.cuda.is_available() else "cpu")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=MODELS, default="resnet8")
    p.add_argument("--data", default="./data", help="CIFAR-100 root (downloaded if missing)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mxqat", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train or fine-tune with an FP / QAT / nested objective")
    _common(t)
    t.add_argument("--objective", choices=OBJECTIVES, default="nested")
    t.add_argument("--init", help="checkpoint to start from (e.g. a float model)")
    t.add_argument("--out", required=True, help="where to save the final weights")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--lr", type=float, default=0.01)
    t.add_argument("--weight-decay", type=float, default=5e-4)
    t.add_argument("--lam", type=float, default=1.0, help="weight of the MXINT4 loss")
    t.add_argument("--rule", choices=CONVERSIONS, default="round")
    t.add_argument("--noise-std", type=float, default=0.0,
                   help="train with Gaussian noise on every conv input (fp objective)")
    t.add_argument("--downsample", choices=("pool", "stride"), default="pool",
                   help="smallcnn only")
    t.add_argument("--val-size", type=int, default=0,
                   help="hold out this many training images and report on them, not test")

    e = sub.add_parser("eval", help="test accuracy of a checkpoint in one or more formats")
    _common(e)
    e.add_argument("checkpoint")
    e.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    e.add_argument("--rule", choices=CONVERSIONS, default="round")
    e.add_argument("--noise-std", type=float, default=0.0)
    e.add_argument("--downsample", choices=("pool", "stride"), default="pool")
    e.add_argument("--json", action="store_true")

    a = sub.add_parser("analyze", help="conversion-rule ablation and per-layer sensitivity")
    _common(a)
    a.add_argument("checkpoint")
    a.add_argument("--out", help="write results as JSON")
    return ap


def _model(args, quantized: bool):
    kwargs = {"downsample": args.downsample} if args.model == "smallcnn" else {}
    return build_model(args.model, quantized=quantized and not args.noise_std,
                       noise_std=getattr(args, "noise_std", 0.0), **kwargs)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    device = _device(args.device)
    from .data import cifar100

    if args.cmd == "train":
        train, val, test = cifar100(args.data, args.batch_size, args.workers, args.val_size,
                                    args.seed)
        model = _model(args, quantized=args.objective != "fp")
        if args.init:
            load_checkpoint(model, args.init)
        cfg = TrainConfig(objective=args.objective, epochs=args.epochs, lr=args.lr,
                          weight_decay=args.weight_decay, lam=args.lam, rule=args.rule)
        fit(model, train, val or test, cfg, device)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.out)
        print(f"saved {args.out}")
        return 0

    _, _, test = cifar100(args.data, args.batch_size, args.workers)
    if args.cmd == "eval":
        args.downsample = getattr(args, "downsample", "pool")
        model = load_checkpoint(_model(args, quantized=True), args.checkpoint).to(device)
        modes = args.modes if not args.noise_std else ["fp"]
        res = {m: evaluate(model, test, device, m, args.rule) for m in modes}
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            for m, acc in res.items():
                print(f"{m:>7}: {acc:.3f}%")
        return 0

    from .analysis import conversion_ablation, layer_sensitivity, weight_error
    args.noise_std, args.downsample = 0.0, "pool"
    model = load_checkpoint(_model(args, quantized=True), args.checkpoint).to(device)
    res = {
        "weight_rel_rms": {m: weight_error(model, m) for m in ("mx8", "mx4", "mx8to4")},
        "conversion_rules": conversion_ablation(model, test, device),
        "layer_sensitivity": layer_sensitivity(model, test, device),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return 0
