"""Figures built from docs/results.json (see scripts/run_experiments.py)."""
from __future__ import annotations

import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})

NAMES = {"float": "Float model\n(PTQ)", "qat_mx8": "QAT\nMXINT8 only",
         "qat_mx4": "QAT\nMXINT4 only", "nested": "Nested QAT\n(this repo)"}


def _bars(ax, groups, series, width=0.26):
    for k, (label, vals, color) in enumerate(series):
        xs = [i + (k - (len(series) - 1) / 2) * width for i in range(len(groups))]
        ax.bar(xs, vals, width=width - 0.03, color=color, label=label)
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 2 if v >= 0 else -2),
                        textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=7, color=TEXT)
    ax.set_xticks(range(len(groups)), labels=groups)
    ax.grid(axis="x", visible=False)


def cross_precision(results: dict):
    acc = results["accuracy"]
    names = [n for n in NAMES if n in acc]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _bars(ax, [NAMES[n] for n in names], [
        ("MXINT8", [acc[n]["mx8"] for n in names], SERIES[0]),
        ("MXINT4, quantized from float", [acc[n]["mx4"] for n in names], SERIES[1]),
        ("MXINT4, derived from the MXINT8 codes", [acc[n]["mx8to4"] for n in names], SERIES[2]),
    ])
    if "float" in acc:
        ax.axhline(acc["float"]["fp"], color=MUTED, lw=1, ls="--")
        ax.annotate(f"float {acc['float']['fp']:.1f}", (len(names) - 0.55, acc["float"]["fp"]),
                    xytext=(0, 3), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set(ylabel="CIFAR-100 top-1 (%)", ylim=(0, 72),
           title="Each checkpoint evaluated in every format")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, fontsize=8)
    return fig


def conversion_rules(results: dict):
    rules = results["conversion_rules"]
    names = [n for n in ("qat_mx8", "nested") if n in rules]
    keys = list(rules[names[0]])
    labels = {"round": "round\n(ties even)", "round_half_up": "(q+8)>>4", "round_half_away":
              "round\n(half away)", "floor": "q>>4\n(floor)", "toward_zero": "truncate\n(to zero)"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _bars(ax, [labels.get(k, k) for k in keys], [
        (NAMES[n].replace("\n", " "), [rules[n][k] for k in keys], SERIES[i])
        for i, n in enumerate(names)], width=0.38)
    ax.set(ylabel="Derived MXINT4 top-1 (%)", ylim=(0, 65),
           title="MXINT8 → MXINT4 conversion rule")
    ax.legend(loc="upper right", fontsize=8)
    return fig


def layer_sensitivity(results: dict):
    sens = results["layer_sensitivity"]
    names = [n for n in ("qat_mx8", "nested") if n in sens]
    layers = [k for k in sens[names[0]] if not k.startswith("(")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _bars(ax, [l.replace(".0.", ".").replace("shortcut.0", "short") for l in layers], [
        (NAMES[n].replace("\n", " "),
         [sens[n]["(none)"] - sens[n][l] for l in layers], SERIES[i])
        for i, n in enumerate(names)], width=0.38)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(min(ax.get_ylim()[0], -2.5), ax.get_ylim()[1] * 1.15)
    ax.set(ylabel="Accuracy drop (pts)",
           title="Accuracy drop when one layer runs at derived MXINT4")
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.legend(loc="upper right", fontsize=8)
    return fig


ALL_FIGURES = {"cross_precision": cross_precision, "conversion_rules": conversion_rules,
               "layer_sensitivity": layer_sensitivity}
