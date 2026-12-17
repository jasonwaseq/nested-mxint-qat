# nested-mxint-qat

**One set of weights, two precisions.** This repo trains a CNN whose weights are stored once,
as MXINT8 microscaling codes. The same codes can also run as **MXINT4** by keeping each
block's shared scale and dropping the low 4 bits of every code. No second copy of the weights
and no re-quantization are needed. An accelerator can then switch between an accurate 8-bit
mode and a fast 4-bit mode at runtime from a single weight image.

It is built in PyTorch with fake quantization and a straight-through estimator. Results are
for ResNet-8 on CIFAR-100.

<p align="center"><img src="docs/figures/cross_precision.png" width="680"></p>

| checkpoint | MXINT8 | MXINT4 from float | MXINT4 derived from MXINT8 |
|---|---|---|---|
| float model, post-training quantization (float: 60.20) | 60.11 | 31.93 | 35.70 |
| QAT for MXINT8 only | **60.36** | 31.94 | 28.50 |
| QAT for MXINT4 only | 41.33 | **58.23** | 33.36 |
| **nested QAT (this repo)** | 56.32 | 48.82 | **57.49** |

*CIFAR-100 top-1 (%). Every checkpoint is evaluated in every format by
`scripts/run_experiments.py`.*

A model trained for one precision falls apart at the other. MXINT8-only QAT loses 32 points
when its codes are cut to 4 bits. The MXINT4-only model is *17 points worse* when given
more precision. The nested model keeps 57.5% at derived MXINT4, within 0.7 points of
dedicated MXINT4 QAT, and 56.3% at MXINT8, all from one checkpoint.

## The format

Following the OCP microscaling (MX) layout, each conv weight `[Cout, Cin, kh, kw]` is
flattened to one row per output channel and cut into blocks of 32. The tail block is
zero-padded, and blocks never span two channels. Each block shares one 8-bit power-of-two
scale `X = 2^e`, with `e = floor(log2(max|w|))`.

| format | element code `q` | value |
|---|---|---|
| MXINT8 | -127 … 127 | `X · q / 64` |
| MXINT4 | -7 … 7 | `X · q / 4` |

With the same `X`, one MXINT4 step equals 16 MXINT8 steps. The 4-bit view is therefore
`q4 = clamp(round(q8 / 16), -7, 7)`, computed from the stored 8-bit codes and the shared
scale only (`mxqat.mx.mx8_to_mx4_codes`). In hardware this is an add, a 4-bit shift and a
clamp.

## Nested quantization-aware training

The float master weights are shared. Every batch makes two forward passes:

```text
loss = CE( f(x; Q8(W)), y )  +  λ · CE( f(x; Q8→4(W)), y )
```

* `Q8` fake-quantizes `W` to MXINT8. `Q8→4` encodes to MXINT8 and then derives the MXINT4
  view, so the 4-bit pass sees exactly the codes the hardware would produce.
* Both passes use a straight-through estimator. Their gradients add up on the same float
  weights, so SGD searches for weights that work at both precisions, rather than optimizing
  one and hoping the other follows.
* λ trades the two precisions against each other (λ = 1 here).

Fine-tuning setup: start from a float ResNet-8, then 20 epochs of SGD (lr 0.01, momentum
0.9, weight decay 5e-4, cosine schedule, batch 128). The MXINT8-only and MXINT4-only
baselines use the same recipe with a single loss term.

## Findings beyond the headline

### The conversion rule is part of the model

<p align="center"><img src="docs/figures/conversion_rules.png" width="620"></p>

The 8→4 rule has to be fixed before training, and the hardware must implement exactly that
rule. The nested model was trained with round-to-nearest-even. Swapping in round-half-up
(`(q+8)>>4`, the cheapest rounding circuit) changes only the tie codes where the two rules
disagree, about 1 code in 32, yet derived-MXINT4 accuracy drops from 57.5% to 23.5%. Plain bit-slicing
(`q>>4`, floor) biases every weight downward and destroys the model (1.3%), with or without
nested training. If the target hardware needs the shift-only path, train with
`--rule round_half_up` or `--rule floor` so the network learns that rule instead.

### Nested training removes per-layer fragility

<p align="center"><img src="docs/figures/layer_sensitivity.png" width="620"></p>

Here one layer at a time runs at derived MXINT4 and the rest stay at MXINT8. For the
MXINT8-only model, the early layers are fragile: `layer1.conv1` alone costs 10.8 points, and
the stem conv costs 8.1. For the nested
model, no single layer moves accuracy by more than 1.4 points, and several layers do
slightly *better* at 4 bits. Weight-level statistics barely differ between the two models:
relative RMS error after 4-bit derivation is 0.133 vs 0.150, the share of codes that round
to zero is the same (~19%), and the codes sit no closer to the 4-bit grid. The robustness
comes from how the network as a whole tolerates the error, not from smaller error. For a
mixed-precision deployment of a conventionally trained model, the sensitivity scan says to
keep the stem and the first stage at 8 bits.

### Robustness to noisy compute (`NoisyConv2d`)

The same conv-wrapper pattern models analog or in-memory MAC arrays. `NoisyConv2d` adds
Gaussian noise (σ = 0.1) to every convolution input, in training and inference alike. On a
3-layer CNN (`SmallCNN`, conv → 2×2 max-pool → BN → ReLU):

| | top-1 |
|---|---|
| clean model, clean inference | 56.22 |
| clean model, noisy inference | 49.20 ± 0.18 |
| fine-tuned 10 epochs with noise, noisy inference | **54.62 ± 0.18** |
| same CNN, stride-2 convs instead of max-pooling (clean) | 49.64 |

*(mean ± std over 5 noisy evaluations)*

Noise-aware fine-tuning recovers about 77% of the accuracy lost to noise. Replacing pooling
with strided convolutions keeps the activation sizes but costs 6.6 points. A likely reason:
a stride-2 conv evaluates only a quarter of the positions, while conv + max-pool evaluates
all of them and keeps the strongest response, which adds some translation invariance.

## Usage

```bash
pip install -r requirements.txt            # torch, torchvision, matplotlib
pip install -e .                           # optional: `mxqat` command

# evaluate a shipped checkpoint in every format (downloads CIFAR-100 to ./data)
python -m mxqat eval checkpoints/resnet8_nested_mx8_mx4.pth

# conversion-rule ablation + per-layer sensitivity
python -m mxqat analyze checkpoints/resnet8_nested_mx8_mx4.pth --out nested.json

# train: float baseline, then nested QAT from it
python -m mxqat train --objective fp     --epochs 100 --lr 0.05 --out runs/float.pth
python -m mxqat train --objective nested --init runs/float.pth --lam 1.0 --out runs/nested.pth
python -m mxqat train --objective mx4    --init runs/float.pth --out runs/mx4.pth
python -m mxqat train --objective nested --rule round_half_up --init runs/float.pth --out runs/nested_rhu.pth

# noise-robust SmallCNN
python -m mxqat train --model smallcnn --objective fp --noise-std 0.1 --init runs/smallcnn.pth --epochs 10 --out runs/smallcnn_noisy.pth
```

Pass `--val-size 5000` to hold out part of the training set and report on it instead of the
test set.

From Python:

```python
from mxqat import build_model, load_checkpoint, set_mode, fake_quantize

model = load_checkpoint(build_model("resnet8", quantized=True),
                        "checkpoints/resnet8_nested_mx8_mx4.pth")
set_mode(model, "mx8")                                    # accurate mode
set_mode(model, "mx8to4")                                 # fast mode, same weights
set_mode(model, "mx8", layers={"conv1": "mx8to4"})        # per-layer mixed precision
```

`MXConv2d` and `NoisyConv2d` are drop-in `nn.Conv2d` subclasses with the same parameter
names, so checkpoints load into plain, quantized and noisy models alike.

`notebooks/demo.ipynb` walks through the encoding of a real layer, evaluates the nested
checkpoint live, and plots `docs/results.json`.

## Layout

```text
mxqat/
  mx.py        MX block layout, shared exponent, encode/decode, 8→4 conversion rules, STE
  layers.py    MXConv2d (fake-quantized weights), NoisyConv2d, set_mode
  models.py    ResNet-8, SmallCNN, conv-factory builder, checkpoint loading
  train.py     fp / mx8 / mx4 / nested objectives, evaluation
  analysis.py  weight error, conversion-rule ablation, per-layer sensitivity
  data.py      CIFAR-100 loaders
  cli.py       python -m mxqat {train,eval,analyze}
checkpoints/   ResNet-8: QAT-MXINT8, QAT-MXINT4, nested (≈350 KB each)
scripts/       run_experiments.py → docs/results.json → make_figures.py
tests/         hand-worked encodings, error bounds, STE, layers, training smoke tests
```

The float ResNet-8 that the QAT runs started from is not included. `python -m mxqat train
--objective fp` produces one, and `scripts/run_experiments.py --float-baseline <path>` adds it
to the comparison.

## Tests

```bash
pip install pytest && pytest -q        # CPU only, no dataset needed
```

The tests cover:

* hand-computed exponents and codes for a known block
* error bounds per format, and that blocks never cross channels
* idempotence, and that the 4-bit view depends only on the 8-bit codes
* every conversion rule on edge values, including ties and negative ties
* the straight-through gradient
* `nn.Conv2d` state-dict compatibility
* model shapes, shipped checkpoints, and one nested training step

## License

MIT
