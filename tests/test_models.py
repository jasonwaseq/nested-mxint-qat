from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mxqat import MXConv2d, NoisyConv2d, build_model, load_checkpoint, set_mode
from mxqat.mx import fake_quantize, ste_quantize
from mxqat.train import TrainConfig, evaluate, fit, train_step

CKPT = Path(__file__).resolve().parent.parent / "checkpoints"


def test_ste_passes_gradient_through():
    w = torch.randn(4, 3, 3, 3, requires_grad=True)
    out = ste_quantize(w, "mx4")
    out.backward(torch.ones_like(out))
    assert torch.equal(w.grad, torch.ones_like(w))
    assert not torch.equal(out.detach(), w.detach())


def test_mxconv_matches_conv_with_quantized_weights():
    torch.manual_seed(0)
    plain = nn.Conv2d(8, 16, 3, padding=1, bias=False)
    q = MXConv2d(8, 16, 3, padding=1, bias=False, mode="mx8")
    q.load_state_dict(plain.state_dict())            # same parameter names
    x = torch.randn(2, 8, 6, 6)
    ref = nn.functional.conv2d(x, fake_quantize(plain.weight, "mx8"), padding=1)
    assert torch.allclose(q(x), ref)
    q.eval()                                         # quantization stays on in eval
    assert torch.allclose(q(x), ref)


def test_noisy_conv_is_noisy_in_eval_and_exact_at_zero_std():
    torch.manual_seed(0)
    conv = NoisyConv2d(3, 4, 3, padding=1, noise_std=0.1).eval()
    x = torch.randn(1, 3, 8, 8)
    assert not torch.allclose(conv(x), conv(x))
    conv.noise_std = 0.0
    ref = nn.functional.conv2d(x, conv.weight, conv.bias, padding=1)
    assert torch.allclose(conv(x), ref)


@pytest.mark.parametrize("name,kwargs", [("resnet8", {}), ("smallcnn", {}),
                                         ("smallcnn", {"downsample": "stride"})])
def test_models_forward(name, kwargs):
    model = build_model(name, quantized=True, **kwargs)
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)


def test_smallcnn_pool_and_stride_have_same_shapes():
    a, b = build_model("smallcnn"), build_model("smallcnn", downsample="stride")
    assert [p.shape for p in a.parameters()] == [p.shape for p in b.parameters()]


def test_set_mode_with_per_layer_override():
    model = build_model("resnet8", quantized=True)
    set_mode(model, "mx8", layers={"layer3.0.conv2": "mx8to4"})
    modes = {n: m.mode for n, m in model.named_modules() if isinstance(m, MXConv2d)}
    assert len(modes) == 9
    assert modes.pop("layer3.0.conv2") == "mx8to4"
    assert set(modes.values()) == {"mx8"}


@pytest.mark.parametrize("ckpt", sorted(CKPT.glob("*.pth")), ids=lambda p: p.stem)
def test_shipped_checkpoints_load(ckpt):
    model = load_checkpoint(build_model("resnet8", quantized=True), ckpt)
    assert model(torch.randn(1, 3, 32, 32)).isfinite().all()


def test_nested_training_step_updates_weights():
    torch.manual_seed(0)
    model = build_model("resnet8", quantized=True)
    x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 100, (8,))
    loss = train_step(model, x, y, TrainConfig(objective="nested", lam=0.5))
    assert loss > 0
    assert all(p.grad is not None for n, p in model.named_parameters() if "conv" in n)


def test_fit_runs_end_to_end_on_tiny_data():
    torch.manual_seed(0)
    data = [(torch.randn(4, 3, 32, 32), torch.randint(0, 100, (4,))) for _ in range(2)]
    model = build_model("resnet8", quantized=True)
    hist = fit(model, data, data, TrainConfig(objective="nested", epochs=1))
    assert {"acc_mx8", "acc_mx8to4"} <= set(hist.epochs[0])
    assert 0 <= evaluate(model, data, mode="mx4") <= 100
