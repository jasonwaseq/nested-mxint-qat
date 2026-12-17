import pytest
import torch

from mxqat.mx import (CONVERSIONS, MXINT4, MXINT8, decode, encode, fake_quantize,
                      mx8_to_mx4_codes, shared_exponent, to_blocks)


def test_shared_exponent_hand_cases():
    blocks = torch.zeros(4, 32)
    blocks[0, :2] = torch.tensor([1.0, 0.5])     # max 1.0   -> e = 0
    blocks[1, 0] = 0.99                          # max 0.99  -> e = -1
    blocks[2, 5] = -3.0                          # max |-3|  -> e = 1
    # row 3 all zero                             -> e = 0
    assert shared_exponent(blocks).flatten().tolist() == [0, -1, 1, 0]


def test_hand_quantized_block():
    w = torch.zeros(1, 32)
    w[0, :4] = torch.tensor([1.0, -0.3, 0.5, 0.0078125])
    # X = 1. MXINT8: q = round(w * 64)   -> 64, -19 (19.2), 32, 0 (0.5 ties to even)
    q8, e = encode(w, MXINT8)
    assert e.item() == 0
    assert q8[0, 0, :4].tolist() == [64, -19, 32, 0]
    # MXINT4 straight from float: round(w * 4) -> 4, -1 (1.2), 2, 0
    q4, _ = encode(w, MXINT4)
    assert q4[0, 0, :4].tolist() == [4, -1, 2, 0]
    # derived: q8 / 16 -> 4, -1.1875, 2, 0 -> 4, -1, 2, 0
    assert mx8_to_mx4_codes(q8)[0, 0, :4].tolist() == [4, -1, 2, 0]


@pytest.mark.parametrize("fmt", [MXINT8, MXINT4])
def test_codes_in_range_and_error_bound(fmt):
    torch.manual_seed(0)
    w = torch.randn(8, 16, 3, 3) * torch.logspace(-3, 1, 8).view(8, 1, 1, 1)
    q, e = encode(w, fmt)
    assert q.abs().max() <= fmt.qmax
    assert torch.equal(q, q.round())
    blocks, _ = to_blocks(w)
    err, _ = to_blocks(decode(q, e, fmt, w.shape) - w)
    step = torch.exp2(e.float()) / fmt.scale
    # half a step from rounding, up to one step where the top code clips
    assert (err.abs() <= step + 1e-12).all()
    assert (err.abs() <= step / 2 + 1e-12).float().mean() > 0.95


def test_blocks_do_not_cross_channels_and_padding_is_removed():
    torch.manual_seed(0)
    w = torch.randn(3, 5, 3, 3)           # 45 elements per row: one full + one padded block
    out = fake_quantize(w, "mx8")
    assert out.shape == w.shape
    w2 = w.clone()
    w2[1] *= 1000                         # rescaling one channel must not move another
    out2 = fake_quantize(w2, "mx8")
    assert torch.equal(out[0], out2[0]) and torch.equal(out[2], out2[2])


def test_quantization_is_idempotent():
    w = torch.randn(4, 8, 3, 3)
    for mode in ("mx8", "mx4"):
        once = fake_quantize(w, mode)
        assert torch.equal(fake_quantize(once, mode), once)


def test_derived_mx4_uses_only_mx8_codes():
    torch.manual_seed(1)
    w = torch.randn(6, 7, 3, 3)
    q8, e = encode(w, MXINT8)
    expected = decode(mx8_to_mx4_codes(q8, "floor"), e, MXINT4, w.shape)
    assert torch.equal(fake_quantize(w, "mx8to4", "floor"), expected)
    # any float weights that share the MXINT8 encoding share the derived MXINT4 view
    w_mx8 = fake_quantize(w, "mx8")
    assert torch.equal(fake_quantize(w_mx8, "mx8to4"), fake_quantize(w, "mx8to4"))


def test_conversion_rules():
    q8 = torch.tensor([-127., -24., -8., -1., 0., 7., 8., 24., 40., 127.])
    expect = {
        "round":           [-7, -2, -0, -0, 0, 0, 0, 2, 2, 7],
        "round_half_up":   [-7, -1, 0, 0, 0, 0, 1, 2, 3, 7],
        "round_half_away": [-7, -2, -1, 0, 0, 0, 1, 2, 3, 7],
        "floor":           [-7, -2, -1, -1, 0, 0, 0, 1, 2, 7],
        "toward_zero":     [-7, -1, 0, 0, 0, 0, 0, 1, 2, 7],
    }
    assert set(expect) == set(CONVERSIONS)
    for rule, want in expect.items():
        assert mx8_to_mx4_codes(q8, rule).tolist() == want, rule
    with pytest.raises(ValueError):
        mx8_to_mx4_codes(q8, "nope")
