import importlib.util
from pathlib import Path

import pytest
import torch

# Test the load-time format without loading a CUDA extension.
spec = importlib.util.spec_from_file_location(
    "int4_weights", Path(__file__).parents[2] / "deep_gemm/mega/int4.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def pack(q):
    return ((q[..., 0::2] & 15) | ((q[..., 1::2] & 15) << 4)).to(torch.int8)


def untile(w, l1):
    e, nb, kb, _ = w.shape
    b = w.view(e, nb, kb, 4, 256, 16).permute(0, 1, 4, 2, 3, 5).contiguous()
    b = b.view(e, nb * 256, kb * 4, 16)
    # Independently decode MAD codes to signed values, then restore the
    # original nibble order before undoing the K32 byte permutation.
    src = b.contiguous().view(torch.uint8).reshape(e, nb * 256, -1, 4)
    codes = torch.cat((src & 15, src >> 4), dim=-1).to(torch.int32)
    q = torch.where(codes < 8, codes, 7 - codes)
    b = ((q[..., ::2] & 15) | ((q[..., 1::2] & 15) << 4)).to(torch.int8).reshape_as(b)
    inv = torch.tensor(
        [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15], device=w.device
    )
    b = b[..., inv].reshape(e, nb * 256, kb * 64)
    if l1:
        b = (
            b.view(e, nb * 256 // 16, 2, 8, kb * 64)
            .permute(0, 2, 1, 3, 4)
            .reshape_as(b)
        )
    return b


@pytest.mark.parametrize("packing", ["signed", "compressed-tensors"])
def test_roundtrip_all_codes_and_scales(packing):
    e, h, i = 2, 512, 512
    torch.manual_seed(1024)
    raw = []
    for n, k in ((2 * i, h), (h, i)):
        q = torch.randint(-8, 8, (e, n, k), dtype=torch.int8)
        q[0, 0, :16] = torch.arange(-8, 8, dtype=torch.int8)
        w = pack(q)
        sf = (
            torch.arange(e * n * (k // 128), dtype=torch.float32).reshape(
                e, n, k // 128
            )
            / 100
            + 0.01
        )
        raw.append((w, sf))
    inputs = [
        (
            (
                w
                if packing == "signed"
                else (w.view(torch.uint8) ^ 0x88).view(torch.int32)
            ),
            sf,
        )
        for w, sf in raw
    ]
    transformed = module.transform_weights_for_fp8_int4_mega_moe_sm90(
        *inputs, packing=packing
    )
    for index, ((w, sf), (tw, tsf)) in enumerate(zip(raw, transformed)):
        assert torch.equal(untile(tw, index == 0), w)
        restored = tsf.transpose(1, 2).contiguous() / 512.0
        if index == 0:
            restored = (
                restored.view(e, i // 8, 2, 8, h // 128)
                .permute(0, 2, 1, 3, 4)
                .reshape_as(sf)
            )
        assert torch.equal(restored, sf)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_scale_rejected(bad):
    w1, w2 = torch.zeros((1, 1024, 256), dtype=torch.int8), torch.zeros(
        (1, 512, 256), dtype=torch.int8
    )
    s1, s2 = torch.ones((1, 1024, 4)), torch.ones((1, 512, 4))
    s1[0, 0, 0] = bad
    with pytest.raises(ValueError, match="finite and nonnegative"):
        module.transform_weights_for_fp8_int4_mega_moe_sm90(
            (w1, s1), (w2, s2), packing="signed"
        )


def test_zero_scales_preserved():
    # Zero groups represent zero dequantized weights even with nonzero nibbles.
    w1 = torch.full((1, 1024, 256), 0x77, dtype=torch.int8)
    w2 = torch.full((1, 512, 256), -1, dtype=torch.int8)
    s1, s2 = torch.zeros((1, 1024, 4)), torch.zeros((1, 512, 4))
    prepared = module.transform_weights_for_fp8_int4_mega_moe_sm90(
        (w1, s1), (w2, s2), packing="signed"
    )
    assert all(torch.count_nonzero(sf).item() == 0 for _, sf in prepared)


def test_compensated_scale_overflow_rejected():
    w1 = torch.zeros((1, 1024, 256), dtype=torch.int8)
    w2 = torch.zeros((1, 512, 256), dtype=torch.int8)
    s1, s2 = torch.ones((1, 1024, 4)), torch.ones((1, 512, 4))
    s1[0, 0, 0] = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="overflow"):
        module.transform_weights_for_fp8_int4_mega_moe_sm90(
            (w1, s1), (w2, s2), packing="signed"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    for packing in ("signed", "compressed-tensors"):
        test_roundtrip_all_codes_and_scales(packing)
    for bad in (-1.0, float("nan"), float("inf")):
        test_invalid_scale_rejected(bad)
    test_zero_scales_preserved()
    test_compensated_scale_overflow_rejected()
    print("7 INT4 weight contract tests passed")
