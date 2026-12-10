"""SM90 signed INT4 weights with FP8 activations and K128 group scales."""

from typing import Tuple

import torch

Weights = Tuple[torch.Tensor, torch.Tensor]


def _interleave(x):
    e, n, k = x.shape
    return x.view(e, 2, n // 16, 8, k).permute(0, 2, 1, 3, 4).contiguous().view(e, n, k)


def _reorder_int4_nibbles(weight, offset_encoding):
    """Encode matching signed-MAD or unsigned-offset tiles; preserve nibble order."""
    src = weight.contiguous().view(torch.uint8).reshape(*weight.shape[:-1], -1, 4)
    nib = torch.stack((src & 15, src >> 4), dim=-1).flatten(-2)
    # Offset mode toggles the sign bit; MAD mode complements negative magnitudes.
    nib = (nib ^ 8) if offset_encoding else (nib ^ ((nib >> 3) * 7))
    dst = nib[..., :4] | (nib[..., 4:] << 4)
    return dst.reshape(weight.shape).view(torch.int8)


def _prepare(weights: Weights, interleave: bool, packing: str, offset_encoding=False) -> Weights:
    w, sf = weights
    if w.ndim != 3 or sf.ndim != 3 or w.device != sf.device:
        raise ValueError(
            "Expected weight and scale [E,N,K/groups] tensors on one device"
        )
    if packing == "compressed-tensors":
        if w.dtype != torch.int32:
            raise TypeError("compressed-tensors weights must use int32 offset packing")
        # Subtracting eight modulo 16 toggles the sign bit of every nibble.
        w = (w.contiguous().view(torch.uint8) ^ 0x88).view(torch.int8)
    elif packing == "signed":
        if w.dtype not in (torch.int8, torch.uint8):
            raise TypeError("signed weights must contain two INT4 values per byte")
        w = w.contiguous().view(torch.int8)
    else:
        raise ValueError("packing must be 'compressed-tensors' or 'signed'")
    e, n, half_k = w.shape
    k = half_k * 2
    if not e or n % 256 or k % 128 or sf.shape != (e, n, k // 128):
        raise ValueError(
            "Expected N multiple of 256, K multiple of 128, and scales [E,N,K/128]"
        )
    if not sf.is_floating_point():
        raise TypeError("INT4 group scales must be floating point")
    sf = sf.float().contiguous()
    if not bool((torch.isfinite(sf) & (sf >= 0)).all().item()):
        raise ValueError("INT4 group scales must be finite and nonnegative")
    # Both encodings represent q/512 after any offset dot is canceled.
    # Compensate once at load time; preserve per-channel K128 FP32 scales.
    sf = sf * 512.0
    if not bool(torch.isfinite(sf).all().item()):
        raise ValueError("INT4 group scales overflow the FP32 exponent compensation")
    if interleave:
        w, sf = _interleave(w), _interleave(sf)
    # A unit supplies the two m64k32 register-A words of one lane. Recode
    # and interleave nibbles for the selected encoding; corrected values are q/512 and
    # the FP32 scales above compensate this exact power-of-two offset.
    perm = torch.tensor(
        [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15], device=w.device
    )
    moved = torch.empty_like(w)
    for expert in range(e):
        units = w[expert].reshape(n, k // 32, 16)[..., perm].reshape(n, half_k)
        moved[expert].copy_(_reorder_int4_nibbles(units, offset_encoding))
    tiled = (
        moved.view(e, n // 256, 256, k // 128, 4, 16)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
    )
    return tiled.view(e, n // 256, k // 128, 16384), sf.transpose(1, 2).contiguous()


def transform_weights_for_fp8_int4_mega_moe_sm90(
    l1_weights: Weights,
    l2_weights: Weights,
    *,
    packing: str = "compressed-tensors",
    group_size: int = 128,
) -> Tuple[Weights, Weights]:
    """Prepare exact signed INT4 weights at load time, without requantization.

    Input L1 rows are [gate | up]. Input scales are [E,N,K/128]. Compressed
    tensors stores eight offset-coded nibbles per int32; ``packing='signed'``
    accepts consecutive two's-complement nibbles in int8/uint8 bytes.
    Returned opaque pairs hold encoded tiles and FP32 scales [E,K/128,N]
    multiplied by 512. H4096/I1024 with 64 local experts uses q+8 operands
    and a Tensor Core offset correction; other shapes retain signed MAD.
    Prepared tiles must be regenerated when upgrading the matching decoder;
    old MAD/PRMT tiles for this Qwen geometry are incompatible.
    Preparation reads scale values and must happen before CUDA Graph capture.
    """
    if group_size != 128:
        raise ValueError("SM90 INT4 Mega MoE currently requires group_size=128")
    # Must match kINT4OffsetEncoding in the kernel. Other geometries keep MAD.
    offset_encoding = (
        all(t.ndim == 3 for pair in (l1_weights, l2_weights) for t in pair)
        and l1_weights[0].size(0) == l2_weights[0].size(0) == 64
        and tuple(l1_weights[1].shape) == (64, 2048, 32)
        and tuple(l2_weights[1].shape) == (64, 4096, 8)
    )
    l1 = _prepare(l1_weights, True, packing, offset_encoding)
    l2 = _prepare(l2_weights, False, packing, offset_encoding)
    _validate(l1, l2)
    return l1, l2


def _validate(l1, l2):
    for w, sf in (l1, l2):
        if w.dtype != torch.int8 or sf.dtype != torch.float32:
            raise TypeError("Prepared INT4 payload must be int8 with FP32 scales")
        if (
            w.ndim != 4
            or w.shape[-1] != 16384
            or sf.shape != (w.size(0), w.size(2), w.size(1) * 256)
        ):
            raise ValueError("Invalid INT4 tiled payload or scale shape")
        if not w.is_contiguous() or not sf.is_contiguous() or w.device != sf.device:
            raise ValueError("INT4 weights and scales must be contiguous and colocated")
    w1, w2 = l1[0], l2[0]
    hidden, intermediate = w1.size(2) * 128, w2.size(2) * 128
    if (
        w1.device != w2.device
        or w1.size(0) != w2.size(0)
        or w1.size(1) * 256 != 2 * intermediate
        or w2.size(1) * 256 != hidden
    ):
        raise ValueError("Incompatible L1/L2 expert dimensions")
    if (
        hidden % 512
        or not 512 <= hidden <= 8192
        or intermediate % 256
        or not 512 <= intermediate <= 4096
    ):
        raise ValueError("Unsupported INT4 Mega MoE hidden/intermediate geometry")


def fp8_int4_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    activation_clamp=None,
    fast_math=True,
    num_tokens_bound=None,
    cumulative_local_expert_recv_stats=None,
):
    """Fused SM90 INT4 x FP8 routed MoE; packed weights stay packed in HBM.

    Use ``get_symm_buffer_for_sm90_mega_moe(..., use_fp8_fp4=True,
    l2_act_sf_gran_k=128)``. Decode schedule supports <=256 local tokens;
    ``num_tokens_bound`` must cover every rank and be identical on every rank.
    """
    from .. import _C
    from .sm90_fp8_fp4 import SM90FP8FP4SymmBuffer

    if not isinstance(sym_buffer, SM90FP8FP4SymmBuffer):
        raise TypeError("INT4 Mega MoE needs use_fp8_fp4=True buffer")
    _validate(l1_weights, l2_weights)
    b = sym_buffer
    if b.l2_act_sf_gran_k != 128:
        raise ValueError("INT4 Mega MoE requires per-K128 L2 activation scales")
    if (
        l1_weights[0].size(0) * b.group.size() != b.num_experts
        or l1_weights[0].size(2) * 128 != b.hidden
        or l2_weights[0].size(2) * 128 != b.intermediate_hidden
    ):
        raise ValueError("INT4 weights do not match the symmetric buffer")
    bound = b.num_max_tokens_per_rank if num_tokens_bound is None else num_tokens_bound
    if not y.size(0) <= bound <= min(256, b.num_max_tokens_per_rank):
        raise ValueError(
            "INT4 decode requires local tokens <= global per-rank bound <= 256"
        )
    _C.sm90_fp8_int4_mega_moe(
        y,
        *l1_weights,
        *l2_weights,
        cumulative_local_expert_recv_stats,
        b.buffer,
        b.handle.buffer_ptrs,
        b.group.rank(),
        b.num_max_tokens_per_rank,
        b.num_experts,
        b.num_topk,
        activation_clamp,
        fast_math,
        b.num_ring_tokens,
        bound,
        b.l2_lag_encoded,
        b.l2_act_sf_gran_k,
    )
