"""Frozen low-latency reference pipeline used for the INT4 decode comparison."""
from typing import Tuple
import torch
import triton
import triton.language as tl

BASELINE_L2_ACT_SF_GRAN = 128
_FP8_E4M3_MAX_TL = tl.constexpr(448.0)

def _make_deep_ep_low_latency_buffer(
    deep_ep, group, num_max_dispatch_tokens_per_rank, hidden, num_experts
):
    """Build a DeepEP ``Buffer`` configured for low-latency dispatch/combine.

    Mirrors the buffer construction used by sglang's
    ``_DeepEPDispatcherImplLowLatency`` (see
    ``sglang/srt/layers/moe/token_dispatcher/deepep.py``): RDMA bytes from
    ``get_low_latency_rdma_size_hint`` and one QP per local expert.
    """
    num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        num_max_dispatch_tokens_per_rank, hidden, group.size(), num_experts
    )
    return deep_ep.Buffer(
        group,
        num_nvl_bytes=0,
        num_rdma_bytes=num_rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=num_experts // group.size(),
        allow_nvlink_for_low_latency_mode=True,
        explicitly_destroy=True,
    )


@triton.jit
def _swiglu_masked_post_quant_kernel(
    x_ptr,
    stride_x_e,
    stride_x_m,
    stride_x_n,
    y_ptr,
    stride_y_e,
    stride_y_m,
    stride_y_n,
    y_sf_ptr,
    stride_sf_e,
    stride_sf_m,
    stride_sf_k,
    masked_m_ptr,
    H,
    clamp_value,
    HAS_CLAMP: tl.constexpr,
    USE_UE8M0_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid_k = tl.program_id(0)  # column tile within IH
    pid_m = tl.program_id(1)  # token-stripe within this expert
    pid_e = tl.program_id(2)  # expert

    num_token_stripes = tl.num_programs(1)
    num_valid_tokens = tl.load(masked_m_ptr + pid_e)

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # Element ptrs for one (expert, token_index, k_block).
    x_base = x_ptr + pid_e * stride_x_e + offs_k * stride_x_n
    y_base = y_ptr + pid_e * stride_y_e + offs_k * stride_y_n
    sf_base = y_sf_ptr + pid_e * stride_sf_e + pid_k * stride_sf_k

    for token in tl.range(pid_m, num_valid_tokens, num_token_stripes, num_stages=NUM_STAGES):
        gate = tl.load(x_base + token * stride_x_m).to(tl.float32)
        up = tl.load(x_base + token * stride_x_m + H * stride_x_n).to(tl.float32)

        if HAS_CLAMP:
            gate = tl.minimum(gate, clamp_value)
            up = tl.minimum(tl.maximum(up, -clamp_value), clamp_value)

        y = gate * tl.sigmoid(gate) * up

        amax = tl.max(tl.abs(y))
        sf = tl.maximum(amax / _FP8_E4M3_MAX_TL, 1.0e-30)
        if USE_UE8M0_SCALE:
            sf = tl.exp2(tl.ceil(tl.log2(sf)))

        y_fp8 = (y / sf).to(tl.float8e4nv)

        tl.store(y_base + token * stride_y_m, y_fp8)
        tl.store(sf_base + token * stride_sf_m, sf)


def swiglu_masked_post_quant_to_fp8(
    x: torch.Tensor,
    masked_m: torch.Tensor,
    quant_group_size: int = BASELINE_L2_ACT_SF_GRAN,
    clamp_value: float | None = None,
    use_ue8m0_scale: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU + per-(token, BLOCK_K) FP8 quant on masked-layout input.

    Input:
        x          : (E, M, 2*H) bf16, contiguous
        masked_m   : (E,) int, number of valid rows per expert
    Returns:
        y          : (E, M, H) fp8_e4m3fn
        y_sf       : (E, M, H // quant_group_size) fp32 (row-major)

    The MoE low-latency path applies topk weights inside
    ``low_latency_combine``, so this kernel does NOT multiply by topk weights.
    """
    assert x.is_cuda and x.dtype == torch.bfloat16
    assert x.is_contiguous(), "Expects contiguous masked-layout input"
    assert x.dim() == 3 and x.shape[-1] % 2 == 0
    E, M, two_H = x.shape
    H = two_H // 2
    assert H % quant_group_size == 0
    assert masked_m.shape == (E,)

    y = torch.empty((E, M, H), dtype=torch.float8_e4m3fn, device=x.device)
    y_sf = torch.empty(
        (E, M, H // quant_group_size), dtype=torch.float32, device=x.device
    )

    BLOCK_K = quant_group_size
    # Heuristic similar to sglang's silu_and_mul_masked_post_quant_fwd.
    block_num_per_expert = 64 if E < 4 else 32

    grid = (H // BLOCK_K, block_num_per_expert, E)

    _swiglu_masked_post_quant_kernel[grid](
        x,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        y,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        y_sf,
        y_sf.stride(0),
        y_sf.stride(1),
        y_sf.stride(2),
        masked_m,
        H,
        float(clamp_value) if clamp_value is not None else 0.0,
        HAS_CLAMP=clamp_value is not None,
        USE_UE8M0_SCALE=use_ue8m0_scale,
        BLOCK_K=BLOCK_K,
        NUM_STAGES=4,
        num_warps=1,
    )
    return y, y_sf


