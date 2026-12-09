"""Exercise SGLang compressed-tensors loading and routed forward with torchrun."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import deep_gemm

from test_sm90_int4_mega_moe import initialize, make_inputs, make_weights, reference
from sglang.srt.layers.moe.mega_moe import (
    _mega_moe_mma_type,
    is_mega_moe_experts_ready,
    _get_mega_moe_symm_buffer,
    run_mega_routed_experts,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_fp8_moe import (
    CompressedTensorsW4AFP8MoE,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--packing",
        choices=["compressed-tensors", "signed"],
        default="compressed-tensors",
    )
    parser.add_argument("--zero-scales", action="store_true")
    args = parser.parse_args()
    rank, nr, group = initialize()
    h, i, e, topk = 4096, 1024, 512, 10
    raw = make_weights(e // nr, h, i, 912 + rank)
    if args.zero_scales:
        for _, scales in raw:
            scales[:, ::2, :] = 0
            scales[:, :, ::7] = 0
            scales[0] = 0
    experts = torch.nn.Module()
    experts._mega_moe_weights_built = False
    for prefix, (packed, sf) in zip(("w13", "w2"), raw):
        if args.packing == "signed":
            checkpoint, weight_suffix, scale_suffix = (
                packed,
                "_weight",
                "_weight_scale_inv",
            )
        else:
            checkpoint = (packed.view(torch.uint8) ^ 0x88).view(torch.int32)
            weight_suffix, scale_suffix = "_weight_packed", "_weight_scale"
        experts.register_parameter(
            prefix + weight_suffix, torch.nn.Parameter(checkpoint, requires_grad=False)
        )
        experts.register_parameter(
            prefix + scale_suffix, torch.nn.Parameter(sf.clone(), requires_grad=False)
        )
    if args.packing == "signed":
        from sglang.srt.layers.quantization.w4afp8 import W4AFp8MoEMethod

        method = W4AFp8MoEMethod(SimpleNamespace(group_size=128))
    else:
        method = CompressedTensorsW4AFP8MoE.__new__(CompressedTensorsW4AFP8MoE)
        method.num_bits, method.group_size = 4, 128
    with patch(
        "sglang.srt.layers.moe.get_moe_a2a_backend",
        return_value=SimpleNamespace(is_megamoe=lambda: True),
    ):
        method.process_weights_after_loading(experts)
        method.process_weights_after_loading(experts)  # Idempotent preparation.
    assert is_mega_moe_experts_ready(experts)
    assert _mega_moe_mma_type(experts) == "fp8xint4"
    for capacity in (16, 256):
        b = _get_mega_moe_symm_buffer(
            group, e, capacity, topk, h, i, mma_type="fp8xint4"
        )
        assert capacity <= b.num_max_tokens_per_rank <= 256
        assert b._sm90_int4_num_tokens_bound == capacity
        for m in (1, 4, 16):
            # Idle ranks still participate in peers' expert work. Use SGLang's
            # actual routing entry point and graph-captured symmetric buffer.
            local_m = m if rank % 2 == 0 else 0
            x, _, _, ids, weights = make_inputs(
                local_m, h, e, topk, "random", 44 + rank
            )

            def forward():
                return run_mega_routed_experts(
                    experts,
                    x,
                    ids,
                    weights,
                    buf=b,
                    num_tokens=local_m,
                    hidden_size=h,
                    intermediate_size=i,
                    top_k=topk,
                )

            forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = forward()
            graph.replay()
            torch.cuda.synchronize()
            ref = reference(
                b.x[:local_m], b.x_sf[:local_m], ids, weights, raw, group, h, i
            )
            relative_l2 = (
                y.float() - ref.float()
            ).norm() / ref.float().norm().clamp_min(1e-20)
            dist.all_reduce(relative_l2, op=dist.ReduceOp.MAX)
            assert torch.isfinite(y).all() and relative_l2.item() < 0.015
            if rank == 0:
                print(
                    f"SGLang INT4 load/graph tokens={m} capacity={capacity} relative_l2={relative_l2.item():.6f} PASS",
                    flush=True,
                )
            del graph
        b.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
