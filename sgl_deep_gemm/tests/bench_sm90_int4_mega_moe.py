"""EP8 decode benchmark: INT4 Mega MoE vs FP8 DeepGEMM + DeepEP.

The comparison uses identical integer weight values, with random K128 scales
shared within each N128 block (required by the SM90 masked FP8 GEMM). Thus
the baseline's FP8 weights represent the same INT4 integers exactly. It stores
one byte per weight; Mega MoE stores half a byte. Arbitrary per-channel scales
are validated separately by test_sm90_int4_mega_moe.py.
"""

import argparse
import json
import math
import statistics

import torch
import torch.distributed as dist
import deep_gemm
import deep_ep

from test_sm90_int4_mega_moe import initialize, make_inputs, make_weights
from test_mega_moe_hopper import (
    _make_deep_ep_low_latency_buffer,
    swiglu_masked_post_quant_to_fp8,
)


def weights_for_comparison(e, h, i, rank):
    raw = list(make_weights(e, h, i, 1234 + rank))
    expanded = []
    for index, (w, sf) in enumerate(raw):
        sf_blocks = sf[:, ::128, :].contiguous()
        sf = sf_blocks.repeat_interleave(128, dim=1)
        raw[index] = w, sf
        # Byte-sized FP8 integer operands exactly represent all signed INT4s.
        q = torch.stack((w & 15, (w >> 4) & 15), dim=-1).flatten(-2).to(torch.int32)
        q = torch.where(q >= 8, q - 16, q).to(torch.float8_e4m3fn)
        expanded.append((q, sf_blocks))
    prepared = deep_gemm.transform_weights_for_fp8_int4_mega_moe_sm90(
        *raw, packing="signed"
    )
    return prepared, expanded


def capture_block(fn, iterations):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            fn()
    torch.cuda.synchronize()
    dist.barrier()
    return graph


def paired(graphs, iterations, repeats):
    samples = [[] for _ in graphs]
    for repeat in range(repeats):
        for index in ([0, 1] if repeat % 2 == 0 else [1, 0]):
            dist.barrier()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            elapsed = torch.tensor(
                [start.elapsed_time(end) * 1000 / iterations], device="cuda"
            )
            # A layer completes when its slowest EP rank completes.
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            samples[index].append(elapsed.item())
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--sms", type=int)
    p.add_argument("--mega-sms", type=int)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--route", choices=["random", "hot"], default="random")
    p.add_argument("--output")
    args = p.parse_args()
    rank, nr, group = initialize()
    h, i, experts, topk = 4096, 1024, 512, 10
    assert nr == 8, "Target comparison requires EP=8"
    if args.sms:
        deep_gemm.set_num_sms(args.sms)
    baseline_sms = deep_gemm.get_num_sms()
    mega_sms = args.mega_sms or baseline_sms
    prepared, fp8 = weights_for_comparison(experts // nr, h, i, rank)
    results = []
    for m in args.tokens:
        deep_gemm.set_num_sms(mega_sms)
        b = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
            group,
            experts,
            max(args.tokens),
            topk,
            h,
            i,
            use_fp8_fp4=True,
            l2_act_sf_gran_k=128,
        )
        ep = _make_deep_ep_low_latency_buffer(
            deep_ep, group, max(args.tokens), h, experts
        )
        x, _, _, ids, weights = make_inputs(m, h, experts, topk, args.route, 101 + rank)
        ids_i32 = ids.to(torch.int32)
        y = torch.empty(m, h, dtype=torch.bfloat16, device="cuda")
        cap = max(args.tokens) * nr
        l1 = torch.empty(experts // nr, cap, 2 * i, dtype=torch.bfloat16, device="cuda")
        l2 = torch.empty(experts // nr, cap, h, dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(y)
        expected = max(1, math.ceil(m * nr * topk / experts))

        def mega():
            deep_gemm.set_num_sms(mega_sms)
            deep_gemm.mega_moe_pre_dispatch_sm90(
                x,
                ids_i32,
                weights,
                b.x,
                b.x_sf,
                b.topk_idx,
                b.topk_weights,
                num_tokens=m,
                group_size=128,
            )
            deep_gemm.fp8_int4_mega_moe(y, *prepared, b, num_tokens_bound=m)

        def baseline():
            deep_gemm.set_num_sms(baseline_sms)
            recv, masked, handle, _, _ = ep.low_latency_dispatch(
                x,
                ids,
                max(args.tokens),
                experts,
                use_fp8=True,
                round_scale=False,
                use_ue8m0=False,
                async_finish=False,
                return_recv_hook=False,
            )
            deep_gemm.fp8_m_grouped_gemm_nt_masked(
                recv,
                fp8[0],
                l1,
                masked,
                expected,
                recipe=(1, 128, 128),
                disable_ue8m0_cast=True,
            )
            mid = swiglu_masked_post_quant_to_fp8(
                l1, masked, quant_group_size=128, use_ue8m0_scale=False
            )
            deep_gemm.fp8_m_grouped_gemm_nt_masked(
                mid,
                fp8[1],
                l2,
                masked,
                expected,
                recipe=(1, 128, 128),
                disable_ue8m0_cast=True,
            )
            ep.low_latency_combine(
                l2,
                ids,
                weights,
                handle,
                use_logfmt=False,
                zero_copy=False,
                async_finish=False,
                return_recv_hook=False,
                out=out,
            )

        mega()
        baseline()
        torch.cuda.synchronize()
        rel_l2 = (y.float() - out.float()).norm() / out.float().norm().clamp_min(1e-20)
        dist.all_reduce(rel_l2, op=dist.ReduceOp.MAX)
        # FP32 fused SwiGLU vs BF16 intermediate + weighted combine in baseline.
        assert (
            torch.isfinite(y).all()
            and torch.isfinite(out).all()
            and rel_l2.item() < 0.03
        ), rel_l2
        graphs = [capture_block(fn, args.iterations) for fn in (mega, baseline)]
        # Warm the complete captured graphs, including peer communication and
        # graph-owned temporary storage, before starting paired measurements.
        for graph in graphs:
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
        samples = paired(graphs, args.iterations, args.repeats)
        medians = [statistics.median(s) for s in samples]
        record = dict(
            tokens_per_rank=m,
            ranks=nr,
            mega_sms=mega_sms,
            baseline_sms=baseline_sms,
            route=args.route,
            mega_us=medians[0],
            deepgemm_deepep_us=medians[1],
            speedup=medians[1] / medians[0],
            relative_l2=rel_l2.item(),
            graph_block_iterations=args.iterations,
            repeats=args.repeats,
            samples_us=samples,
        )
        results.append(record)
        if rank == 0:
            print(json.dumps(record), flush=True)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(results, f, indent=2)
        del graphs
        dist.barrier()
        ep.destroy()
        b.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
