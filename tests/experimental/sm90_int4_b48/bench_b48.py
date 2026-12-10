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
import time
import os
from pathlib import Path

import torch
import torch.distributed as dist
import deep_gemm
import deep_ep

from test_sm90_int4_mega_moe import initialize, make_inputs, make_weights
from reference_pipeline import (
    _make_deep_ep_low_latency_buffer,
    swiglu_masked_post_quant_to_fp8,
)


def wait_for_keepalive_workers():
    """Allow the machine's bounded idle-GPU burst to exit before warmup."""
    if dist.get_rank() == 0:
        start = time.monotonic()
        while True:
            live = []
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    cmd = (proc / 'cmdline').read_bytes()
                    if b'gpu_keepalive.py' in cmd and b'--worker' in cmd:
                        live.append(int(proc.name))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
            if not live:
                break
            if time.monotonic() - start > 90:
                raise RuntimeError(f'Idle-GPU workers remain active: {live}')
            time.sleep(1)
        print(json.dumps(dict(keepalive_wait_s=time.monotonic()-start)), flush=True)
    dist.barrier()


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


def capture_block(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    return graph


def warm(graph):
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()


def paired(graphs, iterations, repeats):
    samples = [[] for _ in graphs]
    for repeat in range(repeats):
        order = range(len(graphs)) if repeat % 2 == 0 else reversed(range(len(graphs)))
        for index in order:
            dist.barrier()
            torch.cuda.synchronize()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            wall_start = time.perf_counter_ns()
            start.record()
            for _ in range(iterations):
                graphs[index].replay()
            end.record()
            torch.cuda.synchronize()
            wall_us = (time.perf_counter_ns() - wall_start) / 1000 / iterations
            event_us = start.elapsed_time(end) * 1000 / iterations
            all_ranks = [None] * dist.get_world_size()
            dist.all_gather_object(all_ranks, dict(wall_us=wall_us, event_us=event_us))
            samples[index].append(dict(
                ranks=all_ranks,
                wall_us=max(r['wall_us'] for r in all_ranks),
                event_us=max(r['event_us'] for r in all_ranks),
            ))
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--mode", choices=["bench", "profile"], default="bench")
    p.add_argument("--mega-only", action="store_true")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--tokens", nargs="+", type=int, default=[4, 8])
    p.add_argument("--sms", type=int)
    p.add_argument("--mega-sms", type=int)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--route", choices=["random", "hot"], default="random")
    p.add_argument("--output")
    args = p.parse_args()
    rank, nr, group = initialize()
    if os.environ.get('B48_SHARED_TMPDIR'):
        # NCU has initialized with its per-rank lock directory; PyTorch's
        # symmetric-memory Unix sockets require one shared directory.
        os.environ['TMPDIR'] = os.environ['B48_SHARED_TMPDIR']
        import tempfile
        tempfile.tempdir = os.environ['B48_SHARED_TMPDIR']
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
            max(args.capacity, max(args.tokens)),
            topk,
            h,
            i,
            use_fp8_fp4=True,
            l2_act_sf_gran_k=128,
        )
        ep = _make_deep_ep_low_latency_buffer(
            deep_ep, group, max(args.capacity, max(args.tokens)), h, experts
        )
        x, _, _, ids, weights = make_inputs(m, h, experts, topk, args.route, args.seed + rank)
        all_ids = [torch.empty_like(ids) for _ in range(nr)]
        dist.all_gather(all_ids, ids)
        counts = torch.bincount(torch.cat(all_ids).flatten(), minlength=experts)
        expert_stats = [dict(rank=r, active_experts=int((counts[r*64:(r+1)*64] > 0).sum()),
                             routed_tokens=int(counts[r*64:(r+1)*64].sum()),
                             max_tokens_per_expert=int(counts[r*64:(r+1)*64].max())) for r in range(nr)]
        ids_i32 = ids.to(torch.int32)
        y = torch.empty(m, h, dtype=torch.bfloat16, device="cuda")
        cap = max(args.capacity, max(args.tokens)) * nr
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
                max(args.capacity, max(args.tokens)),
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
        fns = [mega] if args.mode == 'profile' or args.mega_only else [mega, baseline]
        graphs = [capture_block(fn) for fn in fns]
        wait_for_keepalive_workers()
        for graph in graphs:
            warm(graph)
        if args.mode == 'profile':
            torch.cuda.cudart().cudaProfilerStart()
            for _ in range(3):
                graphs[0].replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            samples = []
        else:
            samples = paired(graphs, args.iterations, args.repeats)
        record = dict(
            tokens_per_rank=m, ranks=nr, mega_sms=mega_sms, baseline_sms=baseline_sms,
            route=args.route, seed=args.seed, relative_l2=rel_l2.item(),
            graph_calls=1, warmup_replays=10, continuous_replays=args.iterations,
            repeats=args.repeats, expert_stats=expert_stats, samples=samples,
            package=deep_gemm.__file__, mode=args.mode,
        )
        if samples:
            record.update(mega_event_us=statistics.median(s['event_us'] for s in samples[0]),
                          mega_wall_us=statistics.median(s['wall_us'] for s in samples[0]))
            if len(samples) > 1:
                record.update(deepgemm_deepep_event_us=statistics.median(s['event_us'] for s in samples[1]),
                              deepgemm_deepep_wall_us=statistics.median(s['wall_us'] for s in samples[1]))
        results.append(record)
        if rank == 0:
            print(json.dumps(record), flush=True)
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
        del graphs
        dist.barrier()
        ep.destroy()
        b.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
