"""Independent INT4 Mega MoE correctness harness (launch with torchrun)."""

import argparse
import datetime
import json
import os

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.dist import uneven_all_gather


def initialize():
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "nccl",
        device_id=torch.device("cuda", rank),
        timeout=datetime.timedelta(seconds=180),
    )
    return dist.get_rank(), dist.get_world_size(), dist.group.WORLD


def make_weights(e, h, i, seed):
    torch.manual_seed(seed)
    result = []
    for n, k in ((2 * i, h), (h, i)):
        # Arbitrary positive FP32 scales vary independently across rows and K
        # groups; powers of two alone would hide scale-decoding mistakes.
        w = torch.randint(-128, 128, (e, n, k // 2), dtype=torch.int8, device="cuda")
        sf = (torch.rand(e, n, k // 128, device="cuda") * 1.8 + 0.2) * 0.005
        result.append((w, sf))
    return tuple(result)


def dequant(weights, expert):
    w, sf = weights
    w = w[expert]
    q = torch.stack((w & 15, (w >> 4) & 15), dim=-1).flatten(-2).to(torch.int32)
    q = torch.where(q >= 8, q - 16, q).float()
    return (q.view(q.size(0), -1, 128) * sf[expert, :, :, None]).flatten(-2)


def reference(x, xs, ids, weights, raw, group, h, i, clamp=None):
    X, XS, TI, TW = [uneven_all_gather(t, group=group) for t in (x, xs, ids, weights)]
    sizes = uneven_all_gather(
        torch.tensor([x.size(0)], device="cuda", dtype=torch.int64), group=group
    ).tolist()
    X = (X.float().view(-1, h // 128, 128) * XS[:, :, None]).flatten(-2)
    result = torch.zeros((X.size(0), ids.size(1), h), device="cuda")
    rank, epr = dist.get_rank(), raw[0][0].size(0)
    local_ids = TI[(TI >= rank * epr) & (TI < (rank + 1) * epr)]
    for e in local_ids.unique().tolist():
        rows, slots = (TI == e).nonzero(as_tuple=True)
        y1 = X[rows] @ dequant(raw[0], e - rank * epr).t()
        gate, up = y1.chunk(2, dim=-1)
        if clamp is not None:
            gate, up = gate.clamp(max=clamp), up.clamp(-clamp, clamp)
        mid = torch.nn.functional.silu(gate) * up * TW[rows, slots, None]
        groups = mid.view(-1, i // 128, 128)
        sf = groups.abs().amax(-1).clamp_min(1e-10) / 448.0
        mid = (
            (groups / sf[:, :, None]).to(torch.float8_e4m3fn).float() * sf[:, :, None]
        ).flatten(-2)
        result[rows, slots] = (
            (mid @ dequant(raw[1], e - rank * epr).t()).to(torch.bfloat16).float()
        )
    dist.all_reduce(result, group=group)
    result = result.sum(1).to(torch.bfloat16)
    start = sum(sizes[:rank])
    return result[start : start + sizes[rank]]


def make_inputs(m, h, experts, topk, route, seed):
    torch.manual_seed(seed)
    xbf = torch.randn(m, h, dtype=torch.bfloat16, device="cuda") * 0.5
    x, xs = per_token_cast_to_fp8(
        xbf, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False
    )
    scores = torch.randn(m, experts, device="cuda")
    if route == "hot":
        scores[:, :topk] += 100
    _, ids = scores.topk(topk, sorted=False)
    weights = torch.rand(m, topk, device="cuda")
    weights /= weights.sum(-1, keepdim=True)
    if route == "masked":
        ids[:, ::2] = -1
        weights[:, ::2] = 0
    if route == "empty":
        ids.fill_(-1)
        weights.zero_()
    return xbf, x, xs, ids, weights


def run_case(m, route, args, raw, prepared, rank, nr, group):
    bound = m
    if route == "uneven":
        m = (m, 0, m // 2, 1)[rank % 4]
    b = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        group,
        args.experts,
        max(bound, 16),
        args.topk,
        args.hidden,
        args.intermediate,
        use_fp8_fp4=True,
        l2_act_sf_gran_k=128,
    )
    _, x, xs, ids, weights = make_inputs(
        m, args.hidden, args.experts, args.topk, route, 17 + rank
    )
    y = torch.empty(m, args.hidden, dtype=torch.bfloat16, device="cuda")
    stats = torch.zeros(args.experts // nr, dtype=torch.int32, device="cuda")

    def stage():
        b.x[:m].copy_(x)
        b.x_sf[:m].copy_(xs)
        b.topk_idx[:m].copy_(ids)
        b.topk_weights[:m].copy_(weights)

    def launch():
        deep_gemm.fp8_int4_mega_moe(
            y,
            *prepared,
            b,
            num_tokens_bound=bound,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=args.clamp
        )

    stage()
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
        launch()
    errors = []
    for replay, next_route in enumerate(("random", "hot", "random", "random")):
        _, nx, nxs, ni, nw = make_inputs(
            m, args.hidden, args.experts, args.topk, next_route, 17 + rank)
        x.copy_(nx)
        xs.copy_(nxs)
        ids.copy_(ni)
        weights.copy_(nw)
        stats.zero_()
        y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref = reference(
            x, xs, ids, weights, raw, group, args.hidden, args.intermediate, args.clamp
        )
        err = y.float() - ref.float()
        l2 = (err.norm() / ref.float().norm().clamp_min(1e-20)).item()
        absmax = err.abs().max().item() if m else 0.0
        expected = uneven_all_gather(ids, group=group)
        expected = torch.bincount(expected[expected >= 0], minlength=args.experts)[
            rank * stats.numel() : (rank + 1) * stats.numel()
        ].int()
        ok = (
            bool(torch.isfinite(y).all())
            and l2 < 0.015
            and torch.equal(stats, expected)
        )
        if replay == 3:
            ok = ok and torch.equal(y, previous)
        previous = y.clone()
        metrics = torch.tensor([l2, absmax, int(not ok)], device="cuda")
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        errors.append(metrics.tolist())
    if rank == 0:
        print(
            json.dumps(
                dict(
                    tokens=bound,
                    route=route,
                    errors=errors,
                    passed=all(e[2] == 0 for e in errors),
                )
            ),
            flush=True,
        )
    assert all(e[2] == 0 for e in errors), (route, bound, errors)
    del graph
    b.destroy()
    dist.barrier()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--intermediate", type=int, default=1024)
    p.add_argument("--experts", type=int, default=512)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument(
        "--routes", nargs="+", default=["random", "hot", "masked", "empty", "uneven"]
    )
    p.add_argument("--clamp", type=float)
    args = p.parse_args()
    rank, nr, group = initialize()
    raw = make_weights(args.experts // nr, args.hidden, args.intermediate, 1234 + rank)
    prepared = deep_gemm.transform_weights_for_fp8_int4_mega_moe_sm90(
        *raw, packing="signed"
    )
    for route in args.routes:
        for m in args.tokens:
            run_case(m, route, args, raw, prepared, rank, nr, group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
