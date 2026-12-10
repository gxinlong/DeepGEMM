"""Graph generations, rank skew and small/generic kernel transitions on one buffer."""
import argparse
import json
import time
import torch
import torch.distributed as dist
import deep_gemm
from test_sm90_int4_mega_moe import initialize, make_inputs, make_weights, reference
from deep_gemm.utils.dist import uneven_all_gather


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokens', type=int, nargs='+', default=[4,8,16])
    p.add_argument('--routes', nargs='+', default=['random','hot','masked','empty','uneven'])
    p.add_argument('--replays', type=int, default=128)
    args = p.parse_args()
    rank, nr, group = initialize()
    h,i,e,k = 4096,1024,512,10
    assert nr == 8
    raw = make_weights(e//nr,h,i,1234+rank)
    prepared = deep_gemm.transform_weights_for_fp8_int4_mega_moe_sm90(*raw,packing='signed')
    b = deep_gemm.get_symm_buffer_for_sm90_mega_moe(group,e,32,k,h,i,use_fp8_fp4=True,l2_act_sf_gran_k=128)
    stats = torch.zeros(e//nr,device='cuda',dtype=torch.int32)
    # Generic16 is explicitly included even when sequence.py appends tokens4/8.
    bounds = list(dict.fromkeys([*args.tokens,16,*reversed(args.tokens)]))
    sequence = [(m,r) for r in args.routes for m in bounds]
    sequence += [(8,'random'),(4,'hot'),(16,'random'),(8,'empty'),(4,'random')]
    total_replays = 0
    for case,(bound,route) in enumerate(sequence):
        m = (bound,0,bound//2,1)[rank%4] if route=='uneven' else bound
        _,x,xs,ids,weights = make_inputs(m,h,e,k,route,317+rank+case)
        y = torch.empty(m,h,device='cuda',dtype=torch.bfloat16)
        def stage_launch():
            b.x[:m].copy_(x); b.x_sf[:m].copy_(xs)
            b.topk_idx[:m].copy_(ids); b.topk_weights[:m].copy_(weights)
            deep_gemm.fp8_int4_mega_moe(y,*prepared,b,num_tokens_bound=bound,
                                       cumulative_local_expert_recv_stats=stats)
        stage_launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): stage_launch()
        torch.cuda.synchronize()
        ref = reference(x,xs,ids,weights,raw,group,h,i)
        all_ids = uneven_all_gather(ids,group=group)
        expected = torch.bincount(all_ids[all_ids>=0],minlength=e)[rank*64:(rank+1)*64].int()
        stats.zero_(); y.fill_(float('nan'))
        torch.cuda.synchronize(); dist.barrier()
        # Different leaders enter each block late; peers must wait correctly.
        if rank == case % nr: time.sleep(0.002)
        for _ in range(args.replays): graph.replay()
        torch.cuda.synchronize()
        err = (y.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-20)
        ok = bool(torch.isfinite(y).all()) and err.item()<0.015 and torch.equal(stats,expected*args.replays)
        metric = torch.tensor([err.item(),float(not ok)],device='cuda')
        dist.all_reduce(metric,op=dist.ReduceOp.MAX)
        assert metric[1].item()==0,(case,bound,route,metric.tolist())
        total_replays += args.replays
        if rank==0: print(json.dumps(dict(case=case,tokens=bound,route=route,
            replays=args.replays,relative_l2=metric[0].item(),passed=True)),flush=True)
        del graph
        dist.barrier()
    if rank==0: print(json.dumps(dict(generation_stress_passed=True,total_replays=total_replays,
                                      same_buffer=True,rank_skew_ms=2)),flush=True)
    b.destroy(); dist.destroy_process_group()


if __name__=='__main__': main()
