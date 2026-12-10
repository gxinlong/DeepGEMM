# SM90 INT4 × FP8 Mega MoE B4/B8 — optimization and validation

**The target remains unmet.** The formal adjacent pair measures B4/B8 complete-call Event 88.273/125.056 us, wall 88.504/125.279 us. B8 is 8.806 us above 116.25 us. All three B8 NCU DRAM samples are 76.566/78.122/78.244%, below 80%.

The validated increment builds on c406966e8168981ec8a3fc471836d4082112b99e in the isolated `codex/sm90-int4-b48-throughput` checkout at `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`. Its commit is recorded in analysis/head_last_retained_commit.json. The owning dev checkout, global installation and decode service are unchanged by this loop. These are synthetic operator results, not a new serving TPOT comparison.

Evidence paths in this document are relative to the outer `experiments/sm90_int4_b48_20261210` workspace, not this test directory.

## Implementation and measurement

The bounded INT4 route uses CTA0's source-slot counters directly as the expert histogram, removing its duplicate count pass. A last-CTA acquire/release arrival chain publishes rank completion after all math scatters. It preserves the alternating NVLink signal generations, system acquire waits, CTA joins, dispatch cleanup and TMA-store drain. Static 512-byte combine ownership and all earlier q+8/WGMMA-correction, scale and occupied-row optimizations remain. No prepared-weight format, numerical precision, native ABI or routing contract changes.

Shape H4096/I1024/E512/top-k10/EP8; one Graph includes pre-dispatch and Mega. Warm 10; replay 100 continuously; synchronize after the block. Wall/100 and Event/100 are measured independently. Nine alternating blocks with DeepEP+DeepGEMM take the maximum rank time, then the median across blocks. The table uses the formal adjacent pair, seed101, not the fastest sample.

|Tokens/rank|c406966 Event/wall, us|New Event/wall, us|Event reduction|DeepEP+DeepGEMM Event/wall, us|Useful weight+scale MBU|
|---|---|---|---|---|---|
|4|90.038/90.255|88.273/88.504|1.96%|221.222/221.444|65.84%|
|8|127.033/127.282|125.056/125.279|1.56%|308.383/308.681|73.20%|

Three exact-clean routing seeds reproduce B4 reductions 1.541–1.700 us and B8 reductions 1.211–1.653 us. Hot-route reductions are 1.952/2.228 us. Formal old (`runs/head_last_staged_old/result.json`), formal new (`runs/head_last_staged_new/result.json`), all cross-seed comparisons (`analysis/head_last_profile_sequence.json`), previous checkpoint and measurements (`docs/checkpoint_c406966.md`).

The reference expands the same signed INT4 integers into exact FP8 before timing, stores one byte per weight and uses N128-shared K128 weight scales. Mega uses half a byte. Independent correctness tests cover arbitrary per-channel K128 scales. Useful MBU uses average active experts 29.125/45.875, 6,291,456 packed-weight bytes plus 393,216 FP32-scale bytes per expert, and the requested 3.35 TB/s denominator. It differs from rank4 hardware DRAM throughput. NVML reports NVIDIA L20Y, SM90/132 SMs; this is not a verified H800 identity.

## Correctness and qualifications

The exact clean candidate passes all ten B4/B8 random/hot/masked/empty/uneven tests, generic FP8/MXFP4, and 2560 repeated Graph calls across route/generation transitions, B4/B8/B16 and rotating 2 ms rank delays. The formal staged package repeats that 2560-call stress successfully. DeepEP+DeepGEMM relative L2 stays 0.015219094/0.016012818 for seed101, with tolerance 0.03. Independent-reference tolerance remains 0.015. Six newly compiled formal cubins have identical function-body SASS to validated clean counterparts, zero stack/local instructions; target launch uses 168 registers. The native extension SHA256 remains 11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578.

**The original extended boundary test has a preserved failure:** hot B17 output was numerically correct but not bitwise identical on a later replay. Repeating the full boundary order six times reproduces this in both c406966 and the candidate (6/7 nonidentical rank-replays). All 60 cases per implementation remain finite, have exact routing counts and relative L2 at most 0.008357267. Both affected non-small template bodies are instruction-identical. This is a pre-existing generic-path bitwise determinism limitation; no acceptance tolerance was relaxed. Its underlying cause is not established. Audit and original failure (`analysis/boundary_repeat_audit.json`), formal SASS (`analysis/head_last_staged_sass.json`), generation stress (`runs/head_last_staged_generations/output.log`).

## NCU comparison

NCU2025.2.1: `--clock-control base --cache-control none`, same Graph, warm10, exactly three main kernels on injected rank4 and seven ordinary peers. Include every main sample; exclude only the explicit profiler prime. Rank4 is the busiest seed101 rank, not an eight-rank-average counter.

|Case|Three main durations, us|Three DRAM values, %|Read range, MB|
|---|---|---|---|
|B4 control|91.776/92.352/93.184|69.562/69.116/68.514|213.788–213.832|
|B4 clean|91.648/90.400/91.872|69.687/70.611/69.481|213.795–213.835|
|B8 control|132.096/129.152/129.152|75.543/77.246/77.257|334.209–334.275|
|B8 clean|130.336/127.744/127.584|76.566/78.122/78.244|334.278–334.294|

Counter-derived SM frequency is 1.422–1.464 GHz; DRAM is 2.617–2.619 GHz. B8 new/control traffic is similar, unlike an earlier capture pair. No keepalive workers were observed in these four captures; 0.5 s telemetry does not establish exact absence of interference. All source, commands, raw .ncu-rep files, counters and telemetry are archived. NCU samples and clocks (`analysis/head_last_ncu.json`).


## Reproduce

Use a staged `sgl-deep-gemm` package built from these matching sources, or an editable installation of that staging directory. Its import name is `deep_gemm`, but its public initializer comes from `sgl_deep_gemm/__init__.py`. The source-root `deep_gemm/__init__.py` is a different legacy entry point. Validation stages source links under `build/editable`, following the package layout in `build_sgl_deep_gemm.sh`; no global installation is changed. The native host descriptors/configuration, prepared weights and JIT headers must match.

```bash
source /opt/sglang-cu130/bin/activate
export LD_LIBRARY_PATH=/opt/sglang-cu130/compat:/opt/sglang-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
export PYTHONPATH="$PWD/build/editable${PYTHONPATH:+:$PYTHONPATH}"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_sm90_int4_mega_moe.py \
  --tokens 4 8 --routes random hot masked empty uneven
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_route_switch.py --tokens 4 8 --routes random
B48_WEIGHT_PATTERN=ramp B48_CHECKPOINT_PACKING=1 \
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_offset_extremes.py --tokens 4 8 --routes random hot
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/bench_b48.py \
  --tokens 4 8 --repeats 9 --iterations 100 --seed 101 --output result.json
```

Commands, raw samples, candidate patches, native hashes and NCU reports are stored in `experiments/sm90_int4_b48_20261210` and `profile/int4-b48-*-20261210` in the owning remote repository. Failed, slower and untested candidates are excluded from this implementation.

Generation stress: `python -m torch.distributed.run --standalone --nproc_per_node=8 tests/experimental/sm90_int4_b48/test_barrier_generations.py --tokens 4 8`.
