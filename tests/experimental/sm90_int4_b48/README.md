# SM90 INT4 × FP8 Mega MoE B4/B8 — bounded dynamic L1 scheduling

**The80% DRAM /116.25us B8 target remains unmet.** This increment improves B4 only. Instruction-matched seed101 complete-call Event/wall is86.216/86.438us versus87.553/87.789us for parent90d1c9b3. B8 retains the parent's exact exercised instruction bodies; its earlier qualified same-process result is124.448/124.662us and three NCU DRAM samples77.857/79.102/79.040%. These B4/B8 figures come from separate paired experiments, not a simultaneous new two-point benchmark.

Development is in `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`, branch `codex/sm90-int4-b48-throughput`. The new local commit and checks are recorded in `analysis/b4_l1_retained_commit.json` after validation. Parent90d1c9b3c4930b4f97f328f7d7cf6d36a2463304, original owner dev, global installation and decode service remain separately identifiable. These are synthetic operator results, not new serving TPOT results. Evidence paths below are relative to the outer experiment directory.

## Implementation

The existing six-stage bounded-B4 specialization dynamically assigns first-GEMM tiles through one local counter in the reserved alternating HeadLL sum bank. The existing previous-bank cleanup resets that counter before reuse. Each CTA checks tile-table capacity before consuming a ticket. The expert-major task definition, B loader, L2 dependency waits, last-CTA completion and count release/acquire protocol remain. B8 and generic paths keep the original static first-GEMM schedule; no numerical expression, weight format, native ABI or host configuration changes.

The parent optimizations remain: per-CTA64-expert receive-count reuse, direct CTA0 count publication, last-CTA rank publication, q+8 INT4 encoding with WGMMA correction and signed fallback, occupied-row transfers, scale prefetch and consumed-stage release, packed-weight EVICT_FIRST, and six compact-A stages for B4 with the hot-route fallback. Details and prior measurements: `docs/checkpoint_90d1c9b3.md`.

## Complete-call throughput

H4096/I1024/E512/top-k10/EP8. Each CUDA Graph includes pre-dispatch and Mega. Warm10, continuously replay100, synchronize once after the block; measure wall/100 and CUDA Event/100 separately. Nine forward/reverse blocks alternate variants on identical inputs, weights, routes and one symmetric buffer. Take maximum rank and then median. All six CPU and actual-JIT function bodies of the comparison fixture match the independent sources. Bitwise variant and captured-Graph output comparisons pass.

|B4 route/seed|Control Event/wall, us|Dynamic L1 Event/wall, us|Paired Event/wall median delta, us|
|---|---|---|---|
|Random101|87.553/87.789|86.216/86.438|-1.384/-1.371|
|Random202|93.897/94.132|93.914/94.151|+0.0026/-0.0300|
|Random303|88.250/88.481|87.884/88.251|-0.409/-0.402|
|Hot101|72.354/72.574|68.894/69.114|-4.018/-3.993|

Random202 is neutral, not a claimed speedup. A median of paired differences is not a difference of medians. Both B8 dynamic variants were rejected after seed202/303 and hot-route regressions. Sources: `analysis/dynamic_l1_pair_evidence.json`, `docs/dynamic_l1.md`.

The formal independent-process check gives B4 old/new Event87.542/86.714us and wall87.757/86.942us. B8 old/new Event125.351/125.313us and wall125.595/125.725us; B8 instructions are unchanged, and these mixed differences are measurement variation, not optimization benefit. All eight newly compiled formal function bodies match the qualified candidate. Sources: `runs/b4_l1_staged_{old,new}/result.json`, `analysis/b4_l1_staged_sass.json`.

Seed101 B4 DeepEP+DeepGEMM Event/wall is222.448/222.690us in the paired experiment. The reference expands identical signed INT4 values to exact FP8 outside timing, stores1B per weight versus Mega's0.5B, and uses N128-shared K128 scales. Independent FP32 tests additionally use arbitrary per-channel K128 scales. Useful logical weight+scale MBU at86.216us is approximately67.41%, using29.125 average active experts,6,684,672 bytes/expert and requested3.35TB/s. This is not NCU DRAM utilization: scales can hit L2. NVML identifies NVIDIA L20Y, SM90/132SMs; H800 branding remains unverified.

## Correctness and limits

Target B4/B8 random/hot/masked/empty/uneven, route switching, generic FP8/MXFP4 and2560 generation-stress calls pass. Stress covers B4/B8/B16, alternating banks and rotating2ms rank delays. Formal staging repeats the2560-call and generic checks. All eight exercised candidate templates match their intended reference: B4 equals validated dynamic L1, B8 and exercised generic templates equal90d1c9b3. The eight formal kernels match that candidate. Target kernels have zero stack/local instructions and168 launch registers. Native SHA256 remains `11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578`.

DeepEP+DeepGEMM relative L2 remains0.015219094/0.016012818 for seed101 B4/B8, tolerance0.03. Independent FP32 tolerance remains0.015. **The existing hot B17 repeat-equality failure remains unresolved.** The prior60-case/version audit found2/7 nonidentical rank-replays for control/counts, all hot B17, absolute difference≤0.00390625, all finite/exact stats and maximum relative L2 0.008357267. Current exercised generic SASS matches that retained implementation; this is not a claim of bitwise repeatability at all boundaries. No tolerance was relaxed. Evidence: `analysis/counts_boundary_audit.json`, original `analysis/boundary_repeat_audit.json`.

## NCU comparison

NCU2025.2.1 uses `--clock-control base --cache-control none`, the same Graph, warm10, exactly three consecutive main kernels on injected rank4 with seven ordinary peers. Only the explicit prime is excluded. All main samples remain visible.

|B4 capture|Control three durations, us|Trial three durations, us|Trial three DRAM values, %|
|---|---|---|---|
|Initial|88.576/90.336/90.112|285.696/88.320/88.704|22.439/72.583/72.103|
|Repeat1|90.048/90.080/89.696|90.048/87.392/87.552|70.881/73.210/72.921|
|Repeat2|89.696/90.080/89.120|89.440/87.680/88.576|71.376/72.874/72.071|

**The285.696us first trial sample is unexplained and is not discarded.** Repeats do not reproduce it; this does not establish its cause or uniformly lower latency. The retention decision relies on instruction-matched repeated complete-call throughput and numerical qualification. The repeat trial reads213.801–214.110MB, SM clocks1.451–1.462GHz and DRAM clocks2.617–2.619GHz. No keepalive workers were observed;0.5s telemetry is not proof of zero interference. Sources: `analysis/b4_dynamic_l1_ncu.json`, `analysis/b4_dynamic_l1_repeat_ncu.json`, their profile-sequence files and raw `profile/int4-b48-dynamic-l1-*` reports.

## Remaining work

B8 still needs improvement. Current phase diagnostic places first L1 around5.056us and last math114.208us, with barrier exit117.472us on rank4; these are perturbed within-rank envelopes, not additive unprofiled durations. Cleanup ends before the final combine issue. Routing-prefix controls and warp-prefix expert lookup are the next independent hypotheses. Rejected experiments and the known qualifications remain archived; no service performance claim is made.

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
