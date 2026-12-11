# SM90 INT4 × FP8 Mega MoE B4/B8 — 2026-12-11 checkpoint

**The target remains unmet.** Current final-pair B4/B8 Event is90.188/127.043us; B8 remains10.793us above116.25us. B8 NCU DRAM is76.69–77.48%, not80%.

Retained checkpoint: **c406966e8168981ec8a3fc471836d4082112b99e**, following `dafd8e4ce72d56eeccff6b5a7b40c5de89ac340c`, on `codex/sm90-int4-b48-throughput` in `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`. This is a local development commit; no push, global installation or decode-service change is included. The main owner checkout remains untouched.

## Complete-call throughput

Qwen3.5-397B-A17B routed MoE shape: H4096/I1024/E512/top-k10/EP8, with seeded synthetic weights, activations and routing. One CUDA Graph contains pre-dispatch and Mega MoE. Warm10 times, continuously replay100 times, then synchronize. Measure wall/100 and CUDA Event/100 independently. Nine alternating blocks compare against DeepEP+DeepGEMM; take the maximum across ranks in each block, then the median across blocks. The table is the final adjacent old/new pair (screen78), seed101, rather than the fastest observation.

| Tokens/rank | Previous dafd8e4 Event/wall, us | Current Event/wall, us | Event reduction | DeepEP+DeepGEMM Event/wall, us | Useful weight+scale MBU |
|---|---|---|---|---|---|
|4|90.848/91.063|90.188/90.452|0.73%|221.384/221.609|64.44%|
|8|128.385/128.768|127.043/127.269|1.05%|308.422/308.722|72.05%|

Exact-clean seed101/202/303 controls show B4 reductions1.867/1.919/2.133us and B8 reductions1.784/2.201/1.964us. Hot B4/B8 improves75.829→73.947us and103.514→101.276us. The first formal-package run measured89.915/127.805us Event and90.140/128.335us wall. Its slower B8 observation is retained. The final adjacent pair above confirms a smaller positive gain; machine-code identity rules out a different staged kernel, but does not remove run-to-run timing variation.

Evidence: [old](runs/grid_final_old/result.json), [new](runs/grid_final_new/result.json), [first formal run](runs/grid_combine_staged_bench/result.json), [cross-seed/hot controls](harness/screen76.json), [all combine measurements](analysis/combine_grid_measurements.json).

DeepEP+DeepGEMM expands identical signed INT4 integers into exactly representable FP8 weights before timing; conversion time is excluded. It stores one byte per weight, versus half a byte for Mega. Its masked GEMM requires scales shared across N128 rows. Arbitrary per-channel K128 scales are validated separately. These are operator measurements and do not establish a new decode-service TPOT result.

## Retained implementation

For global token bounds4/8 in the exact EP8 Qwen shape, assign each512-byte (token,hidden-slice) item statically across all CTAs. B8 has128 items distributed to128 CTAs rather than dynamic worklists inside eight whole-token owner CTAs. Skip the unused shared worklist initialization. Reuse the existing TMA staging, ascending valid-slot FP32 reduction, cast and store body. The all-rank barrier, dispatch rendezvous and final TMA-store drain remain. No weight preparation, math precision, routing or native ABI changes are included in this increment.

The dafd8e4 optimizations remain: q+8 opaque preparation plus WGMMA offset correction for H4096/I1024 with64 local experts; signed fallback using explicit PRMT, masked XOR and byte-safe addition; occupied-row transfers and short SFA copies; packed-weight EVICT_FIRST; scale prefetch and consumed-stage release; CTA0 metadata; and six compact-A stages for global bound4 with a four-full-stage hot fallback. Bound8 retains four stages. Other geometries retain the original signed MAD decoder. Prepared tiles still require the matching decoder.

## Correctness and actual code

The exact clean implementation passed ten B4/B8 random/hot/masked/empty/uneven cases, same-Graph random→hot→random changes, B16/17/32 and FP8/MXFP4. Independent-reference relative L2 remains below0.00825 (tolerance0.015). Seed101 DeepEP+DeepGEMM relative L2 is0.015219094/0.016012818 (tolerance0.03); further seed and hot comparisons passed with unchanged errors. The prior checkpoint additionally validates another INT4 geometry and compressed-tensors extremes.

Two newly compiled formal-package cubins have function-body SASS identical to the exact clean candidate. Target launch resource use remains168 registers with zero stack/local allocation. The native extension hash is unchanged. Standalone prototype and clean-form SASS differ; both have separate performance evidence.

[Full clean validation](harness/screen75.json), [formal package](harness/screen77.json), [staged SASS](analysis/grid_combine_staged_sass.json), [resources](analysis/combine_grid_resources.json), [incremental patch](analysis/grid_combine_retained.patch), [reproduction](retained_tests/README.md).

## NCU comparison

NCU2025.2.1 uses `--clock-control base --cache-control none`: prime the profiler, warm the same Graph10 times, capture exactly3 main kernels on rank4 with seven ordinary peers. All three main samples are included and the priming action is excluded. Simultaneous eight-rank injection previously distorted inter-rank waits and is not used for acceptance. Rank4 is the busiest seed101 rank; these are not simultaneous eight-rank-average counters.

| Case | Three main durations, us | Three DRAM values, % | Read range, MB |
|---|---|---|---|
|B4 dafd8e4 control|94.432/95.008/93.504|67.597/67.225/68.299|213.820–213.835|
|B4 current|92.032/92.448/93.632|69.349/69.081/68.272|213.801–213.814|
|B8 dafd8e4 control|135.232/131.552/131.360|73.773/75.873/75.963|334.247–334.282|
|B8 current|130.624/129.408/129.376|76.690/77.423/77.481|335.490–335.655|

Counter-derived SM rate is1.43–1.47GHz and DRAM2.617–2.619GHz. B8 candidate reads about1.3MB more than control, so the DRAM-percentage change is not entirely a latency change. B4 control observed keepalive workers during startup; they disappeared at9.028s, before priming at21.572s and the three main logs at22.074s. No workers were observed in the other three captures; coarse0.5s telemetry does not prove exact absence of interference.

NVML reports NVIDIA L20Y, SM90/132 SMs. Useful-weight MBU uses the requested3.35TB/s denominator. B4/B8 average29.125/45.875 active experts per rank; each expert contributes6,291,456 packed-weight bytes and393,216 FP32-scale bytes. Average useful traffic differs from a busiest-rank hardware counter.

[All NCU samples/clocks](analysis/grid_combine_ncu.json), [B8 candidate](profile/int4-b48-grid-combine-clean-b8-r4-20261211/analysis/actions.json), [B8 control](profile/int4-b48-grid-control-b8-r4-20261211/analysis/actions.json), [B4 candidate](profile/int4-b48-grid-combine-clean-b4-r4-20261211/analysis/actions.json), [B4 control](profile/int4-b48-grid-control-b4-r4-20261211/analysis/actions.json).

## Optimization loop and next work

This loop completed39 correctness/benchmark jobs in screens71–78 and four matched NCU captures. Consumer-wait broadcast passed but lost (B4/B8 91.724/129.182us). Direct-global-load and four-warps-per-CTA combine controls passed without establishing an additional B8 gain; they remain isolated. Only the cleaned static TMA ownership change is retained. [Combine design and complete chronology](docs/grid_combine.md), [consumer wait](docs/consumer_wait_hypothesis.md).

Earlier one-warpgroup, deeper-ring, two-K-batch and true-BM8 prototypes remain unretained. Weight-only TMA diagnostics reaching88–92% DRAM omit MoE work and are not target achievements. See [baseline chronology](docs/baseline_notes.md), [pipeline](docs/two_inflight.md), [one warpgroup](docs/one_warpgroup.md), [BM8](docs/bm8_specialization.md), [weight ceiling](docs/weight_read_ceiling.md).

The follow-up loader/readiness loop completed38 jobs; vector loads, interleaving and loader controls did not establish a new B8 gain. Zero-spill sparse probes motivated phase-specific B-ring depth. That loop is now complete: six variants,31 jobs,38 measured rows and12 correctness/switch logs. Every job passed but all B8 candidates were slower (128.508–129.864us, adjacent retained126.528–127.050us); none is retained. The final retained hot control is100.688us. Twenty-four actual JIT kernels have zero stack/spill. Only two of12 matched B4 templates are instruction-identical to the retained source. [Loader evidence](docs/loader_readiness.md), [complete depth results](docs/l2_depth_results.md).

Next measure retained phase envelopes with on/off perturbation controls before another pipeline rewrite. [Diagnostic design](docs/phase_timeline_plan.md). The80% /116.25us objective remains active and unmet.

The ordered phase diagnostic is complete. B8 rank4 first math begins6.336us after the earliest post-PDL anchor; final math ends115.904us, barrier exit120.192us and final combine store issue121.440us. These overlapping, single-replay observations are diagnostic. [Phase envelopes and on/off controls](docs/phase_envelopes.md).

The next33 jobs passed with30 zero-spill actual JIT kernels. Direct CTA0 count publication and last-CTA rank publication combine to an initial B4/B8 Event88.501/125.698us, versus89.613/127.173us adjacent retained. Cross-seed and exact-clean validation remain pending; c406966 is still the retained checkpoint. [Complete screens and limitations](docs/head_barrier_screens.md).
