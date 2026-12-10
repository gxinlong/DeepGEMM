# SM90 INT4 decode optimization and validation

## Current static-combine checkpoint (2026-12-11)

For global token bounds4/8 in the exact EP8 Qwen shape, assign each512-byte (token,hidden-slice) item statically across all CTAs. B8 has128 items distributed to128 CTAs rather than dynamic worklists inside eight whole-token owner CTAs. Skip the unused shared worklist initialization. Reuse the existing TMA staging, ascending valid-slot FP32 reduction, cast and store body. The all-rank barrier, dispatch rendezvous and final TMA-store drain remain. No weight preparation, math precision, routing or native ABI changes are included in this increment.

This builds on the dafd8e4 q+8 decoder, WGMMA bias correction, signed shared fallback, occupied-row transfers, scale prefetch and adaptive six-stage B4 configuration. Prepared checkpoint inputs, FP32 K128 scales and opaque layout are unchanged by this increment. Other geometries retain signed MAD.

## Continuous complete-call measurement

Qwen3.5-397B-A17B routed MoE shape: H4096/I1024/E512/top-k10/EP8, with seeded synthetic weights, activations and routing. One CUDA Graph contains pre-dispatch and Mega MoE. Warm10 times, continuously replay100 times, then synchronize. Measure wall/100 and CUDA Event/100 independently. Nine alternating blocks compare against DeepEP+DeepGEMM; take the maximum across ranks in each block, then the median across blocks. The table is the final adjacent old/new pair (screen78), seed101, rather than the fastest observation.

| Tokens/rank | Previous dafd8e4 Event/wall, us | Current Event/wall, us | Event reduction | DeepEP+DeepGEMM Event/wall, us | Useful weight+scale MBU |
|---|---|---|---|---|---|
|4|90.848/91.063|90.188/90.452|0.73%|221.384/221.609|64.44%|
|8|128.385/128.768|127.043/127.269|1.05%|308.422/308.722|72.05%|

Exact-clean seed101/202/303 controls show B4 reductions1.867/1.919/2.133us and B8 reductions1.784/2.201/1.964us. Hot B4/B8 improves75.829→73.947us and103.514→101.276us. The first formal-package run measured89.915/127.805us Event and90.140/128.335us wall. Its slower B8 observation is retained. The final adjacent pair above confirms a smaller positive gain; machine-code identity rules out a different staged kernel, but does not remove run-to-run timing variation.

DeepEP+DeepGEMM expands identical signed INT4 integers into exactly representable FP8 weights before timing; conversion time is excluded. It stores one byte per weight, versus half a byte for Mega. Its masked GEMM requires scales shared across N128 rows. Arbitrary per-channel K128 scales are validated separately. These are operator measurements and do not establish a new decode-service TPOT result.

## Correctness and resources

The exact clean implementation passed ten B4/B8 random/hot/masked/empty/uneven cases, same-Graph random→hot→random changes, B16/17/32 and FP8/MXFP4. Independent-reference relative L2 remains below0.00825 (tolerance0.015). Seed101 DeepEP+DeepGEMM relative L2 is0.015219094/0.016012818 (tolerance0.03); further seed and hot comparisons passed with unchanged errors. The prior checkpoint additionally validates another INT4 geometry and compressed-tensors extremes.

Two newly compiled formal-package cubins have function-body SASS identical to the exact clean candidate. Target launch resource use remains168 registers with zero stack/local allocation. The native extension hash is unchanged. Standalone prototype and clean-form SASS differ; both have separate performance evidence.

## NCU and target

NCU2025.2.1 uses `--clock-control base --cache-control none`: prime the profiler, warm the same Graph10 times, capture exactly3 main kernels on rank4 with seven ordinary peers. All three main samples are included and the priming action is excluded. Simultaneous eight-rank injection previously distorted inter-rank waits and is not used for acceptance. Rank4 is the busiest seed101 rank; these are not simultaneous eight-rank-average counters.

| Case | Three main durations, us | Three DRAM values, % | Read range, MB |
|---|---|---|---|
|B4 dafd8e4 control|94.432/95.008/93.504|67.597/67.225/68.299|213.820–213.835|
|B4 current|92.032/92.448/93.632|69.349/69.081/68.272|213.801–213.814|
|B8 dafd8e4 control|135.232/131.552/131.360|73.773/75.873/75.963|334.247–334.282|
|B8 current|130.624/129.408/129.376|76.690/77.423/77.481|335.490–335.655|

Counter-derived SM rate is1.43–1.47GHz and DRAM2.617–2.619GHz. B8 candidate reads about1.3MB more than control, so the DRAM-percentage change is not entirely a latency change. B4 control observed keepalive workers during startup; they disappeared at9.028s, before priming at21.572s and the three main logs at22.074s. No workers were observed in the other three captures; coarse0.5s telemetry does not prove exact absence of interference.

NVML reports NVIDIA L20Y, SM90/132 SMs. Useful-weight MBU uses the requested3.35TB/s denominator. B4/B8 average29.125/45.875 active experts per rank; each expert contributes6,291,456 packed-weight bytes and393,216 FP32-scale bytes. Average useful traffic differs from a busiest-rank hardware counter.

**The80% DRAM /116.25us B8 objective remains unmet.** The final paired B8 complete call is10.793us above the timing target. No new serving result is claimed.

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
