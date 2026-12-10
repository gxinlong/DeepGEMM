# SM90 INT4 decode optimization and validation

For Qwen3.5-397B-A17B routed MoE (H4096, I1024, 512 experts, top-k10, EP8), small decode calls spend substantial instruction bandwidth decoding signed INT4 weights. The implementation prepares q+8 nibbles for the matching geometry, uses exact E4M3 (q+8)/512 operands, and subtracts the offset with Tensor Cores before K128 scale promotion. It retains packed four-bit HBM weights and the original checkpoint input format.

## Implementation

- H4096/I1024 with64 local experts uses the new opaque encoding. Other geometries keep signed MAD. Prepared tiles must be regenerated with the matching kernel; existing checkpoints need no conversion or requantization.
- Large-row shared-operand tiles recover signed E4M3 bytes with explicit PTX sign-replication, masked XOR and byte-safe addition. CUDA `__byte_perm` has different selector semantics and cannot replace that PTX instruction.
- For the exact EP8 shape and global token bounds4/8, retain occupied four-row A/output transfers, short SFA copies, EVICT_FIRST packed-weight loads, scale prefetch, consumed-stage release before the next wait, and CTA0 routing metadata.
- Bound4 uses six stages with eight-row A storage when every local expert receives at most eight tokens. Concentrated routing selects four full-row stages in the same shared-memory allocation, with no host synchronization or Graph recapture. Bound8 retains four stages. Selection uses the global token bound, independently of allocated buffer capacity.

Offset correction changes FP32 accumulation order. It is not bitwise equivalent to the original signed decoder; correctness tolerances are unchanged.

## Continuous complete-call measurement

`slime_dev1`, `/opt/sglang-cu130/bin/python`, eight SM90 GPUs,132 SMs/rank. NVML reports NVIDIA L20Y; the requested peak denominator is3.35 TB/s per GPU. One CUDA Graph contains pre-dispatch and Mega MoE. Warm10 times, replay100 times continuously, then synchronize. Measure wall/100 and CUDA Event/100 independently. Nine alternating blocks compare against DeepEP+DeepGEMM; each block takes the maximum across ranks and the table reports medians.

| Tokens/rank | Original Mega Event, us | Previous c643a11 Event, us | Current Event / wall, us | DeepEP+DeepGEMM Event / wall, us | Useful weight+scale MBU |
| --- | ---: | ---: | --- | --- | ---: |
|4|112.53|93.93|91.58 /91.80|220.89 /221.10|63.46%|
|8|155.60|130.95|128.61 /128.94|309.14 /309.39|71.17%|

The original baseline is dade60a730920fa7e41cdadc2e0effbb378759aa, which already used MAD121. Current latency reductions are18.62%/17.34% versus that baseline. Offset gains repeated across three seeds; corrected-fallback controls reproduced the random-B8 gain without the initial hot-B8 regression. Two additional B4 controls measured92.616→91.681us and92.740→91.779us for the six-stage change. The table uses the final staged-package run; the preceding clean-package run measured91.78/128.84us. These are operator results, with no newly measured decode-service TPOT result.

The reference expands identical signed INT4 integers into exactly representable FP8 weights before timing. It excludes conversion time, uses one byte per weight, and ties scales across N128 rows to satisfy the masked DeepGEMM format. Mega uses half a byte per weight. Arbitrary per-channel K128 scales are validated separately against independent FP32 dequantization.

## Correctness and resources

Validation covers ten B4/B8 random/hot/masked/empty/uneven routing cases, changed-input Graph replays, same-Graph random→hot→random transitions, B16/B17/B32, a second INT4 geometry, FP8/MXFP4, and compressed-tensors zero/ramp weights. Independent-reference relative L2 remains below0.00825 with tolerance0.015. The DeepEP+DeepGEMM comparison is0.015219/0.016013 with tolerance0.03; the reference pipelines place intermediate BF16 rounding/top-k weights differently.

The four-stage B8 function-body SASS is identical before and after adding the B4-only configuration. The compact/full shared-memory layouts and producer/consumer barrier counts switch together; concentrated routing remains a correctness requirement.

## NCU and target

NCU2025.2.1 uses `--clock-control base --cache-control none`: prime the profiler, warm the same Graph10 times, capture3 main kernels. Inject one rank at a time with seven ordinary peers; concurrent eight-rank profiling distorted inter-rank waiting and is excluded. Rank4 is the busiest rank for seed101.

| Case | Three main durations, us | Three DRAM values, % | Read range, MB |
| --- | --- | --- | --- |
|B8 previous control|140.704 /138.688 /138.176|70.925 /71.921 /72.234|334.14–334.34|
|B8 corrected offset|134.400 /132.608 /132.128|74.266 /75.245 /75.518|334.20–334.34|
|B4 six-stage offset|94.016 /94.784 /94.240|67.896 /67.361 /67.730|213.79–213.82|

The B4 six-stage improvement is established in continuous throughput, not as a further DRAM-counter improvement over four-stage offset. NCU base-clock timings differ from ordinary continuous timings. The rank-local hardware counter also differs from average useful weight+scale MBU: B8 averages45.875 active experts/rank, each with6,291,456 packed-weight bytes and393,216 FP32 scale bytes.

**The80% DRAM /116.25us B8 target remains unmet.** Current B8 complete-call Event is12.36us above the timing target.

## Reproduce

Use a staged `sgl-deep-gemm` package built from these matching sources, or an editable installation of that staging directory. Its import name is `deep_gemm`, but its public initializer comes from `sgl_deep_gemm/__init__.py`. The source-root `deep_gemm/__init__.py` is a different legacy entry point. Validation stages source links under `build/editable`, following the package layout in `build_sgl_deep_gemm.sh`; no global installation is changed. The native host descriptors/configuration, prepared weights and JIT headers must match.

```bash
source /opt/sglang-cu130/bin/activate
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
