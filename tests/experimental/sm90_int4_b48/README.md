# SM90 INT4 decode optimization and validation

This benchmark targets Qwen3.5-397B-A17B routed MoE: H4096, I1024, 512 experts, top-k 10, EP8, 4 or 8 decode tokens per rank. Weights use the existing signed INT4 preparation; activations are FP8. The baseline commit is `dade60a730920fa7e41cdadc2e0effbb378759aa`, which already uses the MAD121 decoder.

## Retained implementation

The host selects the optimized specialization only for the exact shape above and a global per-rank token bound of 4 or 8. Other bounds/formats use the existing paths.

- Transfer occupied activation/output rows in groups of 4, including a correspondingly sized SFA transfer. Full64-row storage and concentrated-routing fallback are preserved.
- Give streamed packed weights the TMA EVICT_FIRST hint.
- Load scale products while the small-bucket WGMMA is outstanding, preserving the multiplication/addition order.
- Complete and release the consumed pipeline slot before waiting for the next slot.
- Collect small-batch routing metadata in CTA0 and avoid its unnecessary global atomic allocation/grid join. Remote source stores remain ordered by CTA barriers and the system-scope release flags.

## Measurement

On `slime_dev1`, using `/opt/sglang-cu130/bin/python`, eight SM90 GPUs (NVML reports NVIDIA L20Y), and 132 SMs per rank. The requested bandwidth denominator is 3.35 TB/s per GPU. One complete-call CUDA Graph includes pre-dispatch and Mega MoE. Warm 10 times, replay 100 times without intermediate synchronization, then synchronize; collect both wall/100 and CUDA Event/100. Nine alternating blocks compare against DeepEP plus DeepGEMM; each block uses the maximum time across ranks and the reported value is the median of those blocks.

| Tokens/rank | Original Mega, Event us | Retained Mega, Event us | Retained wall us | DeepEP+DeepGEMM, Event us |
| --- | ---: | ---: | ---: | ---: |
| 4 |112.53|93.93|94.16|222.17|
| 8 |155.60|130.95|131.31|309.78|

The retained call is about 16% faster than the original Mega MoE. Cross-seed runs also improved. These are operator measurements, not a newly measured decode-service TPOT result.

The reference expands the same signed INT4 integers into exactly representable FP8 weights before timing. Its block scales are tied across N128 rows because the SM90 masked grouped GEMM requires that format. It excludes weight conversion time and stores one byte per weight; Mega stores half a byte. This is a numerical/performance reference, not an identical packed-weight backend. Arbitrary per-channel K128 scales are checked separately against independent FP32 dequantization.

## Correctness

The independent test covers random/hot/masked/empty/uneven routing and three Graph replays with changed inputs/routes. The maximum independent-reference relative L2 was below 0.0063 against an unchanged 0.015 tolerance. The DeepEP+DeepGEMM comparison has relative L2 approximately 0.0151/0.0161, unchanged from baseline, under its 0.03 tolerance (the pipelines place intermediate BF16 rounding/top-k weighting differently). Same-Graph random→hot→random switching, B16/B17/B32 fallback, FP8 and MXFP4 regressions also passed in the experiment harness. The legacy MXFP4 head-only macro was explicitly compiled and executed.

## NCU and target status

NCU 2025.2.1 uses `--clock-control base --cache-control none`. Initialize the profiler, warm the same Graph 10 times, then capture 3 main kernels. Profiling all 8 ranks concurrently distorted inter-rank waiting, so usable comparisons inject one rank at a time with seven ordinary peers. Rank 4 is the busiest for seed 101 (53 active experts at B8).

| B8 rank4 | Main kernel durations, us | DRAM utilization, % | DRAM read, MB |
| --- | --- | --- | --- |
| Original |165.152 /162.592 /162.496|68.58 /69.71 /69.75|374.89 /374.83 /374.83|
| Retained |140.096 /138.496 /138.656|71.25 /72.07 /72.07|334.26 /334.28 /334.56|

NCU counter-derived SM frequencies were approximately 1.43–1.44 GHz and DRAM clocks 2.618 GHz. The 1980 MHz device attribute is not the sampled SM clock. NCU timings and ordinary sustained timings are separate measurements.

B4 rank 4 also improved: original 121.600 / 117.472 / 117.632 us with 59.68 / 61.73 / 61.68% DRAM, retained 100.448 / 99.008 / 98.880 us with 63.56 / 64.48 / 64.56% DRAM. Reads fell from about 240.1 MB to 213.8 MB.

B8 averages 45.875 active experts per rank. Each expert has 6,291,456 packed-weight bytes and 393,216 FP32 scale bytes. At 131 us, average useful weight+scale MBU is approximately 70% against 3.35 TB/s. This differs from rank-local NCU hardware DRAM utilization. **Neither 80% nor 116.25 us has been achieved.**

## Reproduce

Activate the environment, then point PYTHONPATH at the built candidate package (or install the checkout in editable mode). Do not use an unbuilt source package with an unrelated native binding: the new template selector and TMA descriptors must match.

```bash
source /opt/sglang-cu130/bin/activate
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_sm90_int4_mega_moe.py \
  --tokens 4 8 --routes random hot masked empty uneven
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/bench_b48.py \
  --tokens 4 8 --repeats 9 --iterations 100 --seed 101 --output result.json
```

Full experiment records, candidate patches, native hashes, commands, correctness logs, raw timing samples and NCU reports are retained under `experiments/sm90_int4_b48_20261210` and `profile/int4-b48-*-20261210` in the owning remote repository. Invalid profiler runs and failed/slower candidates remain isolated and are not part of this implementation.
