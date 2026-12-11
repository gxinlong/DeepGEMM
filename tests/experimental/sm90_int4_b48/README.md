> 接手入口：[完整交接文档](HANDOFF.md)。包含提交链、历史探索、复现步骤、已知失败与暂停状态。

# SM90 INT4 × FP8 Mega MoE: N8 matrix loads

**The stable 80% DRAM / 116.25 us B8 target remains unmet.** The latest uninstrumented seed101 control is86.321/86.548 us Event/wall for B4 and124.131/124.440 us for B8. N8 gains depend on routing, and capture-order bias qualifies sub-microsecond differences. Original timing samples and hot-route regressions are preserved below. These are synthetic operator measurements, not serving TPOT. Source: `runs/n8_phase_retained_control/result.json`.

Development is in `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`, branch `codex/sm90-int4-b48-throughput`. Parent is `28210323fd4deb269ea5d8346509773a9644d110`. Retained kernel commit is **4e4b9621d408a14e853e8da24d2f1dacda845fe3**, recorded in `analysis/ldmatrix_n8_retained_commit.json`. The owner dev checkout, global package and decode service are unchanged. Evidence paths below refer to the outer experiment directory.

## Implementation

Only the bounded INT4 N8 register-operand path changes packed shared loads: four `ldmatrix.sync.aligned.m8n8.x4.shared.b16` instructions replace sixteen scalar loads. Output register ownership and nibble conversion are unchanged. Six-stage B4 groups matrices across K32 slices; four-stage B8 groups the four row parts at each K32 slice. N16/N32 keep scalar loads. Generic formats and the dense shared-operand fallback retain their source paths.

Opaque INT4 weights, arbitrary per-channel K128 weight scales, K128 internal activation quantization, native ABI, TMA layout, CTA grid and synchronization are preserved. The prior B4 dynamic L1 scheduler and other retained optimizations remain. Independent primitive tests check 393,216 words across 64 cases on eight GPUs. The optimization changes instruction issue and address handling, not weight bytes transferred.

## Measurement qualification: capture-order bias

Completed A/A controls show that independently captured identical Graphs differ by approximately0.3–0.4us even across replays2–100; aliasing the exact same Graph removes most of the steady difference. Swapping capture order reverses the A/A sign in all four tested B4/B8/seed cases. The mechanism is unproven. Preserve full100 totals and outliers; no first-replay or estimated-bias subtraction is applied.

Balanced two-Graph forward/reverse-capture A/B deltas are-0.755/+0.025us (B4 seed101),-0.718/+0.061us (B4 seed202),-0.109/-0.156us (B8 seed101), and-1.874/-0.993us (B8 seed202). Thus the original sub-microsecond N8 gains must not be read as precise universal kernel improvements; B8 seed202 remains faster in both orders, and B8 seed101 is near the negative-control variation. The N8 commit is an isolated local checkpoint; no service change is made. Future small-gain decisions require balanced capture order as well as replay order. Sources: `analysis/ldmatrix_timing_controls.json`, `docs/ldmatrix_stage_interaction.md`.

## Complete-call results

Qwen shape H4096/I1024/E512/top-k10, EP8. Each Graph includes pre-dispatch and Mega. Warm 10, replay continuously 100 times, then synchronize; report Event total/100 and wall total/100 separately. Nine forward/reverse blocks alternate variants with identical input, weights, routing and symmetric workspace. Aggregate maximum rank per block, then median. The selector fixture's four CPU and actual JIT instruction bodies match independently exercised packages. Variant and captured-Graph outputs are bitwise equal.

| Route/seed | Tokens/rank | Control Event/wall, us | N8 Event/wall, us | Paired Event median delta, us |
|---|---:|---:|---:|---:|
| Random 101 | 4 | 86.833/87.084 | 86.173/86.406 | -0.690 |
| Random 101 | 8 | 123.936/124.286 | 123.633/123.861 | -0.259 |
| Random 202 | 4 | 94.431/94.661 | 93.508/93.735 | -0.797 |
| Random 202 | 8 | 123.962/124.182 | 122.179/122.408 | -1.830 |
| Random 303 | 4 | 87.951/88.200 | 87.452/87.714 | -0.590 |
| Random 303 | 8 | 123.245/123.455 | 122.059/122.290 | -1.232 |
| Hot 101 | 4 | 68.498/68.722 | 68.724/68.944 | +0.122 |
| Hot 101 | 8 | 97.609/97.824 | 98.194/98.543 | +0.461 |

A median of paired differences is not a difference of medians. The second hot comparison has paired Event/wall deltas +0.011/+0.077 us at B4 and +0.454/+0.452 us at B8. The original retention decision accepted this small dense-route tradeoff; the capture-order follow-up qualifies the size and repeatability of the sparse improvement. Sources: `analysis/ldmatrix_n8_pair_evidence.json`, `runs/ldmatrix_n8_pair_hot_repeat_followup/result.json`.

DeepEP + DeepGEMM seed 101 Event/wall is 222.472/222.692 us at B4 and 309.248/309.508 us at B8. It uses the same signed INT4 integers expanded exactly to FP8 outside timing, storing 1 B/weight versus Mega's 0.5 B, and N128-shared K128 scales required by the masked FP8 GEMM. This is not an INT4-storage baseline. Relative L2 is 0.015219094/0.016012818, below unchanged 0.03 tolerance. Independent FP32 tests separately exercise arbitrary per-channel scales with tolerance 0.015.

Formal editable-path verification passes original ten routing cases and 2,560 generation replays. Six freshly generated formal instruction bodies match the qualified candidate, with zero stack/local memory. Independent-process Event/wall is 86.524/86.748 us and 124.042/124.805 us; adjacent parent is 86.563/86.784 us and 125.223/125.439 us. B4 is neutral in this check; same-process evidence above is subject to the capture-order qualification. Sources: `analysis/ldmatrix_n8_staged_sass.json`, `runs/ldmatrix_n8_staged_{bench,old_control}/result.json`.

## Numerical limits

Original random/hot/masked/empty/uneven B4/B8 cases, same-Graph route switching, generic FP8/MXFP4 and 2,560 generation replays pass. Generations include B16, alternating banks and rotating 2 ms rank delays. Four exercised generic templates remain instruction-identical to the parent. Native SHA256 remains `11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578`.

**Expanded checkpoint-ramp tests reveal an inherited failure.** Uneven B4/B8 on rank 3 after negating input and changing expert IDs has relative L2 0.01819569/0.01819661, above the original 0.015 threshold. Parent and trial fail identically. A separate same-process diagnostic proves bitwise variant equality, finite outputs, exact expert counts and repeat equality across all ten ramp cases; all eight eager/captured instruction bodies match independent references. This diagnostic does not convert the original failure into a pass. Sources: screens 165–167, `analysis/ldmatrix_n8_ramp_pair_outputs.json`, `analysis/ldmatrix_n8_ramp_pair_resources.json`.

The prior hot-B17 repeat-equality issue also remains unresolved: 2/7 rank-replays differed by at most 0.00390625, with finite outputs, exact stats and maximum relative L2 0.008357267. Source: `analysis/counts_boundary_audit.json`. No tolerance is relaxed and no universal bitwise-repeatability claim is made.

## NCU and bandwidth

NCU 2025.2.1, `--clock-control base --cache-control none`, same Graph and warm 10. Collect exactly three main kernels on rank 4, with seven uninjected peers; exclude only the explicit prime. This is a rank-local diagnostic, not an eight-rank utilization average. The lean metric set contains duration, DRAM read/write bytes and DRAM utilization. All profiled instruction bodies match the independently timed sources.

| Bound/variant | Three main durations, us | Three DRAM utilizations, % |
|---|---|---|
| B4 parent | 89.728/89.248/87.712 | 71.140/71.566/72.764 |
| B4 N8 | 89.440/88.096/87.104 | 71.439/72.539/73.282 |
| B8 parent | 126.688/126.528/126.912 | 78.817/78.852/78.619 |
| B8 N8 | 126.144/125.760/124.608 | 79.215/79.439/80.132 |

N8 B4 reads 213.83–214.04 MB; B8 reads 334.47–334.65 MB. One over-80% sample does not establish stable 80%. Earlier all-bucket captures include unexplained 312–316 us main samples; those reports remain archived and no sample is discarded. Source: `analysis/ldmatrix_n8_lean_ncu.json` and raw `profile/int4-b48-ldmatrix-n8-lean-*` reports.

Useful logical weight+scale MBU uses 6,684,672 B per active expert and the requested 3.35 TB/s normalization. Actual seed 101 average active-expert counts are 29.125/45.875; rank 4 has 34/53. Using the original seed101 N8 timing table above, B4/B8 useful MBU is67.44%/74.04%. This rank-average logical metric differs from rank-local DRAM counters because scales can hit L2 and rank loads differ. NVML reports NVIDIA L20Y, SM90/132 SMs; H800 branding remains unverified.

## Subsequent rejected controls

The current N8 checkpoint remains unchanged after two new isolated loops. Both preserve native ABI, quantization, original accuracy thresholds and B4/generic instruction bodies. Every candidate passes ten original route cases and2560 generation replays. Actual JIT bodies match preflight without bounded-path spills.

| B8 control | Event/wall, us | Adjacent retained Event, us |
|---|---:|---:|
| Paired barriers, separate16KiB copies |126.834/127.428|124.066–124.235|
| Paired barriers, one32KiB copy |125.637/125.953|124.066–124.235|
| Direct global scales, late reads |125.196/125.451|124.172–124.755|
| Direct global scales, early reads |125.628/125.851|124.172–124.755|

These are independent-process screening results, not paired gains. All four are slower and remain unretained. Sources: `analysis/ldmatrix_bulk_pair_evidence.json`, `analysis/ldmatrix_direct_sf_evidence.json`. Next directions are recorded in `docs/next_directions_20261211.md`.

## Current N8 phase diagnosis

Screen175 records current-kernel envelopes with both Graph capture orders and separately timed probe-on/off controls. B8 rank4 last math is114.336/114.144us after its post-PDL anchor; last barrier exit is117.632/117.504us, giving3.296/3.360us that includes CTA/peer skew. L1 and L2 already overlap. Combine ends at store issue. These instrumented, overlapping observations are not an additive full-call decomposition or a new speedup. Output equality, DeepEP checks and actual/preflight SASS audits pass. See `docs/n8_phase_envelopes.md` for overhead and all qualifications.

## Reproduce

Use the matching editable staging layout under `build/editable`; the `deep_gemm` public initializer comes from `sgl_deep_gemm/__init__.py`. No global installation is required.

```bash
source /opt/sglang-cu130/bin/activate
export LD_LIBRARY_PATH=/opt/sglang-cu130/compat:/opt/sglang-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
export PYTHONPATH="$PWD/build/editable${PYTHONPATH:+:$PYTHONPATH}"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_sm90_int4_mega_moe.py \
  --tokens 4 8 --routes random hot masked empty uneven
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_barrier_generations.py --tokens 4 8
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/bench_b48.py \
  --tokens 4 8 --repeats 9 --iterations 100 --seed 101 --output result.json
```

The expanded ramp failure reproduces with `B48_WEIGHT_PATTERN=ramp B48_CHECKPOINT_PACKING=1` and `test_offset_extremes.py --tokens 4 8 --routes uneven`. Preserve the failure and original threshold when evaluating later changes.
