> 接手入口：[完整交接文档](HANDOFF.md)。包含提交链、历史探索、复现步骤、已知失败与暂停状态。

# SM90 INT4 × FP8 Mega MoE: Lossless Signed-MAD 1-CTA 8-Stage Pipeline

**The stable 80% DRAM / 116.25 us B8 target remains unmet under lossless precision, while the inherited checkpoint-ramp numerical failure is resolved.** After permanently removing the `q+8` offset + Tensor Core negative-bias WGMMA (`Σ(q+8)a - 8Σa`) path, the retained 1-CTA 8-stage all-register architecture achieves `86.656/86.927 us` Event/wall at B4 and `124.181/124.450 us` at B8 on independent formal seed 101 (`121.062–124.240 us` across paired B8 random seeds 101/202/303), improving over the lossless signed-MAD baseline by `-1.35 to -2.08 us` at B4 and `-1.70 to -3.22 us` at B8 with **100% bitwise-equal BF16 outputs** across all 16 forward/reverse CUDA Graph capture pairs, and raising Rank-4 base-clock NCU B8 DRAM utilization from `72.430/73.988/73.781%` to `78.935/79.460/79.351%`.

Development is in `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`, branch `codex/sm90-int4-b48-throughput` (parent `a57c6e80aef378e4c9c96ebf4acd0ba3e9e087c3`). The owner `dev` checkout (`cc0f53ee`), global `/opt/sglang-cu130` installation and decode service are untouched. Editable native binary SHA256 is `d3e42bfe35771ede9b373cf46ec4154027b8f082aaa80e4226cfb2d0d07f222b`. Evidence is archived under `resume_20261211/step4_evidence/`.

## Architecture & Lossless Precision Restoration

1. **Removal of `q+8` Offset + Tensor Core Negative-Bias WGMMA**:
   `deep_gemm/mega/int4.py`, `sm90_int4_decode.cuh` and `sm90_fp8_fp4_mega_moe.cuh` revert exclusively to lossless signed-MAD (`mad.lo.u32 %0, %1, 121, %2`) E4M3 decoding (`q / 512`), eliminating the auxiliary `-8 * Σa` WGMMA bias subtraction that altered FP32 accumulation order. All previously failing `B48_WEIGHT_PATTERN=ramp B48_CHECKPOINT_PACKING=1` uneven B4/B8 cases now pass (`relative L2 = 0.01156 < 0.015`, down from `0.01820`).
2. **1-CTA (132 CTAs) 8-Stage (`128 KiB` Weight Ring/SM) All-Register Pipeline**:
   In the bounded small-decode geometry (`H=4096, I=1024, E=512, top-k=10, EP=8, num_tokens_bound <= 16`), reclaiming unused `64 KiB` `smem_expanded_b` + `24 KiB` `smem_cd` + `6.5 KiB` `smem_sfa` via 16-row M-subtiling (`N8`/`N16` double-buffered register-A SwapAB with `ldmatrix.sync.aligned.m8n8.x4.shared.b16` on `N8`) expands pipeline depth from 4/6 stages to **8 stages on both B4 (dynamic L1) and B8 (static L1)** within `175,896 B` SMEM/CTA (`224` math registers, `REG:168 STACK:0 LOCAL:0` across all compiled cubins) and compact `512 B`-slice Combine staging.
3. **Deferred L1 TMA Store Drain & Split-Phase CD Release**:
   Warp 0 overlaps `tma_store_wait<0>()` and L2 arrival-mask publication with the next L1 tile's `k_block 0` WGMMA issue (flushing immediately upon entering `Linear2` or `TILES_DONE`), removing post-L1 store drain stalls from the critical path.
4. **8-SM Parallel Per-Peer Routing Head & 64-Thread Recv-Count Reduction**:
   `SM 0..7` partition remote peer ranks 1:1 during `int4_head_only` routing, issuing NVLink source-index writes, coalesced 64-expert `recv_count` stores and per-peer `hll_count_flag` `.sys` releases in 8-way parallel, while all 64 dispatch threads sum `int4_recv_counts` in a single pass and `if constexpr` prunes dead non-head grid-sync branches.
5. **Early Outgoing PDL Overlap & Pad-Slot Folding in `sm90_mega_moe_pre_dispatch`**:
   `cudaTriggerProgrammaticLaunchCompletion()` fires immediately after `cudaGridDependencySynchronize()` so `fp8_int4_mega_moe` CTA initialization overlaps `pre_dispatch` BF16-to-FP8 quantization, while `<= 512` padding slots fold into block 0 without launching an extra pad CTA. Exact `absmax / 448.0f` scaling and IEEE-754 normal `div.rn.ftz.f32` L1 reciprocal preserve bitwise-identical outputs.

## Complete-Call Balanced Two-Graph Forward/Reverse Capture Results

Qwen3.5-397B-A17B routed shape (`H4096/I1024/E512/top-k10, EP8, capacity 16`). Each Graph captures `mega_moe_pre_dispatch_sm90` + `fp8_int4_mega_moe`. Warm 10, continuous 100 replays, 10 balanced forward/reverse replay blocks per run, evaluated in **both** `control_then_trial` and `trial_then_control` Graph capture orders inside one dual-selector fixture (`resume_20261211/step4_evidence/phase2_paired_summary.json`). Control is the lossless signed-MAD baseline (`cand_signed_mad_base`, 6-stage B4 / 4-stage B8). Every eager and captured-Graph output is **bitwise identical (`max_abs_diff = 0.0`)** across all 8 ranks.

| Route / Seed | B | Capture Order | Lossless Control Event/wall, us | 1-CTA 8-Stage Event/wall, us | Paired Event/wall median delta, us | DeepEP+DeepGEMM rel_l2 |
|---|---:|---|---:|---:|---:|---:|
| Random 101 | 4 | `control_then_trial` | 88.254 / 88.484 | 86.900 / 87.128 | -1.352 / -1.339 | 0.015088 |
| Random 101 | 4 | `trial_then_control` | 88.002 / 88.221 | 86.042 / 86.259 | -1.947 / -1.957 | 0.015088 |
| Random 101 | 8 | `control_then_trial` | 126.018 / 126.235 | 124.240 / 124.470 | -1.769 / -1.752 | 0.016083 |
| Random 101 | 8 | `trial_then_control` | 125.813 / 126.038 | 124.124 / 124.362 | -1.705 / -1.691 | 0.016083 |
| Random 202 | 4 | `control_then_trial` | 95.062 / 95.350 | 93.432 / 93.716 | -1.508 / -1.540 | 0.017063 |
| Random 202 | 4 | `trial_then_control` | 95.105 / 95.389 | 93.046 / 93.290 | -2.085 / -2.133 | 0.017063 |
| Random 202 | 8 | `control_then_trial` | 124.771 / 125.098 | 122.078 / 122.311 | -2.687 / -2.677 | 0.016938 |
| Random 202 | 8 | `trial_then_control` | 125.151 / 125.427 | 122.187 / 122.535 | -3.069 / -2.989 | 0.016938 |
| Random 303 | 4 | `control_then_trial` | 88.830 / 89.062 | 87.328 / 87.542 | -1.461 / -1.468 | 0.018679 |
| Random 303 | 4 | `trial_then_control` | 88.968 / 89.198 | 87.302 / 87.534 | -1.668 / -1.667 | 0.018679 |
| Random 303 | 8 | `control_then_trial` | 124.265 / 124.485 | 121.062 / 121.287 | -3.150 / -3.156 | 0.016160 |
| Random 303 | 8 | `trial_then_control` | 124.400 / 124.869 | 121.085 / 121.352 | -3.222 / -3.273 | 0.016160 |
| Hot 101 | 4 | `control_then_trial` | 68.921 / 69.153 | 81.013 / 81.246 | +12.195 / +12.206 | 0.016864 |
| Hot 101 | 4 | `trial_then_control` | 69.535 / 69.785 | 80.968 / 81.215 | +11.629 / +11.632 | 0.016864 |
| Hot 101 | 8 | `control_then_trial` | 97.274 / 97.514 | 135.047 / 135.329 | +37.601 / +37.659 | 0.015654 |
| Hot 101 | 8 | `trial_then_control` | 97.626 / 97.847 | 135.330 / 135.631 | +37.552 / +37.552 | 0.015654 |

**Hot-route qualification**: On synthetic all-ranks-to-10-experts `Hot 101` (`valid_m = 32` at B4, `64` at B8), 16-row M-subtiling re-streams expert weights across 2 (B4) or 4 (B8) `N16` subtiles rather than invoking the dense shared-operand fallback (`+11.9 us` B4, `+37.6 us` B8 vs 64-row staging, while remaining `2.28x–2.73x` faster than FP8-expanded DeepEP + DeepGEMM at `221.6 / 308.8 us` and bitwise identical). Ablating 32-row subtiling (`N8/N16/N32`) recovered `Hot 101` to `67.75 / 104.91 us` but added `+0.6–0.8 us` icache overhead on sparse random B8, so 16-row subtiling is retained for the target sparse decode workload.

## Numerical, Boundary & Regression Verification

All gates pass with original thresholds (`< 0.015` vs independent FP32 reference, `< 0.03` vs FP8-expanded DeepEP + DeepGEMM, exact cumulative expert receive counts, `STACK:0` and `LOCAL:0` across all 10 compiled cubins):
- `sgl_deep_gemm/tests/test_sm90_int4_weights.py`: 7/7 CPU packing and roundtrip tests pass.
- `test_sm90_int4_mega_moe.py --tokens 1 2 4 8 16 --routes random hot masked empty uneven`: 25/25 small-decode cases pass; non-small fallback `--tokens 17 32` also passes across all 5 routes.
- `test_offset_extremes.py --tokens 1 2 4 8 16 --routes random hot masked empty uneven`: all 125 endpoint cases (`zero`, `minus8`, `plus7`, `ramp`, and `ramp` with `B48_CHECKPOINT_PACKING=1`) pass (`rc=0`).
- `test_route_switch.py --tokens 4 8` and `test_barrier_generations.py --tokens 4 8 --replays 128` (2,560 replays with rotating 2 ms rank delays and B16 transitions): pass (`rc=0`).
- `harness/test_generic_formats.py --tokens 1 2 4 8 16` for both `FP8` and `MXFP4`: 50/50 cases pass (`rc=0`).

## Rank-4 Single-Rank NCU & Physical Ceiling Accounting

NCU 2025.2.1, `--clock-control base --cache-control none`, pre-warmed `-lineinfo` cache (`STACK:0, LOCAL:0`), 1 prime + 10 Graph warmups + 3 main `sm90_fp8_fp4_mega_moe_impl` launches on Rank 4 with 7 uninjected peers (`resume_20261211/step4_evidence/phase3_ncu_summary.json`):

| Bound / Variant | Three main durations, us | Three DRAM utilizations, % | DRAM Read MB |
|---|---|---|---|
| B4 lossless baseline (`cand_signed_mad_base`) | 99.008 / 95.488 / 96.512 | 64.574 / 66.972 / 66.192 | 214.12 / 214.15 / 213.97 |
| B4 1-CTA 8-Stage (`retained`) | 87.904 / 87.200 / 87.712 | 72.657 / 73.366 / 72.866 | 213.99 / 214.12 / 213.96 |
| B8 lossless baseline (`cand_signed_mad_base`) | 137.728 / 134.848 / 135.168 | 72.430 / 73.988 / 73.781 | 334.16 / 334.14 / 334.05 |
| B8 1-CTA 8-Stage (`retained`) | 126.592 / 125.664 / 125.856 | 78.935 / 79.460 / 79.351 | 334.67 / 334.44 / 334.46 |

Removing `q+8` exposed signed-MAD ALU stalls in the 4/6-stage baseline at locked base SM clocks (`72.43–73.99%` B8 DRAM); doubling the weight pipeline to 8 stages (`128 KiB`/SM) + deferred L1 TMA stores + 8-SM parallel head recovers **`+5.85` percentage points (`-9.92 us`) on B8** and **`+7.05` percentage points (`-9.40 us`) on B4**. On seed 101 Rank 4 (`53` active local experts = `334.5 MB` DRAM reads vs `45.875` rank-average experts), the pure 132-CTA weight-only TMA diagnostic (`docs/weight_read_ceiling.md`) already requires `111.30 us` (`112.83 us` base-clock NCU = `88.19%` DRAM of `3.35 TB/s`) before scales, NVLink dispatch pull (`~4.5 us`), post-GEMM NVLink `.sys` barrier (`~3.3 us`) and Combine (`~1.3 us`), placing the 53-expert Rank-4 floor near `~120–121 us`. Consequently, Rank-4 NCU (`78.94–79.46%`) and complete-call B8 latency (`121.06–124.24 us`) approach that physical envelope without crossing `>= 80.0%` across all three samples or `116.25 us`.

## Rejected Ablations (2026-12-11)

All ablated candidates were built and audited in `resume_20261211/` with `STACK:0, LOCAL:0` and full correctness/2,560-generation passes:
- **2-CTA `BN256` (`264` CTAs = 2 CTAs/SM, `cand_bn256_2cta`)**: Achieved verified 2-block occupancy (`97,496 B` SMEM/CTA, `32 + 2×104 = 240` regs matching `REG:80` launch pool), but B8 Event regressed by `+0.75 to +2.28 us` (`125.05–127.75 us`) because doubling CTAs expanded 53-expert L2 wave-quantization tail loss from `9.0%` (`6.42 -> 7` waves) to `24.5%` (`3.21 -> 4` waves).
- **In-loop `mbarrier.test_wait` lookahead (`cand_1cta_s8_v2_testwait`)**: `+1.0–1.2 us` polling/divergence overhead on random B8.
- **Atomic-free 8-warp L1 amax + 20 KiB disjoint double-buffered L2 (`cand_1cta_s8_v4`)**: Neutral on B4 (`89.12 us` 3-seed mean) and `+0.18 us` slower on B8 (`122.61 vs 122.43 us` 3-seed mean).
- **Pre-`release_empty_stage` `QGMMA || LDSM` lookahead & B8 dynamic L1 (`cand_1cta_s8_v5_overlap`, `v5_overlap_dynl1`)**: Holding 2 stages across `warpgroup_wait<0>()` delayed stage release (`126.82–128.77 us` B8 NCU, `77.54–78.71%` DRAM), and B8 dynamic L1 added `+1.0–1.6 us` global ticket contention.

## Reproduce

```bash
source /opt/sglang-cu130/bin/activate
export LD_LIBRARY_PATH=/opt/sglang-cu130/compat:/opt/sglang-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
export PYTHONPATH="$PWD/build/editable${PYTHONPATH:+:$PYTHONPATH}"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_sm90_int4_mega_moe.py \
  --tokens 1 2 4 8 16 --routes random hot masked empty uneven
B48_WEIGHT_PATTERN=ramp B48_CHECKPOINT_PACKING=1 \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_offset_extremes.py \
  --tokens 4 8 --routes random hot masked empty uneven
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/test_barrier_generations.py --tokens 4 8 --replays 128
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tests/experimental/sm90_int4_b48/bench_b48.py \
  --tokens 4 8 --repeats 9 --iterations 100 --seed 101 --output result.json
```
