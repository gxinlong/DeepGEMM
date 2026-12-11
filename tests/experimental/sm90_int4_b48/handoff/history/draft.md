# SM90 INT4 Mega MoE B4/B8 optimization draft

## Contract

- Owning repo: `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM`.
- Baseline: `dade60a730920fa7e41cdadc2e0effbb378759aa` (MAD121 decoder).
- Qwen3.5 expert geometry: H4096, I1024, E512, top-k10, EP8; tokens/rank 4 and 8.
- Objective: B8 complete routed MoE latency <=116.25 us, or measured DRAM utilization >=80%; retain B4 improvements and avoid material B4 regressions.
- Correctness: compare identical integer weights/inputs/routes with DeepEP low-latency + DeepGEMM FP8; use the existing relative-L2 <0.03 bound and finite-output checks. Keep the independent per-channel-scale/empty-rank/CUDA-Graph regression tests.
- Timing: capture one complete routed call per CUDA Graph. Warm that graph 10 replays. Enqueue 100 consecutive replays, synchronize only at the end; record CUDA Event elapsed/100 and wall elapsed/100 on every rank, report slowest rank and repeat distributions.
- NCU: same captured graph and 10 warm replays, three selected main kernels per process; `--clock-control base --cache-control none` confirmed by user. Full + PM and source diagnostics, each collection in a fresh profile directory. Do not substitute EP1 proxy measurements for the EP8 objective.
- No model-serving restarts or unrelated repository edits. Candidates and unsuccessful experiments remain isolated. Only measured, correct improvements are eligible for commits.

## Baseline and unknowns

Prior B4/B8 medians (112.04/155.52 us) used a 100-call graph; they are historical context, not the new-method baseline. Prior EP1 diagnostics found barrier/mbarrier waits, 168 registers/thread, ~211.9 KiB shared memory/CTA, no spills and only ~4.5% Tensor Core activity. B4/B8 need fresh evidence.

The kernel reuses MXFP4 tile scheduling for exact INT4 decoding. Default decode is BM64/BN256, two math warpgroups, FP8 K128 scales, register-A swap. Candidate changes must preserve the paired gate/up scale group and arbitrary routing. More stages or smaller tiles can change shared-memory/occupancy limits and task dependency counts.

NCU multi-process replay of mutually communicating kernels needs coordinated replay. Verify capabilities of the installed 2025.2.1 tool before running multipass EP8 profiling. A timeout or unsupported collection mode is not evidence about the kernel.

## Ranked directions, pending fresh profile

1. Shorten producer/consumer waits and overlap INT4 decode/scale promotion with the next TMA stage. Preserve register fragment lifetime through WGMMA completion.
2. Tune stage count and TMA producer allocation. Compare traffic, stalls, registers and occupancy; do not reward increased redundant traffic merely for raising DRAM percent.
3. Tune the N tile / math warpgroups and low-token scheduling, preserving the K128 activation-scale contract and expert dependency publication.
4. Evaluate epilogue/shared-memory/barrier overhead and ready-task scheduling after the dominant mainloop costs are addressed.

## Promotion

Record every candidate's parent, exact patch, environment, errors, event/wall distributions and profiler paths. Recheck promising candidates in alternating baseline/candidate runs. A candidate must improve full-call time (not merely isolated instruction count), pass the stated correctness contract, and preserve other supported geometries or explicitly restrict its dispatch. Target completion requires the specified end-to-end timing or valid EP8 DRAM evidence, not an EP1 surrogate.
