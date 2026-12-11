# SM90 INT4 × FP8 Mega MoE B4/B8 — head/barrier checkpoint

**The target remains unmet.** The formal adjacent pair measures B4/B8 complete-call Event 88.273/125.056 us, wall 88.504/125.279 us. B8 is 8.806 us above 116.25 us. All three B8 NCU DRAM samples are 76.566/78.122/78.244%, below 80%.

Retained commit **e902d3d9b7069c22c91b4aa50366c60f1676d81d** builds on c406966e8168981ec8a3fc471836d4082112b99e in the isolated `codex/sm90-int4-b48-throughput` checkout at `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`. Its commit is recorded in analysis/head_last_retained_commit.json. The owning dev checkout, global installation and decode service are unchanged by this loop. These are synthetic operator results, not a new serving TPOT comparison.

## Implementation and measurement

The bounded INT4 route uses CTA0's source-slot counters directly as the expert histogram, removing its duplicate count pass. A last-CTA acquire/release arrival chain publishes rank completion after all math scatters. It preserves the alternating NVLink signal generations, system acquire waits, CTA joins, dispatch cleanup and TMA-store drain. Static 512-byte combine ownership and all earlier q+8/WGMMA-correction, scale and occupied-row optimizations remain. No prepared-weight format, numerical precision, native ABI or routing contract changes.

Shape H4096/I1024/E512/top-k10/EP8; one Graph includes pre-dispatch and Mega. Warm 10; replay 100 continuously; synchronize after the block. Wall/100 and Event/100 are measured independently. Nine alternating blocks with DeepEP+DeepGEMM take the maximum rank time, then the median across blocks. The table uses the formal adjacent pair, seed101, not the fastest sample.

|Tokens/rank|c406966 Event/wall, us|New Event/wall, us|Event reduction|DeepEP+DeepGEMM Event/wall, us|Useful weight+scale MBU|
|---|---|---|---|---|---|
|4|90.038/90.255|88.273/88.504|1.96%|221.222/221.444|65.84%|
|8|127.033/127.282|125.056/125.279|1.56%|308.383/308.681|73.20%|

Three exact-clean routing seeds reproduce B4 reductions 1.541–1.700 us and B8 reductions 1.211–1.653 us. Hot-route reductions are 1.952/2.228 us. [Formal old](runs/head_last_staged_old/result.json), [formal new](runs/head_last_staged_new/result.json), [all cross-seed comparisons](analysis/head_last_profile_sequence.json), [previous checkpoint and measurements](docs/checkpoint_c406966.md).

The reference expands the same signed INT4 integers into exact FP8 before timing, stores one byte per weight and uses N128-shared K128 weight scales. Mega uses half a byte. Independent correctness tests cover arbitrary per-channel K128 scales. Useful MBU uses average active experts 29.125/45.875, 6,291,456 packed-weight bytes plus 393,216 FP32-scale bytes per expert, and the requested 3.35 TB/s denominator. This logical byte count includes scales that can hit L2; it is not actual DRAM traffic. It differs from rank4 hardware DRAM throughput. NVML reports NVIDIA L20Y, SM90/132 SMs; this is not a verified H800 identity.

## Correctness and qualifications

The exact clean candidate passes all ten B4/B8 random/hot/masked/empty/uneven tests, generic FP8/MXFP4, and 2560 repeated Graph calls across route/generation transitions, B4/B8/B16 and rotating 2 ms rank delays. The formal staged package repeats that 2560-call stress successfully. DeepEP+DeepGEMM relative L2 stays 0.015219094/0.016012818 for seed101, with tolerance 0.03. Independent-reference tolerance remains 0.015. Six newly compiled formal cubins have identical function-body SASS to validated clean counterparts, zero stack/local instructions; target launch uses 168 registers. The native extension SHA256 remains 11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578.

**The original extended boundary test has a preserved failure:** hot B17 output was numerically correct but not bitwise identical on a later replay. Repeating the full boundary order six times reproduces this in both c406966 and the candidate (6/7 nonidentical rank-replays). All 60 cases per implementation remain finite, have exact routing counts and relative L2 at most 0.008357267. Both affected non-small template bodies are instruction-identical. This is a pre-existing generic-path bitwise determinism limitation; no acceptance tolerance was relaxed. Its underlying cause is not established. [Audit and original failure](analysis/boundary_repeat_audit.json), [formal SASS](analysis/head_last_staged_sass.json), [generation stress](runs/head_last_staged_generations/output.log).

## NCU comparison

NCU2025.2.1: `--clock-control base --cache-control none`, same Graph, warm10, exactly three main kernels on injected rank4 and seven ordinary peers. Include every main sample; exclude only the explicit profiler prime. Rank4 is the busiest seed101 rank, not an eight-rank-average counter.

|Case|Three main durations, us|Three DRAM values, %|Read range, MB|
|---|---|---|---|
|B4 control|91.776/92.352/93.184|69.562/69.116/68.514|213.788–213.832|
|B4 clean|91.648/90.400/91.872|69.687/70.611/69.481|213.795–213.835|
|B8 control|132.096/129.152/129.152|75.543/77.246/77.257|334.209–334.275|
|B8 clean|130.336/127.744/127.584|76.566/78.122/78.244|334.278–334.294|

Counter-derived SM frequency is 1.422–1.464 GHz; DRAM is 2.617–2.619 GHz. B8 new/control traffic is similar, unlike an earlier capture pair. No keepalive workers were observed in these four captures; 0.5 s telemetry does not establish exact absence of interference. All source, commands, raw .ncu-rep files, counters and telemetry are archived. [NCU samples and clocks](analysis/head_last_ncu.json).

## Optimization history and next work

Phase envelopes identified a roughly 6.3 us front section and a 4.3 us last-math-to-barrier tail on the prior B8 rank4 trace. Direct histogram publication and last-CTA completion are the only promoted changes from this loop. Nonzero-only count stores and all-CTA known-generation waits did not establish an additional B8 benefit. Six phase-specific deeper B rings also regressed. [Head/barrier screens](docs/head_barrier_screens.md), [phase diagnostic](docs/phase_envelopes.md), [depth rejections](docs/l2_depth_results.md), [all earlier work](docs/baseline_notes.md).

The following candidates remain isolated; none is part of e902d3d9. Full-call measurements use the same warm10/continuous100 protocol. Sub-percent differences are not treated as established gains without tighter controls.

|Follow-up|Observed result|Decision/evidence|
|---|---|---|
|Half-ready B transport / overlap|B8 125.766 /125.772us versus125.116us control|Rejected; [transport](docs/half_b_transport.md)|
|Persist FP32 scale slab in L2|B8 126.436us versus125.172us control; reads still near334MB|Rejected; [cache/traffic correction](docs/scale_cache.md)|
|Earlier count-ready publication|Mixed cross-seed signs, including B4 +0.659us|Rejected; [ready flags](docs/early_count_publication.md)|
|Matched PDL off|B4/B8 +0.642/+0.446us versus adjacent control|Rejected; [PDL](docs/pdl_control.md)|
|Independent packed-B half credits|B8 126.094us versus125.108us; hot B8 104.282us|Rejected; [half credits](docs/half_b_credits.md)|
|Omit four unused descriptor prefetches|B8 only0.070us faster (0.056%), B4 regresses|Rejected; [descriptor audit](docs/pruned_descriptors.md)|
|One prologue WG barrier|Same-process B4 regressions; B8 mixed paired signs|Rejected; [prologue](docs/single_prologue_barrier.md)|
|Reuse CTA receive-count sums|Valid same-process paired gains: B4 0.231–0.587us, B8 0.565–1.528us across three seeds|Pending generic/NCU qualification; [count cache](docs/shared_recv_counts.md)|

The first same-process fixture passes numerical checks but fails its instruction-identity gate: only the counts cubins match their independent counterparts; control/prologue cubins differ. Every screen121 run carries INVALID.txt and is excluded from performance acceptance. The v2 fixture passes all six B4/B8 CPU checks and all six actual JIT instruction checks. All four same-process jobs pass numerical/bitwise validation. It compares separately captured Graphs on identical weights, inputs and the same symmetric buffer. [Fixture design and qualification](docs/head_same_process.md).

The80% /116.25us target remains active and unmet. No follow-up serving comparison, global installation or owner-checkout change has been made.
