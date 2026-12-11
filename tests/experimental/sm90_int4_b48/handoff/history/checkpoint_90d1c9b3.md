# SM90 INT4 × FP8 Mega MoE B4/B8 — receive-count reuse

**The target remains unmet.** The validated same-process seed101 comparison measures B4/B8 complete-call Event 87.625/124.448 us and wall 87.845/124.662 us. B8 is 8.198 us above116.25 us. All three B8 NCU DRAM samples are77.857/79.102/79.040%, below80%.

The current increment builds on e902d3d9b7069c22c91b4aa50366c60f1676d81d in the isolated `codex/sm90-int4-b48-throughput` checkout at `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`. Retained commit **90d1c9b3c4930b4f97f328f7d7cf6d36a2463304** and its gates are recorded in `analysis/counts_retained_commit.json`. The owner dev checkout, global installation and decode service are unchanged. These are synthetic operator results, not a new serving TPOT comparison.

Evidence paths are relative to the outer experiment workspace. Historical e902 measurements are preserved in `docs/checkpoint_e902d3d9.md`.

## Implementation and measurement

Each bounded-INT4 CTA now computes the exact64 expert receive-count sums once, then shares them with both dispatch warps and the B loader. The existing unused512-byte scale scratch holds64 sums plus a ready word; CTA release/acquire orders publication. Existing system count acquires, dispatcher joins, double-buffered generation cleanup and numerical arithmetic remain. Other formats use the original scheduler path. No weight format, precision, native ABI or host configuration changes.

Shape H4096/I1024/E512/top-k10/EP8. Each Mega Graph includes pre-dispatch and Mega. Warm10; replay100 continuously; synchronize after the block; independently record wall/100 and Event/100. Nine forward/reverse blocks alternate variants on identical inputs, weights, routes and the same symmetric buffer in one process. Take maximum rank, then median across blocks. Fixture v2 uses complete independent headers; all six CPU and actual-JIT cubins match their corresponding independent function-body SASS. Fixture v1 failed that identity gate and remains explicitly excluded.

|Tokens/rank|e902 control Event/wall, us|Counts Event/wall, us|Paired block median Event reduction, us|DeepEP+DeepGEMM Event/wall, us|Useful weight+scale MBU|
|---|---|---|---|---|---|
|4|88.109/88.379|87.625/87.845|0.543|221.922/222.157|66.32%|
|8|125.079/125.295|124.448/124.662|0.565|308.632/308.922|73.56%|

Across three seeds, paired Event reductions are0.231–0.587 us for B4 and0.565–1.528 us for B8; paired wall reductions also remain positive. B4 wins9/9 blocks per seed; B8 wins9/9,8/9,8/9. Hot-route paired reductions are0.362/1.750 us. Differences of medians and medians of paired differences are different statistics. Sources: `analysis/head_pair_v2_evidence.json`, `docs/head_same_process.md`.

**Independent-process controls are mixed and preserved:** the formal staged pair gives B4 old/new88.605/88.075 us and B8 old/new125.199/125.267 us (Event). Its wall values are88.846/88.299 and125.455/125.503 us. Initial independent screening also showed a small B8 regression. Acceptance relies on the repeated, instruction-verified same-process controls above, not on selecting favorable independent samples. All six formal staged cubins match the validated independent counts package exactly. Sources: `runs/counts_staged_{old,new}/result.json`, `analysis/counts_staged_sass.json`.

The DeepEP reference expands identical signed INT4 integers into exact FP8 before timing, stores one byte per weight, and uses N128-shared K128 scales. Mega uses half a byte. Independent-reference tests also cover arbitrary per-channel K128 scales. Useful MBU uses average active experts29.125/45.875,6,291,456 packed-weight bytes plus393,216 FP32-scale bytes per expert and the requested3.35 TB/s denominator. Scales can hit L2, so these logical bytes are not hardware DRAM traffic. NVML identifies NVIDIA L20Y, SM90/132 SMs; H800 branding is not verified.

## Correctness and qualifications

B4/B8 random/hot/masked/empty/uneven, route transitions, generic FP8/MXFP4 and2560 generation-stress calls pass. Stress includes B4/B8/B16, route changes and rotating2 ms rank delays; the formal staged package repeats it successfully. Same-process outputs are bitwise equal between variants. DeepEP+DeepGEMM relative L2 is0.015219094/0.016012818 for seed101; its tolerance remains0.03. The independent-reference tolerance remains0.015. Six newly compiled formal cubins match the validated candidate, have no stack/local-memory instructions; target launches use168 registers. Native SHA256 remains `11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578`.

**The original hot B17 repeat-equality failure remains unresolved and visible.** The latest six-cycle boundary audit has60 cases per version, finite outputs, exact stats and maximum relative L2 of0.008357267. Control/trial have2/7 nonidentical rank-replays, all hot B17 and maximum absolute difference≤0.00390625. This is numerical qualification, not an all-boundary bitwise pass. One non-small candidate template differs in instructions despite the disabled specialization; source scope and these numerical tests are separate evidence. No tolerance was relaxed. Sources: `analysis/counts_boundary_audit.json`, original `analysis/boundary_repeat_audit.json`, `runs/counts_staged_generations/output.log`.

## NCU comparison

NCU2025.2.1: `--clock-control base --cache-control none`, same Graph, warm10, exactly three main kernels on injected rank4 with seven ordinary peers. Every main sample is retained; only the explicit prime is excluded. Rank4 is the busiest seed101 rank, not an eight-rank-average counter.

|Case|Three main durations, us|Three DRAM values, %|Read range, MB|
|---|---|---|---|
|B4 e902|91.648/91.296/91.136|69.662/69.937/70.025|213.801–213.822|
|B4 counts|89.408/89.696/89.760|71.411/71.211/71.139|213.819–213.853|
|B8 e902|129.696/128.192/126.496|76.937/77.831/78.880|334.194–334.277|
|B8 counts|128.256/126.272/126.368|77.857/79.102/79.040|334.406–334.501|

Counter-derived SM clocks are1.423–1.456 GHz and DRAM clocks2.617–2.619 GHz. No keepalive workers were observed;0.5 s telemetry cannot prove zero interference. Raw reports, commands, all counters and clocks are archived under `profile/int4-b48-count-cache-{control,trial}-b{4,8}-r4-20261211`. Sources: `analysis/count_cache_ncu.json`, `analysis/count_cache_profile_sequence.json`.

## Optimization history and next work

Phase envelopes identified a roughly 6.3 us front section and a 4.3 us last-math-to-barrier tail on the prior B8 rank4 trace. Direct histogram publication, last-CTA completion and CTA receive-count reuse are the retained increments from this loop. Nonzero-only count stores and all-CTA known-generation waits did not establish an additional B8 benefit. Six phase-specific deeper B rings also regressed. [Head/barrier screens](docs/head_barrier_screens.md), [phase diagnostic](docs/phase_envelopes.md), [depth rejections](docs/l2_depth_results.md), [all earlier work](docs/baseline_notes.md).

The following follow-ups were screened after e902d3d9; only CTA receive-count reuse is accepted. Full-call measurements use the same warm10/continuous100 protocol. Sub-percent differences are not treated as established gains without tighter controls.

|Follow-up|Observed result|Decision/evidence|
|---|---|---|
|Half-ready B transport / overlap|B8 125.766 /125.772us versus125.116us control|Rejected; [transport](docs/half_b_transport.md)|
|Persist FP32 scale slab in L2|B8 126.436us versus125.172us control; reads still near334MB|Rejected; [cache/traffic correction](docs/scale_cache.md)|
|Earlier count-ready publication|Mixed cross-seed signs, including B4 +0.659us|Rejected; [ready flags](docs/early_count_publication.md)|
|Matched PDL off|B4/B8 +0.642/+0.446us versus adjacent control|Rejected; [PDL](docs/pdl_control.md)|
|Independent packed-B half credits|B8 126.094us versus125.108us; hot B8 104.282us|Rejected; [half credits](docs/half_b_credits.md)|
|Omit four unused descriptor prefetches|B8 only0.070us faster (0.056%), B4 regresses|Rejected; [descriptor audit](docs/pruned_descriptors.md)|
|One prologue WG barrier|Same-process B4 regressions; B8 mixed paired signs|Rejected; [prologue](docs/single_prologue_barrier.md)|
|Rank-wide count cache / acquire relay|B4/B8 regress in both variants|Rejected; [rank cache](docs/rank_recv_counts.md)|
|Dual-warp count aggregation / low32-bit loads|Dual-warp differences only0.146/0.064us; low32-bit regresses|Unproven/rejected; [CTA controls](docs/counts_parallel.md)|
|Cleanup count reuse / grouped completion|All three complete-call controls regress|Rejected; [completion controls](docs/completion_controls.md)|
|Reuse CTA receive-count sums|Valid same-process paired gains: B4 0.231–0.587us, B8 0.565–1.528us across three seeds|Generic/NCU/formal-source qualification completed; [count cache](docs/shared_recv_counts.md)|

The first same-process fixture passes numerical checks but fails its instruction-identity gate: only the counts cubins match their independent counterparts; control/prologue cubins differ. Every screen121 run carries INVALID.txt and is excluded from performance acceptance. The v2 fixture passes all six B4/B8 CPU checks and all six actual JIT instruction checks. All four same-process jobs pass numerical/bitwise validation. It compares separately captured Graphs on identical weights, inputs and the same symmetric buffer. [Fixture design and qualification](docs/head_same_process.md).

The80% /116.25us target remains active and unmet. No follow-up serving comparison, global installation or owner-checkout change has been made.
