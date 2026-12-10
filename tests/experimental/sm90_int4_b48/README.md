# SM90 INT4 × FP8 Mega MoE B4/B8 — receive-count reuse

**The target remains unmet.** The validated same-process seed101 comparison measures B4/B8 complete-call Event 87.625/124.448 us and wall 87.845/124.662 us. B8 is 8.198 us above116.25 us. All three B8 NCU DRAM samples are77.857/79.102/79.040%, below80%.

The current increment builds on e902d3d9b7069c22c91b4aa50366c60f1676d81d in the isolated `codex/sm90-int4-b48-throughput` checkout at `slime_dev1:/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained`. Its final commit is recorded in `analysis/counts_retained_commit.json` after validation. The owner dev checkout, global installation and decode service are unchanged. These are synthetic operator results, not a new serving TPOT comparison.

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
