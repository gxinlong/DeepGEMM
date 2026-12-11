# Executable plan

1. Snapshot `dade60a` into isolated packages inside `experiments/sm90_int4_b48_20261210`; reuse the installed Torch binding for the first JIT-header candidates. Pin all environment versions and source hashes.
2. Implement `harness/bench_b48.py` using the existing DeepEP+DeepGEMM reference and weight generator. Add `--mode bench|profile`, `--tokens 4|8`, configurable repeats, and one-call Graph capture. The profile mode uses a profiler API range after exactly ten warm graph replays and enqueues three measured graph replays.
3. Run baseline correctness and steady-state timing on all eight GPUs. Preserve each rank's event and wall measurements and actual active-expert counts.
4. Check installed NCU coordinated multi-process options. Use the valid mode that preserves all inter-rank dependencies and captures three main-kernel instances per rank. Collect full/PM and source data with the user-approved clock/cache flags. Inspect all captured instances, not only the first.
5. Write the baseline diagnosis before changing kernel behavior. Select one local change addressing a measured stall/traffic/resource cost. Create an isolated package with a unique JIT cache and manifest; never mutate an active candidate's code.
6. For every candidate: run correctness, then the identical sustained benchmark. Reject failures or material regressions; record evidence. Profile promising changes under the identical baseline protocol. Iterate through the ranked directions as findings warrant.
7. Confirm the best candidate in alternating repeated tests. Run the full INT4/FP8/MXFP4 regression set relevant to changed dispatch paths, including per-channel and zero scales, uneven ranks and graph replay. Commit only a scoped measured improvement to the original remote development branch; retain unsuccessful experiments separately.
8. Mirror reports, scripts, patches, raw JSON and NCU reports to the local DeepGEMM artifact directory. Report whether the exact target was reached, with separate wall/event/DRAM figures and limits.

## Command templates

```bash
source /opt/sglang-cu130/bin/activate
cd /tmp
PYTHONPATH=<candidate-package>:<repo>/sgl_deep_gemm/tests \
  DG_JIT_CACHE_DIR=<candidate-cache> \
  /opt/sglang-cu130/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  <experiment>/harness/bench_b48.py --mode bench --tokens 4 8 --repeats 9 --output <run>.json

# NCU launcher will specify the coordinated replay mode supported by 2025.2.1.
/opt/nvidia/nsight-compute/2025.2.1/ncu \
  --clock-control base --cache-control none --profile-from-start off \
  --kernel-name regex:sm90_fp8_fp4_mega_moe_impl --launch-count 3 \
  <coordinated launcher and profile harness>
```
