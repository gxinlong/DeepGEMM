# INT4 matrix-load experiment on the retained N256/K128 path

Status: private candidate. Initial correctness and independent-process throughput pass; exact-instruction same-process qualification is pending. No retention decision yet.

The retained register-A decoder loads four K32 words separately for each of four row parts. The existing packed layout already forms four8x8 matrices of16-bit raw elements. NVIDIA's [PTX ldmatrix documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-load-instruction-ldmatrix) specifies that `.x4` uses groups of eight lanes to supply row addresses, and four consecutive lanes receive a complete16-byte row. Each matrix has its own destination register. All lanes must execute the same instruction, and row addresses must have the required alignment.

For lane `l`, K32-group stride `G = BLOCK_N * 16` bytes and row base `W`, the address provider is `base + (l / 8) * G + (W + l % 8) * 16`. Destination register `g` must equal the scalar decoder's word at `base + g * G + (W + l / 4) * 16 + (l % 4) * 4`. `W` includes warpgroup/warp ownership and row part0/8/64/72. The load treats packed INT4 as raw bits; the q+8 or signed-MAD nibble decoding is unchanged. Fewer issued load instructions do not imply proportionally lower shared-memory traffic or latency.

## Independent mapping validation

`test_int4_ldmatrix_mapping.cu` compares every returned32-bit word against the scalar address mapping and verifies that every source word is visited exactly once. It covers N128/N256, two physical stage offsets, four input patterns and all eight GPUs. The64 cases pass, checking393216 words. The result is `analysis/int4_ldmatrix_mapping/result.json`; the compiler command and complete output are preserved beside it. This is a correctness/coverage check, not a speed measurement.

## Full-kernel candidate

`head_int4_ldmatrix` copies retained-equivalent `head_b4_dynamic_l1` (28210323). It adds a matrix-load helper to `sm90_int4_decode.cuh` and uses it only when `kINT4SmallDecode` is true. Generic INT4 and FP8/MXFP4 paths retain their scalar loads. The native binary, schedules, grid, shared-memory layout, opaque weights and K128 activation quantization are unchanged. In particular, this candidate does not use the rejected narrow-tile K64 algorithm.

Before executing the candidate, actual cached retained bounded templates are recompiled against its headers. The gate requires successful compilation, no C7514, zero stack/local instructions and emitted LDSM instructions. Screen158 then runs the original FP32 correctness harness,2560 generation replays, DeepEP+DeepGEMM complete-call throughput, hot routing and an adjacent retained control. Timing remains warm10, continuous100 replays, nine blocks, separate Event/wall values. No failed or slower result will be interpreted as a gain.

## Separate register probes

The initial three-CTA CPU probe fails topology assertions because it requests one dispatch warp and three loader warps. It establishes no register-pressure result. A separate v2 preserves the valid two-dispatch/two-loader topology and tests32 producer/128 math register budgets with a minimum-three-block launch bound. These probes do not have a validated shared-memory layout and never launch a main kernel. They are independent of the N256 matrix-load candidate.

## Initial full-call screen158

All five jobs exit0. Original K128 FP32 correctness passes ten route/token cases, and generation stress passes2560 replays. Seed101 B4/B8 Mega Event/wall is86.144/86.371us and124.281/124.519us, compared with adjacent retained86.752/86.984us and125.239/125.463us. DeepEP relative L2 remains0.015219094/0.016012818. Hot B4/B8 Event/wall is68.630/68.849us and97.177/97.427us. Independent-process differences alone do not establish a stable gain.

Screen159 uses the existing verified native header selector for retained scalar versus matrix loads, with seeds101/202/303 and hot routing. Its first CPU preflight stopped before any GPU launch because it assumed exactly two bounded cached templates; correctness had also populated the alternative activation templates, giving four. The failed log is preserved. The v2 preflight selects the two complete template tuples actually used by the existing comparison fixture, then requires exact independent-source SASS for both variants before any measurement. Actual measured JIT bodies are audited again afterward.

A second, separately mapped variant groups the four row parts0/8/64/72 in one x4 load at fixed K32. Provider row is `W + (lane %16) + (lane /16)*64`, with matrix register `part` returning the same scalar word for that row part. It has the same four loads and shared bytes as the first candidate; the hypothesis is lower address/register-move overhead, not lower weight traffic. Its independent word/coverage test and complete numerical gates run only after the paired timing jobs finish.

The valid-topology three-CTA v2 CPU probes all fail compilation with PTXAS C7602: the target80-register launch allowance is insufficient, with the compiler requesting at least90. They establish no executable three-block candidate and are not launched.

## First exact same-process results (screen159)

Four preflight bodies and all four actual measured JIT bodies match their independent counterparts exactly. All variant and captured-Graph outputs are bitwise equal. Warm10/continuous100/nine alternating blocks; max-rank values are reduced per block before taking medians.

| Route/seed | B | Matrix Event/wall, us | Retained Event/wall, us | Paired Event median delta, us | Event wins/9 |
|---|---:|---:|---:|---:|---:|
|random101|4|85.512/85.740|86.300/86.640|-0.7485|8|
|random101|8|123.908/124.127|123.933/124.152|+0.0528|4|
|random202|4|93.380/93.602|94.474/94.704|-1.1357|9|
|random202|8|122.647/122.927|123.387/123.614|-0.6394|7|
|random303|4|87.131/87.390|87.728/87.956|-0.6906|8|
|random303|8|122.231/122.447|122.688/122.901|-0.6470|8|
|hot101|4|68.981/69.204|68.805/69.024|+0.1917|1|
|hot101|8|97.559/98.013|97.956/98.175|+0.0835|4|

B4 random routing improves, B8 has two improving seeds and a neutral seed101. Hot B4 regresses slightly; hot B8 is mixed. Differences of medians and medians of paired differences are distinct. The candidate is not promoted from this screen. Screen161 will compare both matrix groupings with retained scalar loads and provide another hot-route observation.

Planned B8 rank4 NCU uses the same Graph, warm10, three main kernels, `--clock-control base --cache-control none`, with seven uninjected peers. Each of the two candidates and the retained control is captured serially after all paired throughput finishes. All main samples remain visible. The earlier multi-profiler attempts in `baseline_notes.md` were distorted by inter-rank profiler waits; this procedure is a rank-local diagnostic, not eight-rank average MBU.

## Row grouping and follow-up qualification

Screen160 row grouping passes all64 independent mapping cases (393216 words), four bounded-template CPU resource gates, ten original K128 FP32 route cases and2560 generation replays. Its B4/B8 independent-process Event/wall is86.082/86.321us and124.144/124.563us versus adjacent retained86.689/86.921us and125.325/125.580us. Hot B8 rises to101.761us.

The exact six-body three-way screen161 confirms the hot-route regression. Hot B4 paired Event deltas are+0.289us for K grouping and+0.490us for row grouping; hot B8 deltas are+0.458us and+3.927us. These all-bucket versions are not suitable for promotion. Row grouping improves random B8 paired medians by0.625/0.364/0.306us for seeds101/202/303, whereas K grouping has a+0.251us seed202 regression in this repeat. Both reference and captured-Graph outputs remain bitwise equal. Full per-rank/per-block data remain in runs and the exact-JIT audit.

The next private candidate is limited to the N8 token bucket. Its six-stage B4 specialization uses K grouping, and its four-stage B8 specialization uses row grouping; N16/N32 use the original scalar helper. The decoder lambda receives the bucket as a compile-time parameter, adding no runtime route branch. K128 quantization, prepared weights and the native binding remain unchanged. This is a performance hypothesis requiring all original gates. In particular, B8 hot routing uses the shared fallback, whose source was already unchanged in the previous candidates; the observed regression may involve whole-function code generation. Narrowing the affected RS code is not proof that it will disappear.

The N8 compile/test coordinator waits until the three serial B8 NCU captures and evidence audit complete. It first checks that the profiled line-info SASS matches the corresponding timed independent bodies. No extra native/JIT compilation or GPU test is allowed to overlap NCU.

## Compiler-constraint control (prepared)

The actual owner checkout's `third-party/cutlass/include/cute/arch/copy_sm75.hpp:132` implements x4 b16 LDSM with volatile inline assembly, register outputs and an address input, without a compiler `memory` clobber. The new helpers included an extra clobber. A separate control removes only that extra constraint after N8 scoping has passed its gates. Full-stage waits, async-proxy fences, warp synchronization, empty releases and fragment lifetime fences are unchanged. This is not a proposal to remove GPU memory ordering.

Four exact-template CPU cubins are compared against the already-tested N8 candidate. If every instruction body matches, no redundant GPU run is performed. If code generation changes, the control must pass original FP32 route cases,2560 generation replays, DeepEP comparison and complete-call/hot throughput. The serial coordinator cannot start until N8 validation finishes. No gain is assumed from the source-level change.

## First two matched NCU captures

Same Graph, warm10, clock-control base/cache-control none, exactly three main kernels on rank4;9 application-replay passes for the selected metrics.

| Variant | Main duration, us | DRAM utilization, % | Read MB |
|---|---|---|---|
|K grouping|126.560 /124.704 /125.952|78.935 /80.113 /79.411|334.627 /334.610 /334.898|
|Row grouping|126.784 /126.080 /312.832|78.822 /79.292 /31.943|334.710 /334.761 /334.608|

The312.832us sample remains included; its cause is not established. Row-group telemetry observed the automatic keepalive workers before the pass4 prime. The harness waited57.09s before proceeding, and no workers were observed at any profiling-log event. The0.5s telemetry and buffered log timestamps do not prove zero interference or identify the slow sample's cause. K-group telemetry observed no keepalive workers. Raw reports, all-action metrics and telemetry are preserved under `profile/int4-b48-ldmatrix-*`. The retained control completes with314.784/127.040/315.680us,31.717/78.621/31.666% DRAM and334.393/334.430/334.618MB reads. Two control samples are also elongated. This matched set does not support a clean latency or DRAM-target comparison; no sample is discarded. Separate same-process sustained throughput remains the performance gate.

Using actual seed101 average active experts and6,684,672 logical weight+scale bytes/expert, the three-way K-group full-call figures correspond to67.51% B4 and73.98% B8 useful MBU at3.35TB/s. Row grouping gives67.22%/73.90%. This counts logical scales even when they hit L2 and uses rank-average useful bytes with max-rank time; it is separate from the busiest rank's NCU counters. The requested116.25us target is unchanged; for this exact random route it corresponds to78.744% logical MBU.

The line-info audit matches every profiled body to its independent timed counterpart (four resources: retained B4/B8 plus both B8 candidates). This rules out mismatched kernel instructions, but does not explain profiling-induced or inter-rank timing perturbations.

## Profiling follow-up (source investigation only)

The installed2025.2.1 CLI exposes `--graph-profiling graph`, but compatibility with EP8 application replay must be checked before use. NVIDIA's current [profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) distinguishes whole-graph collection from individual nodes and notes that serialization/tool timing can differ from uninstrumented execution. The current online guide may differ from installed2025.2.1; local documentation and a bounded smoke check are required. This is not an explanation of the observed long samples or a replacement of the requested three-main-kernel protocol. No new whole-graph experiment has been launched.

## N8-scoped screen162 and compiler-constraint identity

The N8-only hybrid passes original ten-case FP32 correctness and2560 generation replays. Four bounded CPU templates remain168 launch registers, zero stack/local instructions and no C7514; static LDSM count drops from64 to24 because N16/N32 are restored to scalar loads. Random B4/B8 Event/wall is86.624/87.003us and124.361/124.596us, versus adjacent retained86.742/86.975us and125.257/125.471us. Hot B4/B8 is68.167/68.396us and97.510/97.761us. These independent-process results do not establish stable benefit; screen164 repeats exact-SASS same-process seeds101/202/303 and hot routing.

Removing the extra memory clobber produces instruction-identical CPU bodies for all four templates relative to the exercised N8 JIT binaries. Screen163 GPU jobs are intentionally skipped. The separate constraint control establishes no further optimization and is not promoted. Evidence: `analysis/int4_ldmatrix_n8_constraints_identity.json`.

## Scope regression and lean NCU queue

Screen164 exact-SASS pairing completes: all three random seeds improve for both token bounds. B4 paired Event deltas are-0.690/-0.797/-0.590us; B8 deltas are-0.259/-1.830/-1.232us. Hot B4 is+0.122us (4/9 wins), and hot B8 is+0.461us (0/9 wins; approximately0.5%). This is a measured tradeoff, not a no-regression claim. The target workload is sparse random routing; the80% /116.25us target remains unmet.

Screen165 first checks exact instruction identity of previously exercised non-small templates, then runs same-Graph route switching, compressed-tensors ramp packing and generic FP8/MXFP4 routes, followed by a second same-process hot comparison. The retained source remains unchanged until scope checks and source staging finish.

Installed2025.2.1's compatibility table marks whole-Graph profiling as unsupported with Application Replay. No unsupported whole-Graph run is attempted. A predeclared four-capture sequence instead keeps the existing node/application protocol, warm10 and three main kernels, and reduces metrics to GPU duration, DRAM reads/writes and DRAM utilization. It runs control then N8 for B4, then control then N8 for B8, with all samples preserved. This tests measurement stability without changing the sustained-throughput protocol.


## Expanded ramp gate failure (screen165/166)

The scope coordinator stops on the compressed-tensors ramp test: uneven B4 after the input/route mutation has relative L2 0.018195690587, above the unchanged 0.015 threshold. Random/hot/masked/empty B4/B8 pass before it. Screen166 reproduces exactly the same failure and metrics on retained28210323. This is an inherited corner, but it remains a failed original gate. No candidate has been staged; the lean NCU queue exits before any capture. A separate same-process, exact-SASS variant diagnostic will record both original threshold outcomes and bitwise equivalence; it cannot turn this gate into a pass.


## Same-process ramp classification and completed follow-up

Screen167's separate diagnostic compares retained and N8 on all ten route/bound cases, with the same inputs, checkpoint-packed ramp weights, three replays, exact receive counts and repeated-output checks. Every output is bitwise identical. Original relative-L2 failures remain on rank3, replays1/2, uneven B4 (0.018195690587) and B8 (0.018196605146). Both original outcomes remain failed at0.015; the diagnostic establishes no regression, not full numerical conformance. Other eight ramp cases pass. Preflight matches four stats-enabled standalone cubins; the measured JIT audit is preserved separately.

Generic FP8/MXFP4 follow-ups pass. The second same-process hot comparison gives B4 paired Event/wall+0.011/+0.077us and B8+0.454/+0.452us. B8 Event is97.978us versus97.427us control, confirming the small hot-route tradeoff. No staged implementation yet. The follow-up lean NCU coordinator explicitly records the inherited numerical limitation; it does not reinterpret screen165 as passing.

A possible all-LDSM-loads-before-decode rewrite was screened by inspecting actual SASS first. The B8 N8 prologue already issues four LDSM.16.M88.4 loads before nibble SHF/LOP3 conversion (0x75c0/0x7600/0x7640/0x7670 in the measured-performance template). No duplicate source variant or GPU test is warranted for that proposed ordering.


The first post-run diagnostic audit stops on a harness cardinality assertion: eager priming and captured replay produce both arrival/full-sync configurations, giving eight bodies, not the assumed four. All eight already have exact standalone matches and zero local memory. The corrected v2 audit checks the full Cartesian set (two variants, two stage depths, two flag pairs) without rerunning GPU tests. The original audit failure and aborted lean-coordinator logs remain preserved. Four stats-mode bodies were preflighted here; the other four were already preflighted and exercised by screen164.


## Lean NCU and formal staging complete

The predeclared four-capture lean sequence completes without elongated samples: B4 control89.728/89.248/87.712us and71.140/71.566/72.764% DRAM; N8 89.440/88.096/87.104us and71.439/72.539/73.282%. B8 control126.688/126.528/126.912us and78.817/78.852/78.619%; N8 126.144/125.760/124.608us and79.215/79.439/80.132%. One over80% sample is insufficient to meet the stable target. Every line-info body matches its timed independent source. Earlier outliers remain archived.

The sparse-route gain is accepted with the repeated approximately0.5% hot B8 tradeoff and inherited ramp numerical limitation explicitly documented. Formal editable-path screen168 passes original ten-case correctness,2560 generation replays and DeepEP comparison. Six actual JIT bodies match the independently tested N8 candidate with zero stack/local memory. New Event/wall is86.524/86.748us and124.042/124.805us; adjacent parent86.563/86.784us and125.223/125.439us. B4 is neutral in this independent-process repeat; the same-process cross-seed evidence is the basis for acceptance. Source: docs/checkpoint_n8.md.


Accepted increment is local commit4e4b9621d408a14e853e8da24d2f1dacda845fe3 on codex/sm90-int4-b48-throughput, parent28210323. Only the two kernel/helper headers and the qualified experimental README are committed. Retained tree is clean; owner remainscc0f53ee5 and nativeSHA11e536fb. No push, global install or serving change. Metadata: analysis/ldmatrix_n8_retained_commit.json. Lean captures each use one application-replay pass, preserving the required three main samples.
