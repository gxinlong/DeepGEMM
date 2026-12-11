# Baseline and profiling qualification

- Source: dade60a730920fa7e41cdadc2e0effbb378759aa; isolated package.
- One complete routed MoE call per graph, 10 graph warmups, 100 consecutive replays, one final synchronization, 9 alternating paired blocks.
- B4: 112.8365 us CUDA Event, 113.0973 us wall; DeepEP+DeepGEMM 221.2720 / 221.5290 us. Relative L2 0.0150876 < existing 0.03 tolerance.
- B8: 155.8947 us CUDA Event, 156.1690 us wall; DeepEP+DeepGEMM 309.0096 / 309.3109 us. Relative L2 0.0160826 < 0.03.
- Preserve the original comparison's dispatch capacity of 16. An initial capacity-8 diagnostic failed correctness (relative L2 2.4235); its log is retained. The exact reference-path defect is not yet isolated, and these failed measurements are excluded. Capacity is distinct from the actual 4/8 tokens per rank.
- B4 active experts per rank: 33,26,21,34,34,30,25,30. B8: 47,46,39,49,53,47,42,44. Thus the busiest B8 rank reads 53 expert weight sets, rather than the approximately 46-set uniform average. The 116.25 us target is unchanged.
- Config: BM64 BN256 BK128, 4 stages, 212696 dynamic shared bytes, 384 threads, 168 launch registers/thread, 18.75% theoretical occupancy. The mixed producer warpgroup releases registers to the two math warpgroups.

## NCU attempts

1. One NCU process targeting all torchrun children, device 0, application replay: cross-process serialization deadlocks; terminated only this run's process group.
2. One profiled rank with seven uninjected peers, application replay: completes, 3 main kernels. B8 rank 0 durations 370.656,363.680,156.288 us. Early samples are perturbed; do not claim aggregate DRAM utilization from this run.
3. Eight NCU instances with independent lock directories: long TMPDIR paths exceed Unix socket path limits; shortening then exposed PyTorch symmetric-memory's need for a common socket directory.
4. Initialize CUDA/NCU with independent lock directories, then switch the PyTorch socket directory to /tmp: all 8 processes complete 3 main kernels. However unsynchronized profiler preparation makes durations range from 160 us to over 1 second. Reports are invalid for performance/MBU claims.
5. Full/source/PM collection on one profiled rank at a time, with application replay of the full EP8 app, is being evaluated. The heaviest rank (4) is the first diagnostic target. Every pass retains the specified 10 warm graph replays and 3 profiled main kernels.

The acceptance measurements remain the unprofiled paired sustained graph timings. NCU instrumented cross-rank waiting must be separated from useful kernel work; successful report creation alone does not establish valid timing.

## Resource directions to evaluate after source-stall diagnosis

The INT4 path inherits 64 KiB of expanded-FP8 staging for the generic fallback, although its N8 register-A hot loop never writes those tiles. An all-register INT4 fallback through N64 could remove this storage and permit more TMA stages. It must preserve hot routing up to 64 rows per tile, arbitrary per-channel K128 scales, and graph replay; removing fallback functionality is not acceptable. Separately, compile-time stage addressing and scale-load scheduling can reduce instructions without changing the numeric operation order. These are hypotheses, not retained optimizations.

## Source-stall evidence and selected experiments

The fresh B8 rank-4 source report completed three main-kernel captures (about 48.6 million executed warp instructions each). Their instrumented durations are 353–362 us and are not used as latency. Barrier polling at CUTLASS barrier.h:434 contributes 5717–6241 long-scoreboard samples per instance. INT4 decode lines 13/18 also appear in the top source locations. Some cross-rank/named-barrier waiting is distorted by profiler scheduling, so no percentage target is accepted from this report.

- `static_stage`: enable the existing compile-time stage-address loop for INT4 H4096 as well as the original larger shapes. This removes runtime stage/descriptor arithmetic while preserving operation order. First screening: B4 120.13 us, B8 162.28 us, slower than baseline; repeat after the unrelated native compile has exited before final rejection.
- `rs64`: extend the INT4 register-A path to N64 and its direct epilogue, including resetting all 64 amax scratch entries. Keep the FP8 and MXFP4 paths unchanged. This eliminates the shared-operand fallback and its 65536-byte expanded-B allocation. Use an isolated native binding to recompute dynamic shared memory for 4–7 stages. First verify hot/empty/masked/uneven routing against the independent reference before performance acceptance.

A full EP8 NCU attempt failed because an interrupted multi-profiler launcher left its per-rank timeout process groups running. Those groups and their children were explicitly terminated, then absence of all B48 profiler/test processes was verified. The affected full report has no usable result and is excluded. The subsequent completed source report ran after cleanup.

`rs64_v2` adds the missing N64 WGMMA selector (the first `rs64` attempt failed JIT compilation and is retained). Ten independent-reference cases passed at B4/B8 across random/hot/masked/empty/uneven routes, each including three graph replays and changed inputs. Maximum relative L2: 0.00626677, below the original 0.015 tolerance. This establishes numerical feasibility, not speed.

`a8` is a separate activation-traffic hypothesis: the current B8 rank-4 payload has 53 experts and about 354 MB of packed weights+scales, while the initial NCU counter records approximately 375 MB reads. Full 64-row activation TMA tiles account for much of the remaining traffic even though the observed per-expert maximum is 4. The candidate keeps the 64-row math/scheduler/storage contract but issues A and SFA TMAs in occupied 8-row slices, covering all 64 rows under concentrated routing. No input distribution is changed. Native descriptors and expected transaction bytes are changed together.

## Subsequent screening (not all candidates retained)

- Clean static-stage rerun: B4/B8 119.31/161.30 us, rejected.
- All-register fallback with 7 stages: 116.92/157.66 us, rejected. Stages 4–6 initially failed the inherited three-row-slot combine capacity assertion.
- Compact combine stages only one item's ten 512-byte input slices plus its 512-byte output per warp. It occupies 45056 bytes rather than 196608 bytes and supports the lower-stage diagnostics without overlapping the retired SFA work list. Ten routing correctness cases passed. Stage 4/5 B8: 156.50/157.51 us, no gain. Stage-6 B4 was perturbed by the machine's automatic idle-GPU matrix-multiply burst and is excluded.
- `a8` failed hot routing with a misaligned SFA TMA destination. `a8_v2` retains the complete tiny SFA transfer, only slicing A. All ten cases passed; repeat B4/B8 110.65/150.89 us, vs clean baseline 112.74/155.65 us.
- Two resident CTAs/SM (264 CTAs, 2 stages, math/producer register budgets 104/32) passed correctness but regressed to 167.97/221.81 us. Resource usage: 80 launch registers, 352 bytes stack. Rejected.
- `vector_load` uses load-time `[row, word, K32-group, byte]` packing for LDS.128 instead of four LDS.32 instructions. All ten cases passed, but 113.02/156.39 us did not beat baseline. It requires its matching prepared format and is not a retained format change.
- `early_release` (on A8) completes/promotes the current WGMMA and releases its stage before waiting for/decompressing the next stage. Ten cases passed. Repeat B4/B8 109.31/149.92 us.
- Combining A8/vector-load/compact combine: stages 4,3,2 B8 151.21,158.14,206.61 us; rejected.
- Weight-only `EVICT_FIRST` (on A8) passed all ten cases and first screening measured 98.30/141.56 us. Repeat and combination tests remain pending. This may improve warm-cache reuse; it is not evidence that DRAM utilization itself rose.
- Explicit four/eight-stage L2 weight prefetch passed correctness but regressed to B8 160.31/167.56 us, rejected.

The owning checkout was independently switched from dade60a to upstream dev cc0f53e during screening. This removed the test module and caused `two_cta_bench` to fail before initialization. Its corrected rerun is `two_cta_bench_fixed`. Both reference modules are now frozen from dade60a into the experiment harness; package headers, Mega Python code and native bindings were already isolated. Shared utility/build dependencies were compared across the commits and were unchanged. The owning checkout was left untouched.

Before graph warmup, the benchmark now waits for any `gpu_keepalive.py --worker` burst to finish (bounded by 90 seconds), then synchronizes all ranks. The existing supervisor is not stopped or modified. Waiting is outside the ten graph warmups and the measured interval.

## NCU priming diagnostic

`profile/int4-b48-baseline-b8-primed-20261210` successfully captured one tiny profiling-initialization kernel followed by exactly three main graph kernels on each of eight ranks, with `--clock-control base --cache-control none`. Despite priming and a host barrier, concurrent NCU instances still introduced large, unequal inter-rank waits (main-kernel durations 162 us–54.9 ms). All reported latency and DRAM-percent values from this run are **excluded from performance acceptance**. Main-kernel read counters remain approximately 275–375 MB depending on rank; they are diagnostic traffic observations only. No 80% DRAM claim is supported by these captures.

## Rank-local NCU comparison and further candidates

With one NCU-injected rank and seven ordinary peers, priming successfully produced closely grouped diagnostic durations. Rank 4 (53 active experts), B8:

| Variant | Three main-kernel durations, us | DRAM utilization, % | DRAM read, MB |
| --- | --- | --- | --- |
| Baseline | 170.080 / 162.720 / 162.848 | 67.87 / 69.69 / 69.56 | 374.91 / 374.85 / 374.82 |
| A8 + weight/SF EVICT_FIRST | 149.888 / 147.776 / 145.792 | 70.55 / 71.45 / 72.35 | 353.27 / 353.09 / 353.08 |

Reports: `profile/int4-b48-baseline-b8-r4-smoke-20261210` and `profile/int4-b48-evict-b8-r4-memory-20261210`. Both use a priming kernel plus exactly three main graph captures after ten graph warmups, clock-control base/cache-control none. The candidate collected additional metrics over nine application-replay passes. These are rank-local diagnostics, not eight-rank average MBU or unprofiled call latency. Its ALU activity is approximately 40–41%, Tensor activity 4.5–4.7%, and issue activity 42–43%. Its read traffic is close to the busiest rank's 354.29 MB packed-weight-and-scale payload: the cache-policy gain cannot be explained as a large amount of weight data retained across replays. It also reduces observed writeback traffic. The device clock attributes are 1980 MHz SM and 2619 MHz memory; these are not the actual sampled SM clocks. See the measured-clock correction below.

`early_evict` passed ten cases and first screening reached B4/B8 98.23/140.29 us. Weight-only EVICT_FIRST repeated at 97.95/141.94 us. Applying EVICT_FIRST to SFB also gave 100.45/138.92 us (repeat pending), while EVICT_LAST on SFB gave 98.82/141.79 us.

`mma_sync` substitutes FP8 m16n8k32 warp MMA only for the N8 bucket, with matching shared activation loads and unchanged output mapping. Ten cases passed and some independent-reference errors decreased, but full-call time regressed to 106.52/152.07 us relative to its A8/weight-EVICT_FIRST parent. It is not retained.

`output8` (on early_evict) restricts L1 output TMA stores to occupied eight-row slices. Shared layout and publication ordering are unchanged; the host output descriptor is updated consistently. Ten cases passed; first screening B4/B8 97.09/135.23 us, pending repeat.

## Occupied-row output and follow-up screening

`output8_clean` restricts every experimental behavior change to INT4. It preserves the original FP8/MXFP4 step order. Two independent runs measured B4/B8 97.08/135.48 and 97.19/135.39 us. `slice4` reduces both activation loads and L1 output stores to occupied four-row slices. All ten independent correctness cases passed; repeat B4/B8 96.89/134.30 us, wall 97.12/134.58 us, versus contemporaneous baseline 112.59/155.61 us (wall 112.82/155.83). No format change is needed. The target remains unmet.

Additional rejected or still-pending candidates:

- Whole weight/SF records in 17 KiB TMA copies: correct, B8 139.21 us versus its approximately 138.82 us parent; no gain.
- L1/L2 shared-output swizzles: correct; no B8 gain.
- Single expanded fallback buffer: rejected by existing buffer-count/capacity constraints before execution. This is not a correctness pass.
- Adaptive 10-stage compact-A / 7-stage full-A layout with all-register fallback: ten correctness cases passed, B4/B8 100.44/139.78 us, rejected. The first version exposed an unrelated assertion in a discarded static-loop branch; v2 guards that assertion by the static-loop condition.
- Adaptive 6-stage compact-A / 4-stage full-A layout, keeping the original large-row fallback: correct, 96.84/135.90 us, no gain.
- Issue weight scales before packed weights: correct, first B4/B8 96.47/134.10 us, repeat pending.
- Prefetch INT4 promotion coefficients while WGMMA is outstanding (N8/N16, H4096): correct, first B4/B8 95.83/133.21 us, repeat pending. This preserves the floating-point multiplication/addition order.
- Single register fragment set: correct, B8 134.06 us; keeping the uniform descriptor broadcast gives 133.55 us. Register allocation remains 168, stack/local both zero. Neither establishes a meaningful win over scale prefetch.
- Earlier fragment lifetime fence: correct, B8 134.43 us, no gain.
- Two-row A/output slices: correct, B8 134.16 us, marginal and pending repeat.
- Smaller expert wave 32: correct but slower, B4/B8 104.54/139.16 us.

For `slice4`, node-level NCU rank4 B8 captured three main kernels at 153.376/147.008/145.440 us, DRAM 67.01/68.74/69.15%, read 340.72/337.20/336.33 MB. B4 captured 107.008/104.064/103.872 us, DRAM 60.08/61.52/61.54%, read 214.24/213.55/213.53 MB. These samples show less traffic, not an 80% DRAM result. Profiling remains separate from sustained throughput. An additional warm-after-profiler-initialization protocol and application-range diagnostic are prepared to investigate instrumentation/clock effects; they must be paired with newly collected baselines before comparison. The installed 2025.2.1 ProfilingGuide explicitly supports app-range for concurrent workloads without kernel serialization.


## Scoped retained candidate and later screening

The combined candidate adds SFA occupied-row trimming, scale-product prefetch under WGMMA, and CTA0 routing metadata for the bounded EP8 Qwen shape. Across three routing seeds, correctness against DeepEP+DeepGEMM remains at the baseline relative L2 (approximately 0.015–0.019). Independent FP32-dequant tests cover random, hot, masked, empty and uneven ranks, plus same-graph random→hot→random transitions. B16/B17/B32 boundaries pass.

`retained_candidate` scopes the optimized behavior to INT4 H4096/I1024/E512/topk10/EP8 with a global per-rank bound of exactly 4 or 8. Other shapes and token bounds retain the original paths. It restores the legacy MXFP4 head-only macro syntax and is prepared in an isolated worktree on `codex/sm90-int4-b48-throughput`; the independently switched main `dev` checkout is preserved.

- Seed 101, combined_v2 repeats: B4 93.78 / 93.95 us, B8 130.83 / 131.08 us.
- Seed 202: baseline 119.81 / 153.11 us, combined 99.39 / 129.84 us.
- Seed 303: baseline 113.95 / 152.49 us, combined 94.39 / 128.73 us.
- Scoped retained rerun: baseline 112.53 / 155.60 us, retained 93.79 / 131.36 us (Event); retained wall 94.30 / 131.90 us. Correctness, route switching and boundary regressions all passed.
- Conditional next-stage predecode was correct but slower (B8 137.69 us), rejected.
- Two resident CTAs with three stages and small-row shared-memory reuse was correct but slower (B4/B8 130.38 / 171.51 us), rejected.
- Per-warp amax scratch slots removed one barrier/atomics but did not improve full-call performance (B4/B8 93.76 / 131.41 us), not retained.
- The attempted SM-major sliced combine enable is a semantic no-op: the internal `kMXFP4Weights` flag is already true for INT4. It measured 93.64 / 130.83 us and is not an optimization. Both diagnostic local-ownership variants failed with unwritten/NaN outputs and are rejected; their work-item enumeration was not fully adapted.

## Actual NCU clock measurements

The v2 node protocol primes NCU first, then runs ten complete-graph warmups, then captures exactly three main kernels on rank 4 with seven ordinary peers. Both sides use `--clock-control base --cache-control none`.

| Candidate | Main duration, us | DRAM utilization, % | Read, MB | Actual SM clock, MHz |
| --- | --- | --- | --- | --- |
| Baseline | 165.152 / 162.592 / 162.496 | 68.576 / 69.713 / 69.750 | 374.887 / 374.835 / 374.832 | 1433.88 / 1426.70 / 1428.52 |
| sf_prefetch | 145.248 / 143.232 / 142.080 | 68.894 / 69.820 / 70.397 | 335.164 / 334.876 / 334.886 | 1428.40 / 1430.61 / 1428.28 |

Actual DRAM clock is about 2618 MHz. The 1980 MHz device attribute must not be reported as the sampled SM frequency. Unprofiled sustained SM clocks have not yet been measured. NCU and unprofiled timings therefore differ in both instrumentation and potentially frequency. Four application-range attempts collected no valid ranges and are excluded.

At B8, the average active-expert count is 45.875. Each expert requires 6,291,456 packed-weight bytes plus 393,216 FP32 scale bytes. Using the user's 3.35 TB/s peak and roughly 131 us complete-call time gives approximately 70% average useful weight+scale MBU. This is distinct from the rank-4 NCU DRAM counter. Neither the 80% target nor the 116.25 us target is met.


## Latest follow-ups

Generic-format regression passed ten FP8 and ten MXFP4 routing cases, each with three graph replays. The MXFP4 case uses H4096/I2048/E256/topk6/EP8, capacity4096 and78SM; its JIT source confirms `DG_SM90_ROUTED_HEADONLY` is defined. The retained candidate therefore compiles and executes that legacy branch as well as the ordinary FP8 path.

Early combine with normal deferred ring fill passed correctness but measured95.49/132.50us; disabling its fill delay gave94.50/131.65us. Neither improves the retained candidate, so neither is retained.

Loading all4 packed words before decoding each row measured93.57/130.82us. Loading all16 packed words before decoding the full register tile measured93.38/130.42us. Releasing a consumed stage before cached-scale promotion measured93.72/130.67us. All three passed ten routing cases. These sub-percent differences require paired repeat evidence; they are not yet retained.


## Final checkpoint of this iteration

Retained clean commit: `c643a1173a765814befc2b5762ba5430c9900ae4`, unpushed, on `codex/sm90-int4-b48-throughput`. Its kernel cleanup preserved the exact non-whitespace token stream. The self-contained benchmark/reference files and clean candidate were rerun: B4 Event/wall93.925/94.159us, B8 Event/wall130.953/131.307us; independent correctness passed. No environment installation or serving change was made.

The final rank-4 NCU comparisons and target accounting are in `REPORT.md`. B4 hardware DRAM is63.56–64.56%; B8 is71.25–72.07%. The80% /116.25us objective remains unmet and active.

Further screening: paired-stage variants were correct but slower (B8 134.17/133.62/132.40us). SM counts128/120/108/96 gave B8 132.20/133.23/136.21/144.35us. Producer/math register budgets32/232 and24/240 were correct but slower at132.43/133.51us. Scale EVICT_LAST variants did not demonstrate a gain. Load batching plus earlier promotion release measured130.39us but has no convincing combined B4/B8 improvement; it is not retained.

## Producer-side expansion screening (screens 25–26)

The two-dispatch-warp implementation and four-warp extension passed B4/B8 random, hot, masked, empty and uneven routes against the independent dequant reference. Complete-call Event/wall medians were 185.004/185.349us and 256.605/256.922us for B4/B8 with two warps, and 154.021/154.251us and 211.922/212.316us with four warps. DeepEP+DeepGEMM error was unchanged. Both are rejected.

The eight-warp variant compiled, but the first correctness kernel did not finish after more than two minutes; all eight GPUs remained active at about140W and no first-case result was printed. The exact isolated test process group was terminated and the failure recorded in runs/producer_decode8_correctness/termination.json. No throughput result is accepted for that variant.

The four/eight-warp native configurations initially failed compilation because num_sms was used before its local declaration. The isolated host configuration now calls runtime->get_num_sms(); original failing logs are retained as failed_scope_build.log. This repair is not an optimization. The retained c643a11 implementation is unchanged.

## Retained source sampling and static-stage recheck

`profile/int4-b48-retained-b8-r4-stalls-20261210` collected SourceCounters, InstructionStats, SchedulerStats and WarpStateStats over13 application replay passes, using the same NCU priming/warmup protocol. The three instrumented main durations were338.752/333.632/331.488us and are explicitly excluded from latency/MBU claims. Each executed about49.5million warp instructions. Top sampled locations include the retired producer join at kernel line1647, transaction-barrier waits, routing/scheduler waits and INT4 decode lines12/13/15/18. Producer join samples include finished warps waiting for math and do not imply that removing that barrier would eliminate corresponding elapsed time. The hotspot helper sums ordinary and `_not_issued` counters for sorting; those overlapping counts are not disjoint percentages.

Static-stage addressing with the retained scale-prefetch and release-before-next-wait ordering passed ten correctness cases. Double/single-fragment variants measured B4/B8 Event93.428/132.807us and92.909/132.637us (wall93.665/133.028us and93.125/132.857us), respectively. Neither improves B8, so neither is retained.

The next isolated candidate (`offset_mma`) changes only its private prepared INT4 format to q+8. E4M3 bytes0..15 exactly represent (q+8)/512; the RS path uses simple nibble extraction and four extra K32 WGMMA instructions with constant A=-8/512 per K128 to cancel the bias before the existing scale promotion. The large-row shared-operand fallback reconstructs signed values directly. This trades integer instructions for spare Tensor Core capacity, requires matching preparation/kernel versions, and changes FP32 summation; correctness tolerances and full-call acceptance remain unchanged. It is not retained or installed.

## Offset-correction repeats and low-overhead phase diagnostic

Offset-correction passed ten independent cases (max relative L2 approximately0.00825, compared with retained maximum0.00627; tolerance remains0.015). DeepEP+DeepGEMM comparison is0.015219/0.016013 at B4/B8, versus retained0.015088/0.016083. It is not bitwise equivalent. Initial B4/B8 Event92.959/129.120us; alternating retained/offset repeats gave retained93.703/130.953 then offset92.675/128.906, retained93.589/130.847 then offset92.529/129.088us. This supports a small roughly1–1.6% improvement, pending wider validation and format integration. It remains isolated and uncommitted.

Offset lookahead, conditional-ready decode and early release all passed correctness. B4/B8 Event91.763/129.939,93.908/131.067 and92.611/129.073us respectively; none establishes an additional B8 win over the offset parent.

`phase_trace` is a diagnostic-only retained-kernel copy with globaltimer stamps stored in explicitly oversized stats backing storage; its Python guard rejects normal-sized stats allocations. `bench_phase_trace.py` allocates that storage and passes only the expected E/rank visible stats view. The complete-call diagnostic Event time was93.568/132.021us, near the uninstrumented retained results. Rank4 B8 intervals (defined as timeline envelopes, not disjoint per-CTA work) were5.696us until first math-warpgroup start,113.536us through the last math completion,3.936us through the last post-combine-barrier timestamp, and3.264us through the last combine issue timestamp. The total stamped envelope was126.432us; the full call also includes predispatch and end-of-kernel drain. Rank2 had86.176us math and31.712us barrier envelope, showing that large wait counts on a lighter rank are not equivalent to reducible critical-path work. Per-rank raw stamps and qualification are in analysis/phase_trace_summary.json and runs/phase_trace_bench/result.json.

## Offset NCU qualification and further validation

The nine-pass offset memory collection produced133.024/326.272/323.104us and75.00/30.61/30.92% DRAM. It is excluded as an unstable performance comparison. SM clocks were not lower in the slow samples (~1.525/1.520GHz versus~1.433GHz). A keepalive burst was observed later during the next test sequence; that does not prove it overlapped the NCU capture. The six-stage benchmark explicitly waited44.1s for that burst before warmup.

A one-pass DRAM/clock collection repeated the identical primed Graph/warmup protocol, now with read-only NVML/process telemetry. No keepalive worker appeared in its0.5s observations. B8:133.088/132.832/132.160us,75.287/75.463/75.767% DRAM,335.38–335.59MB reads. B4:94.016/93.472/93.696us,67.876/68.277/68.112% DRAM,213.79–213.81MB reads. Reports are `int4-b48-offset-b8-r4-observed-20261210` and the B4 counterpart. The 80% target is still unmet. The original stable retained memory collection used more metrics/passes, so a same-lean-metric retained control is desirable for any strict incremental DRAM claim.

Offset passed same-Graph random→hot→random and B16/B17/B32 random/hot tests. All-zero, all-minus8, all-plus7 and a ramp covering all16 INT4 values also passed B4/B8 random/hot, using the original compressed-tensors int32 checkpoint packing rather than only signed int8 input. Cross-seed Event controls: seed202 retained99.523/130.228us versus offset97.934/127.968us; seed303 retained94.626/129.022us versus offset92.759/127.659us.

A six-stage compact-A offset candidate passed all ten routing cases, B4/B8 Event91.363/130.044us. Its B4 gain requires repeats, and its B8 regression excludes using it for both bounds. Whole-tile K-major and XOR physical layouts are next screens; these differ from the earlier within-tile LDS vectorization experiment. No per-HBM-partition counters were available in the existing report, so partition camping remains only a hypothesis.

## Scoped offset fallback and B4-only staging

`offset_scoped` limited q+8 preparation to H4096/I1024 with 64 local experts. Target SASS matched `offset_mma`; another INT4 geometry, FP8/MXFP4, routing switches, B16/17/32 and compressed zero/ramp inputs passed. A hot-B8 performance check found a 103.15→113.63 us regression in its signed shared-operand fallback, so it was not promoted.

The first attempted PRMT fix used CUDA `__byte_perm` incorrectly: it strips the selector's sign-replication bits. Hot-B8 correctness failed. A compiler probe (`analysis/prmt_semantics.sass`) showed selector 0x3210 for the intrinsic versus 0xba98 for explicit PTX. Explicit PRMT passed correctness but still measured 108.97 us. A masked XOR plus byte-safe addition (`offset_scoped_xoradd`) restored hot B8 to approximately 103 us. Independent routing, same-Graph switching, B16/17/32 and compressed ramp inputs passed. Paired random B8: retained 130.774/130.543 versus xoradd 129.552/128.799 us; paired hot B8: 103.840/103.195 versus 103.292/103.484 us.

Fresh exact-candidate B8 NCU (`int4-b48-xoradd-b8-r4-observed-20261210`) captured 134.400/132.608/132.128 us, 74.266/75.245/75.518% DRAM and 334.195–334.338 MB reads. All three main kernels are included; the priming action is excluded. Same-lean-metric retained B8 control was 140.704/138.688/138.176 us and 70.925/71.921/72.234% DRAM. The corresponding retained B4 control had one 294.720 us outlier among its three samples and is not used as a clean three-sample comparison.

`xoradd_adaptive_b4` initially tested buffer capacity rather than token bound, so its capacity-128 run did not activate six stages. These are no-op controls, not six-stage evidence. The corrected `xoradd_adaptive_b4_v2` uses global bound 4; generated templates confirm six stages for B4 and four for B8. Ten routing cases, hot routing and same-Graph transitions passed. Initial B4/B8 Event 91.596/129.230 us; hot 76.575/102.926 us. Two paired B4 controls: xoradd 92.616/92.740 versus adaptive 91.681/91.779 us. Both matching B8 four-stage cubins have identical full function-body SASS to the xoradd parent (`analysis/adaptive_b4_v2_sass_comparison.json`). No new commit yet.

Further correct but unselected variants: split packed-B empty barriers 92.755/129.246 us; removing redundant fences 92.612/129.111; dispatch-computed L1 sums 93.570/131.102; L2-only staged-output sums 93.830/129.273; K-tile XOR by expert/N 93.022/129.740; direct bias accumulation into each WGMMA fragment 93.461/130.908; single-fragment reuse 92.978/129.084. The generated both-sum variant has not been GPU-tested. Redux amax and paired FP8 conversion epilogue candidates are prepared but not yet run. Target remains unmet.

## Retained checkpoint dafd8e4

Redux amax and paired FP8 conversion passed correctness but did not show a repeatable improvement. Clean adaptive B4 plus offset/XOR-add fallback passed the expanded regression suite (screen45), with identical target function-body SASS to the validated candidate, 168 registers and zero stack/local allocation. The final package entry point passed screen47: B4/B8 Event 91.581/128.614 us, wall 91.804/128.942 us; DeepEP+DeepGEMM relative L2 0.015219/0.016013. This validated subset was committed locally as dafd8e4ce72d56eeccff6b5a7b40c5de89ac340c. It is not pushed or globally installed, and the owner checkout and service remain untouched.

The initial direct retained-root import failed because that checkout's legacy deep_gemm initializer does not export the new API. The distribution's existing staging mechanism uses sgl_deep_gemm/__init__.py as deep_gemm/__init__.py. The final validation therefore uses retained/build/editable, aliased as retained_staged; staging and native hashes are in analysis/retained_package_manifest.json. This was an entry-point correction, not a kernel fix. Current target status remains unmet; see REPORT.md for the authoritative checkpoint.

## Weight-read ceiling and bulk-prefetch rejection

The isolated TMA diagnostic reuses the seed101 active experts and retained packed weight allocation/layout, reads every active16KiB tile once and validates per-CTA checksums. A cleared-checksum Graph replay check prevents empty-Graph acceptance. The first run retained a pre-capture stream and was invalid; weight_read_ceiling_v2 fixes launch-time stream selection and is the valid run. It is not an MoE candidate.

B8 n_tile order with132 CTAs/four stages measured111.295us Event,111.523us wall. Rank4 NCU three main samples:112.608/113.152/112.832us and88.350/87.957/88.187% DRAM. With264 CTAs/eight stages:106.852us Event,107.066us wall; NCU108.480/109.728/108.512us and91.761/90.739/91.754%. These show headroom for the same packed footprint but omit compute, scale/activation accesses and communication, and do not reproduce the exact dynamic schedule.

Bulk L2 prefetch4/8/16 candidates all passed ten independent cases and DeepEP+DeepGEMM comparison, but B4/B8 full-call Event regressed to104.136/145.967,107.006/149.211 and108.172/153.695us. DeepEP+DeepGEMM B8 controls stayed308.49–310.44us. A subsequent retained control returned91.595/128.756us (wall91.837/128.993us), confirming the earlier retained performance. All three prefetch candidates are rejected and uncommitted. See screen48, screen49 and docs/weight_read_ceiling.md. No new retained commit or service change.

## Sparse math probes and deeper weight-ring rejection

Eight independently instrumented binaries passed comparison, with168 launch registers and no stack/local allocation. Rank4 selected L1/L2 K-step median regions in ns: whole step384/1088, next-stage wait64/512, issue160/192, drain64/64, scale-prefetch32/32, promote/release32/32, decode64/160. The empty timer median is0 at32ns timer quantization; on/off full-call perturbation is0.25–0.62%, plus the instrumentation binary's own overhead. These are not additive critical-path percentages, and the joint barrier does not distinguish A from B readiness. See docs/math_pipeline_probe.md and screen50.

An independent seven-slot B/SFB ring aliases otherwise-unused expanded-B scratch only for routes with at most8 rows per expert; larger routes retain the original layout. Ten independent cases, DeepEP+DeepGEMM, route-switch and hot tests passed, but B8 full-call Event130.613us did not improve retained128.756us. Joint completion barriers removed the extra A/B wait while retaining independent physical empty rings: B depths5/6/7 passed correctness but B8 measured129.513/130.689/132.307us. All retain168 registers with no stack/local allocation. screen51/52 candidates are rejected and uncommitted.

## BM8 prototype audit

The scheduler already splits token counts by BLOCK_M and the shared workspace metadata uses minimum granularity8. A true eight-row INT4 specialization can therefore split concentrated routes rather than assume they do not occur. The prototype adds8 to the private package's SM90 SF-pool sizing set, rebuilds its native allocation/slicing/launch extension, selects BM8 only for the existing Qwen EP8 bound4/8 scope, and compiles only N8 swapped WGMMA plus its direct epilogue. It removes expanded-B fallback storage, retaining original data/routing/quantization. Prototype-wide SF allocation growth must be scoped before any promotion. Initial test uses one CTA per SM and four stages, before changing occupancy. An initial host compile failed on a generator qualification typo (args.config); compile_typo.log preserves it and fix_bm8_host.py repairs it. No performance or correctness result is implied by compilation.

The first two launch attempts omitted the CUDA compatibility LD_LIBRARY_PATH and failed CUDA initialization before launching a kernel; the first also preceded completion of the native build. Both are marked INVALID, not kernel failures. screen53c uses the completed native extension and explicit /opt/sglang-cu130/compat plus cu13 libraries. Future generators remove the copied parent extension immediately, preventing premature import of a mismatched layout.

The chunked-combine BM8 one-CTA candidate passed all cases and same-Graph switching but measured96.229/133.867us. Corrected two-CTA104/32 measured102.775/138.490us. Compact dynamic-combine scratch restores SM-major ownership using45056 bytes and improves these to91.724/128.028 and97.362/132.085us. Two-CTA96/48 removes all stack allocation but remains98.048/131.314us. One-CTA eight full stages passes and measures90.623/128.568us. All DeepEP+DeepGEMM relative L2 values remain0.015219094/0.016012818. screen58 performs alternating repeats and hot-route controls before deciding whether these small changes warrant retention. No target achievement or new NCU claim.

Final screen58 decision: all nine benchmark jobs passed. Two alternating controls place retained B8 at128.687/128.660us and BM8 four-stage127.743/128.085us. Eight-stage B4 is90.765/90.548us versus retained91.851/91.777us. Hot B8 retained103.315us, four-stage129.072us (+24.93%), eight-stage126.321us (+22.27%). Small random-route gains do not justify these regressions and expanded SF allocation. All six BM8 prototypes remain uncommitted; retained dafd8e4 stays unchanged. Full measurements and resources are synchronized. Next audit: one128-thread math warpgroup per256-thread CTA, keeping BLOCK_N256 and its128-column SwiGLU scale group; not implemented.

## One-warpgroup and two-batch pipeline loop (2026-12-11)

The single-math-warpgroup prototype is implemented. A cicc139 failure reproduced on CUDA13/12.9 and was removed by moving the fragment extent to the kernel template; unreachable generic epilogues and the occupied four-row L1 stores were then corrected. Six final variants passed ten independent cases, DeepEP+DeepGEMM and same-Graph switching, but B8 was130.75–133.23us.132/264-CTA layouts, arrival counters and fragment/register controls all lost. All have zero stack/local allocation. See one_warpgroup.md, screens62–65 and one_wg_resources.json.

The retained INT4 step did not overlap next decode despite two fragment arrays. A new rolling two-K-batch loop was numerically correct but PTXAS C7514 serialized it (152 wait0, zero wait1). Read-only promotion did not fix it. Draining at2/4/8-K boundaries with distinct accumulator names retained2/6/14 wait1 instructions without spills. All correctness/reference/switch checks passed. Pair/group4/group8 B8 was128.364/129.475/130.360us. See two_inflight.md and screens66–68.

A/B/A controls showed retained B8 128.690/128.853us and pair128.354us, with B4 regression. The B8-only version has matching B4 SASS identical to retained and matching B8 SASS identical to its pair parent, yet seed202/303 were0.29%/0.06% slower than fresh controls. No stable random-route gain was established. screen70 completed including hot routing; all new candidates remain unretained. Retained dafd8e4 and the service are unchanged. No new NCU performance result. Next hypothesis: reduce consumer polling warps using an acquire wait plus the existing per-warpgroup named barrier; semantics audit only, not implemented.

## Static grid combine checkpoint (2026-12-11)

Screen71 consumer-wait broadcast passed but lost at B4/B8 91.724/129.182us. Static grid-wide512-byte combine ownership then passed correctness and reproduced gains across three seeds and hot routing. Direct-global-load and four-active-warps controls did not establish an extra B8 gain. The clean form shares the original ordered TMA reduction/store body and passes B16/17/32 plus FP8/MXFP4.

Exact-clean seed controls show B4 reductions1.867–2.133us and B8 1.784–2.201us. The first formal run B8 127.805us is preserved. Two newly compiled formal cubins match the clean candidate SASS. Final adjacent old/new Event is90.848→90.188us (B4) and128.385→127.043us (B8); new wall90.452/127.269us. All39 jobs in screens71–78 succeeded.

Four matched NCU captures retain all3 main samples. B8 current76.690/77.423/77.481% DRAM versus73.773/75.873/75.963% control; candidate reads about1.3MB more. B4 current68.272–69.349%, control67.225–68.299%. B4 control startup keepalive workers exited before priming; detailed telemetry is preserved. Neither target is reached.

Only the cleaned static TMA ownership change and reproduction README were committed locally as c406966e8168981ec8a3fc471836d4082112b99e. Retained tree is clean; owner dev@cc0f53ee5, native extension, installed environment and service are unchanged. See grid_combine.md. Next hypothesis is vectorized q+8 shared loads with a row-dependent packed swizzle; CPU layout audit only, no CUDA candidate yet.

## Loader and completion loop (screens79–88)

Thirty-eight jobs passed; no new B8 implementation is retained. Vector LDS, interleaved schedules, B-issue ordering, loader placement and producer56 controls are documented in loader_readiness.md. Initial polling instrumentation spilled; serial shared-counter and producer56 paired probes have zero spill. Rank4 L2 issue-end lead is1152ns and ordered B-minus-A observation544ns, diagnostic only. Next design changes B depth only in L2 and requires explicit transition/aliasing checks. Retained remains c406966 and both targets are unmet.

## Phase-specific B-ring loop

Screens89–94:31 jobs all0, six variants rejected, current retained source/native unchanged. B8 random128.508–129.864us versus adjacent retained126.528–127.050us; final retained hot100.688us. See l2_depth_results.md and analysis/l2_depth_loop_evidence.json. No new NCU capture or promoted commit.

## Retained direct histogram and last-CTA publication

Committed e902d3d9b7069c22c91b4aa50366c60f1676d81d after ten target routing checks, FP8/MXFP4, cross-seed/hot controls, two2560-replay generation stresses, six formal SASS matches and four matched NCU captures. Formal adjacent B4/B8 Event88.273/125.056us andwall88.504/125.279us; parent90.038/127.033us Event. Useful average weight+scale MBU65.84/73.20%. B8 NCU76.566/78.122/78.244%, target unmet. Generic hotB17 bitwise nondeterminism was reproduced in parent andcandidate; original strict failure is preserved, numerical tolerance unchanged. See REPORT.md and boundary_repeat_audit.json.

## Rejected split transport and scale residency

Two K128 half-transport candidates completed nine jobs with unchanged correctness and eight zero-spill actual JIT kernels. B8 transport-only/half-ready overlap125.766/125.772us versus125.116us retained. Actual SASS has the intended two-half QGMMA sequence, so the overlap was implemented but did not improve the full call.

Four FP32 scale-policy jobs and two matched NCU captures also passed correctness but lost: B8 original125.172us, slab124.746us, persisting126.436us. Rank4's53 active experts require333.447MB of packed weights; measured total DRAM reads334.5–334.8MB already leave no evident extra20.84MB scale stream to eliminate. All samples and context-limit restoration are preserved. No new code is retained; e902d3d9 remains current.
