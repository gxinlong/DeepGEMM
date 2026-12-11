# Split only the final partial L1 wave

Parent28210323 (B4 dynamic L1 retained). This is a new B8-only hypothesis, not an accepted change. The measured seed101 busiest rank has53 active experts and424 L1 tiles: three full132-CTA rounds plus28 tiles. Splitting those28 K4096 tasks into56 K2048 tasks could shorten the last L1 wave while preserving full earlier waves and the existing dynamic L2 tail. Other routes must derive their task count on device and fall back when unsuitable.

## Source and allocation contract

The existing fused symmetric-buffer API always reserves128 flag words plus128*(256*32) FP32 partials behind the combine buffer, even when its legacy small-call split-K hint is false (`csrc/apis/sm90_fp8_fp4_mega.hpp`, the returned allocation end includes `kSM90FP8FP4SplitKBytes`). The prototype reuses at most66 of those slots, without changing native allocation, function arguments or prepared weights. Slot = absolute expert-major L1 tile modulo132; only the final partial wave uses slots, so all used indices are unique. Legacy split-K remains separate.

Enable only bounded INT4 four-stage, cluster1, full-pool, one-wave, n-inner, no early combine or legacy split-K. Compute total M blocks and max expert rows from exact cached counts. Require nonzero remainder≤66, max rows≤32 (direct swap accumulator layout), and enough table capacity for original work plus one extra tile per split. Otherwise use the original schedule. B4 and generic paths retain their source branch.

## Schedule and ordering

Every CTA first executes its original full L1 rounds through the existing serial scheduler. For remainderR, CTAs0..2R-1 execute tile floor(CTA/2) of the tail; one computes K[0,2048), the other K[2048,4096). The first partial writes the existing FP32 slot and publishes its ready flag after the256-math-thread join. The completing half acquires the flag, joins its math threads, resets the flag, adds the partial, and alone runs SwiGLU, quantization and output publication. Reuse the existing partial-transfer code and compact split/half tag fields. All halves are assigned to resident CTAs, depend only on input activation, and never wait for L2. L2 can wait for the completed L1 output but cannot block either half's progress. After L1, reset split state and enter the original dynamic L2 queue.

The extra partial write/read is real measured work; it is not excluded from timing. Reduction grouping changes FP32 summation order, so numerical equivalence to the independent reference and DeepEP is required; bitwise equivalence between split and unsplit is not assumed. No tolerance is relaxed. Every partial slot is reset by its consumer before launch completion; transition and delayed-rank stress must verify reuse.

## Validation and rejection gates

CPU compile first, after screen138 completes; verify no target stack/local traffic or WGMMA warnings. Confirm B4 code identity to282103 and inspect the full diff. Then10 target route cases,2560 bank-generation stress, same-Graph route switching, FP8/MXFP4 regression and full-call Graph100 timing with an immutable282103-equivalent control. Validate a route that activates splitting and one that triggers each fallback. If numerical validation, capacity or progress fails, stop the screen and preserve the failure. Promote only with repeated cross-seed full-call gains and matched NCU; a shortened phase alone is insufficient.

## First CPU gate failure

The initial prototype compiles but uses40 bytes stack,64 spill-store bytes and112 spill-load bytes; SASS contains41 LDL/STL instructions. Screen139 was not run on GPU. Preserve its log and binary. A second isolated prototype moves the partial transfer into the compile-time N-bucket loop before its live accumulators are copied into the generic final array. It transfers only that bucket's initialized entries (e.g.8 accumulators/thread for N8), while preserving the same slot ownership and256-thread release/acquire protocol. Only the completing half proceeds to the activation epilogue. This is a register-lifetime and real traffic reduction hypothesis; it must pass the same CPU gate before any GPU test.

The inline-bucket prototype still has32 bytes stack/48 local instructions. Register controls preserve the existing64512-register CTA allocation:128 producer threads*40 +256 math threads*232. Inline/reloaded-flag versions then have8 bytes stack and7/6 local instructions; all three B4 CPU instruction bodies remain identical to282103. The224-register reloaded-flag version still spills32 bytes. No GPU run is accepted from these CPU failures.

Next, rematerialize math software stage/phase as0 at each tile entry under static assertions that all complete L1/L2 and split L1 K lengths are multiples of2*4 stages. The previous tile necessarily returns both software indices to0; no mbarrier is reset or phase requirement weakened. This removes unnecessary loop-carried state while preserving the original producer progression.

Stage/phase rematerialization does not remove split-K spills (inline8 bytes/7 local instructions; reloaded flags16 bytes/15). It remains unmeasured. The next CPU controls reuse the already-consumed fragment set only in the split-K specialization, where wait→promotion→empty release precedes decoding the next K block. This trades the original two fragment register sets for one without moving any WGMMA wait. The earlier unsplit one-fragment experiment was slower; here it is a resource-pressure control for new partial-transfer state, not a claim that that result changed. Compile224/48 and232/40 budgets, plus a separate unsplit stage/phase-rematerialization control. B4 identity remains required.

The consumed-fragment reuse controls pass CPU gates at both224/48 and232/40 budgets:168 launch registers, zero stack/local instructions, no C7514, and B4 instruction identity to282103. The independent unsplit math-stage-reset control also passes. Screen141 now validates the224-register split prototype first (target cases,2560 generations, route switching, generic FP8/MXFP4, complete call and hot route, then282103-equivalent control). The original spilled screen139/140 packages remain CPU-only; their screen JSON files were never executed.


## Follow-up after screens 141–142

The direct partial-buffer probe passed all eight routes for three graph replays each. It observed the expected written split slots and zero flags after each generation; B4/B16 and ineligible routes left all partial slots untouched. This establishes that the prototype triggers, without relying on a timing inference. Screen 141's zero-spill, single-fragment r224 prototype measured 125.430 us B8 Event versus 125.307 us retained; r232 subsequently measured 125.291 us (its matched control is still pending). No gain is established.

Next compile-only controls preserve the hot N8 double-fragment loop while restricting split reduction to N8 and/or reusing fragment storage in larger, cold buckets. The N8-only gate depends on the maximum received expert rows, never on seeds or ranks; other routes fall back to the original unsplit prefix. Compile/resource checks precede any GPU run.

Screen 142 completed all ten jobs successfully. Its retained B8 control was 125.207 us Event / 125.490 us wall, compared with r232 split 125.291 / 125.536 and unsplit stage-reset 125.429 / 125.668. These measurements do not support retaining either candidate. The slot test's three generations passed for all cases; its independent FP32 relative errors remain below 0.015.

All three bucket controls retain zero-stack B4 code but spill in B8: N8-only has a32-byte stack/44 local instructions; cold-bucket single-fragment has32/48; both combined have32/44. None was run on GPUs. Actual JIT audit of screens138/141/142 passed the zero-stack/local gate for all exercised bounded templates (40 total audited templates,27 terminal jobs). The next diagnostic is matched NCU on retained versus the validated r224 split prototype, with the user's base-clock/no-cache-flush protocol, preserving all three main samples. It does not assert a throughput benefit.

## Limited scheduler spill diagnostic

The r232 double-fragment prototype's eight-byte stack has seven static LDL/STL instructions. Disassembly places all seven in initialization/tile replay before the first math body (offsets0xa90–0x10d0), not in its WGMMA K-loop. The strict zero-stack screening rule may therefore reject a useful tradeoff. Screen143 intentionally evaluates inline and late-tag-reload r232 variants after unchanged target accuracy and2560-generation checks. This is a documented diagnostic exception to the resource screen, not a relaxed correctness tolerance or a retention decision. Their source/native/compiler provenance and B4 instruction identity remain recorded.

Matched rank4 NCU completed. Retained durations126.784/126.144/126.464us, DRAM78.736/79.101/78.870%, reads334.425/334.207/334.156MB. Single-fragment r224 split durations131.104/129.184/130.016us, DRAM76.196/77.331/76.893%, reads334.627/334.604/334.690MB. All samples remain, clocks approximately1.44GHz SM and2.618GHz DRAM, no keepalive workers observed in coarse telemetry. The split prototype does not reduce measured traffic and loses this diagnostic comparison.

A compile-only follow-up moves the fragment lifetime fence immediately after WGMMA wait, before FP32 scale promotion, only in bounded B8's full-K128 path. Per64 retains its fence after the second WGMMA completion. An older unsplit signed-INT4 attempt did not gain; the new hypothesis is specifically removal of the split prototype's eight-byte scheduler spill under the offset-encoding register pressure. Both split r224/r232 and an unsplit retained control will be compiled after screen143 finishes, preserving B4 instructions.

Screen143 finished all seven jobs. Double-fragment inline r232 B8 Event/wall125.608/125.861us, late-tag reload125.793/126.031us, adjacent retained125.347/125.572us. Both pass target correctness and2560 generations but do not improve latency. No double-fragment split variant is retained.

Early fragment fences do not remove the split spill: r224 remains32-byte stack/48 LDL-STL; r232 remains8/7. The unsplit bounded-B8 control is zero-stack/local with a changed instruction hash; screen144 tests that independent change. B4 remains instruction-identical for all three candidates. The complete evidence capture now records221 candidate packages and803 timing rows (invalid/diagnostic exclusions remain explicit).

Screen144 completed all five jobs, including target correctness and2560-generation stress. Unsplit early-fence B8 Event/wall125.508/125.840us versus retained125.253/125.485us. No improvement; this candidate is also not retained. Hot B8 measured97.227/97.462us but has no matched hot control in this screen and does not justify retaining a random-route regression. The split-K and fence exploration leaves retained28210323 unchanged.
