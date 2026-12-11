# Next diagnostic: retained full-kernel phase envelopes

Status: implemented in isolated diagnostic packages (screens95–97). The first version retained stale fields for absent B4 phases; the reset version still stored trace data before the PDL dependency wait. Both are superseded by grid_phase_envelope_probe_ordered, which clears each record by its owner after the existing dependency wait. No extra barrier or math change. Detailed results are in phase_envelopes.md. The retained c406966 package is unchanged.

Sparse K-step probes established a real B-readiness wait at selected L2 points, but extra ring depth has not converted it into complete-call gains. A selected wait is not a critical-path fraction. Before another layout or pipeline rewrite, measure where the retained complete call spends its remaining time at both B4 and B8.

## Proposed observations

Use a guarded oversized backing allocation behind the existing expert-statistics view, with an explicit Python storage-size assertion. Keep ordinary stats in their existing64-int prefix. Record immediate globaltimer stores rather than retaining timestamps across the math loop. If first/last tile selection needs counters, use checked idle INT4 block-SF scratch and initialize it before the existing CTA rendezvous. Do not touch barriers or change arithmetic.

For each CTA and math warpgroup, record the first L1 callback entry, last L1 callback exit, first L2 callback entry and last L2 callback exit, plus tile counts. Instrument around the scheduler's phase-specific process_math_block calls so early returns in the callback do not skip an exit stamp. Record CTA/rank-local post-PDL anchors, pre-combine barrier entry/exit and post-dispatch-rendezvous times. For actual static-combine owners, record reduction/store-issue interval boundaries. A timestamp after a store is issued is not proof that the asynchronous store has drained; retain the full-call CUDA Event and wall measurements as the acceptance metrics.

The all-rank barrier interval includes local CTA skew, outstanding publication work and peer-rank skew as well as communication. Do not label it pure NVLink latency. Globaltimer values from different GPUs must not be assumed synchronized. Analyze intervals within each rank and use rank-local anchors. L1/L2 phase envelopes can overlap across CTAs, so their maxima/minima and medians must not be summed into an additive latency breakdown.

## Required controls

Compile the exact B4/B8 templates and inspect actual JIT SASS, stack and local loads/stores. Avoid accepting a spilling probe as an unperturbed timeline. Compare probe-on and probe-off in the same instrumented binary, and separately include the uninstrumented retained control. Off-mode does not undo instrumentation-induced instruction layout. Preserve all rank samples and distinguish the final replay's sparse observations from a replay-time distribution.

Use the same Graph, warm10, continuous100 replays then synchronization, independent Event/wall averages and nine alternating blocks. Check DeepEP+DeepGEMM correctness unchanged. If a phase reveals a material, removable cost, state that hypothesis and implement an isolated change. NCU acceptance remains --clock-control base --cache-control none with all three main kernels included; diagnostic timings and extra traffic cannot establish the80% goal.

## Source findings to preserve

The current static sliced combine already issues all valid slot TMAs together and waits once for their total byte count; it is not a sequential ten-wait pipeline. It stages slices in ascending valid-slot order and reduces in that same FP32 order. A proposed contiguous combine layout would therefore test transaction/addressing overhead, not removal of ten serial waits. Inspect all L2 store sites and masked-token fallbacks before changing that layout. No such layout change is implemented yet.
