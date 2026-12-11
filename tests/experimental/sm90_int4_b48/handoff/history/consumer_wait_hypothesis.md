# Next isolated hypothesis: one waiting warp per math warpgroup

Status: implemented, validated and rejected in screen71; not retained.

The retained N8 math path has four warps per warpgroup polling the same full mbarrier. Sparse probes previously showed long next-stage waits, but do not distinguish data lateness from polling pressure. A narrow control can let warp0 perform the existing acquire wait, then have all128 math threads rendezvous on that warpgroup's existing named barrier before reading A/B/SF. This reduces the number of polling warps but adds a named barrier; a gain is uncertain.

[PTX ISA9.0](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html) specifies acquire visibility after successful mbarrier waits, completion/ordering for participating threads at barrier.cta.sync, and transitive causality. Applying these guarantees to a leader-warp wait followed by a128-thread barrier is an inference that must preserve the exact participation/order. Do not replace acquire waits with relaxed polling or assume a warp-only sync communicates across the whole warpgroup.

Reuse the existing kEpilogueWGBarrierStartIdx+epilogue_wg_idx only after confirming no other outstanding use in the N8 path. No new barrier IDs are available without another resource audit. Keep both math warpgroups independent and every one of their128 threads participating; do not predicate the rendezvous on individual valid rows. Restrict to kINT4SmallDecode/N8, preserving all other buckets and the retained host/layout. Keep empty-stage release and WGMMA lifetime fences unchanged.

First compare actual SASS/resource use, then ten independent cases, same-Graph route changes and DeepEP+DeepGEMM. Use fresh alternating full-call controls. Reject if the additional barrier loses more than reduced polling saves. This is distinct from the completed deeper-ring, paired-TMA-barrier and two-WGMMA-batch experiments.

## Result

`offset_consumer_wait_warp` replaces all eight textual full-stage waits inside the templated N8 loop with a helper. For the scoped path only, warp0 waits and all128 math threads rendezvous on the existing warpgroup barrier. Other buckets retain the original waits. The audit found no outstanding arrival on those barrier IDs in this path.

The B8 CPU compile control has168 registers, no stack/spills, no C7514 warning and the same12 wait0 instructions as retained. Ten independent correctness cases, DeepEP+DeepGEMM and same-Graph route switching passed. Screen71 Event/wall medians were B4 **91.724/92.012us**, B8 **129.182/129.471us**. Relative L2 was0.015219094/0.016012818. These lose to the fresh screen69 retained controls (B4 91.089–91.565us, B8 128.690–128.853us); further repeat/profiling is not justified. The candidate remains isolated and uncommitted.
