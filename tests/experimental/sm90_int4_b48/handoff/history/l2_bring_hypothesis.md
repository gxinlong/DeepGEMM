Status update: implemented and rejected after screens89–94. See [results](l2_depth_results.md). The original design below is preserved as chronology.

# Phase-specific B-ring depth: next isolated experiment

Status: design only. No CUDA candidate or performance result yet. Start from c406966, not from the old dafd8e4 parent of the earlier independent-ring generator.

The zero-spill sparse producer/consumer diagnostic matches expert, N tile and K step. Rank4 L2 median B-issue-end lead over consumer wait entry is1152ns; the ordered B-versus-A completion-observation gap is544ns. The corresponding B-issue-end-to-observed-ready interval is1792ns. L1 has a larger1632ns lead and only64ns median B-versus-A gap, while its issue-end-to-ready observation is1952ns. These are sparse, instrumented intervals, not pure TMA service latency or additive critical-path fractions. They support testing insufficient lead in short L2 tiles; they do not establish a slower L2 memory subsystem or partition camping.

Earlier all-phase independent B7 and joint-completion B5/B6/B7 experiments lost complete-call performance. More depth everywhere is not justified. The distinct hypothesis is a B4 ring during L1 and B7 during L2, scoped to the bound8 specialization, while preserving the retained bound4 implementation and the larger-route fallback. Keep A depth4, exact signed INT4 values, FP32 K128 scales, routing, prepared format and byte footprint. Compare complete calls, not only the sampled wait.

## Transition and storage requirements

Use separate B-full and B-empty state as in the prior independent-ring prototype. The scope must require the retained full-pool schedule with all64 local experts in one wave, no split-K, and L1 entirely before the L2 tail. In that exact shape, each L1 tile consumes32 K steps: eight B4 rotations, returning the B stage index and parity to0. Thus the four used B barrier slots and the three initially unused slots can enter the L2 B7 phase with compatible initial parity. Do not reset or reinitialize live barriers at the transition. Add static checks for the32-step/even-rotation assumption and verify the actual replay schedule.

The extra three packed-B/SFB stages consume3*(16384+1024)=52224 bytes, fitting within the otherwise-unused64KiB expanded-weight scratch only when every routed expert fits the N8 register path. Reuse the prior checked global-occupancy guard and fallback layout; never alias scratch used by a hot/shared-operand fallback. Retain generic/async proxy ordering and do not release a stage while any consumer can still read it. A and B generation counters must remain separate once their depths differ.

The existing independent-ring generator is only a starting point: review all stage indexing, SFB indexing, load completion, decode release and larger-bucket fallbacks before adapting it. Its old static-combine code must not replace c406966. L1 depth is preserved, but independent-barrier bookkeeping may still add instructions; measure that cost rather than claiming the L1 path is unchanged.

## Acceptance

First inspect B8 SASS, register/spill allocation and actual waits. Run ten arbitrary-scale B4/B8 cases, DeepEP+DeepGEMM and same-Graph random→hot→random switching. Check that the bound4 path remains instruction-identical where templates match. Use warm10, continuous100 Graph replays, independent wall/Event averages, nine alternating blocks and slowest-rank aggregation. A stable screen gain must reproduce across seeds101/202/303 and hot routes before wider boundary regressions and matched NCU capture. NCU remains clock-control base/cache-control none with all three main kernels retained. No improvement is assumed from the timeline alone.
