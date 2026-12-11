# Reuse receive-count sums within one CTA

Parent e902d3d9; independent of unselected half-credit, prologue and descriptor controls. In the current low-latency scheduler, both dispatch warps and the B-loader independently acquire the same source flags and sum the same eight rank counts for64 local experts. The B4 adaptive-layout setup calls the fetch again. Source inspection establishes duplicated work; it does not establish that it lies on the critical path.

The bounded INT4 candidate computes these sums once, in dispatch warp0 after the existing system acquires and64-thread dispatch rendezvous. It writes64 u32 counts into idle generic block-weight-scale scratch, joins that warp, and release-publishes one shared ready word. Scheduler fetches use CTA-acquire ready polling and shared count loads. The flag is initialized before the existing full-CTA initialization join. The source flag protocol, all remote source-index/count stores, integer sums, tile schedule and output arithmetic are unchanged.

All65 words fit the512-byte idle region. Static guards require INT4/MXFP4, no split-M and L2StageMode0 so no generic block-SF staging or L2 dummy stmatrix writes alias it. The data is live through scheduling and dead before combine. Generic scheduler instantiations keep the original behavior via a default-false template parameter. No new global storage, native ABI or prepared-weight format is introduced. The additional shared publication can cost more than the duplicated global reads; this is an experiment, not an assumed optimization.

Run only after screen119 completes. Audit actual resources and spill instructions before GPU testing. Validate all ten routes, DeepEP+DeepGEMM, route switching, hot routing and2560 checked Graph replays with rank delays. Benchmark warm10/continuous100 with the unchanged max-rank/median-nine protocol. A benefit would require repeated seeds, generic-path checks and matched NCU before retention.

## Initial completed screen

All six screen120 jobs pass, including2560 checked repeated calls with rank skew. Candidate B4/B8 Event87.780476/125.462723us and wall87.99746/125.69790us; adjacent retained88.531523/125.276155us Event and88.75968/125.51102us wall. B4 improves0.751us; B8 regresses0.187us. Hot Event72.062082/97.396164us. This mixed result is not promoted. The same-process fixture will compare both counts and prologue variants against the exact retained instructions on shared inputs. See head_same_process.md.

The corrected same-process test verifies all actual instructions and establishes positive paired medians across three routing seeds and hot routing, including B8 where the initial separate-process result had the opposite sign. See head_same_process.md. A generic non-small INT4 cubin changes instructions despite the disabled semantic specialization; therefore generic FP8/MXFP4 and matched boundary diagnostics are explicitly rerun before NCU/promotion. Preserve the existing hot B17 repeat-equality qualification; do not claim all boundary bitwise checks pass.

## Retained disposition

Retained as isolated local commit90d1c9b3c4930b4f97f328f7d7cf6d36a2463304. Generic FP8/MXFP4 and boundary numerical checks pass. The latest boundary diagnostic retains2/7 hot-B17 nonidentical rank-replays in control/trial, all finite, exact stats and within unchanged tolerance; no all-boundary bitwise claim. All six formal JIT cubins exactly match the independently validated candidate, with zero stack/local instructions. The formal package repeats2560 generation-stress calls successfully. Native extension unchanged.

The formal independent-process pair again has mixed B8 timing (125.199041 control versus125.267200 candidate Event; wall125.45540 versus125.50316). Both independent mixed screens remain visible. Retention relies on the stronger instruction-verified, repeated same-process controls, not on changing this independent result.

Matched NCU captures complete: B4 trial89.408/89.696/89.760us and71.411/71.211/71.139% DRAM; B8 trial128.256/126.272/126.368us and77.857/79.102/79.040%. All three B8 values remain below80%. Full controls, clocks and telemetry are in analysis/count_cache_ncu.json. No owner-checkout, global installation or service change.
