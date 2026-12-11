# Sparse math-pipeline probes

Eight isolated packages based on offset_clean measure one source interval each: empty, whole step, next-stage full wait, WGMMA drain, WGMMA issue, scale prefetch, promotion/release and packed decode. These are diagnostic binaries, not optimization candidates.

Every CTA/math warpgroup records one selected K block in each GEMM: L1's second local tile at K8, L2's third local tile at K3. The explicitly oversized stats backing allocation holds timestamps; the visible stats tensor still has the native API's ordinary size, and the Python wrapper guards the backing size. No new inter-thread barriers are added. Output is checked against DeepEP+DeepGEMM before timing. Each run alternates probe-on, reference and probe-off CUDA Graphs, warm10, continuous100, nine blocks, max rank then median.

The probe-off control uses the same instrumented binary with a null stats pointer. It therefore estimates execution overhead but does not remove any compiler/register-layout effect. Probe-on B8 is130.13–130.57us; off is129.67–130.09us. On/off differences are0.25–0.62%. The uninstrumented retained control was128.76us. All eight target cubins use168 registers and zero stack/local allocation, and all reference relative L2 values are0.016013.

## Rank4 observations

There are264 observations per phase (132 CTAs ×2 math warpgroups). These are medians in nanoseconds:

| Region | L1 | L2 |
|---|---:|---:|
|Empty timer pair|0|0|
|Whole K-step|384|1088|
|Next-stage full wait|64|512|
|WGMMA issue|160|192|
|WGMMA drain|64|64|
|Scale prefetch|32|32|
|Promotion and stage release|32|32|
|Packed decode|64|160|

The observed timestamps are quantized in32ns increments. These separate binaries and sampled instruction regions are not additive, disjoint critical-path fractions: register work and asynchronous operations can overlap boundaries, and the compiler can schedule differently. In particular, a full-stage wait joins A/SFA and B/SFB readiness and does not by itself identify which producer is late. Nevertheless, the much larger sampled L2 wait, together with the small WGMMA drain, motivates testing deeper independent weight buffering before more Tensor Core changes.

## Follow-up experiment

offset_deep_b7 keeps the bound8 activation ring at four stages and gives packed weights seven independent stages. Extra packed-B/SFB slots alias the expanded-weight scratch only when the maximum local expert occupancy is at most8, where register-A decode and the direct epilogue do not use that scratch. Full and empty weight barriers are separate. Concentrated routes retain the original expanded layout and combined producer barriers. B4's six-stage configuration is outside this experiment's scope.

screen51 finished: all ten independent cases, the full-call comparison, same-Graph route switching and hot routing passed. B4/B8 Event was91.782/130.613us; hot was76.381/105.516us. The candidate did not improve the target and is not retained. Its four target cubins use168 registers with no stack/local allocation.

Three follow-ups used one joint A+B completion barrier indexed by the deeper B ring, while retaining separate empty rings for the different physical buffer depths. Thus they removed the added second completion wait. Each passed all ten independent cases and the full-call DeepEP+DeepGEMM comparison. No improvement was demonstrated:

| Joint B depth | B4 Event us | B8 Event us |
|---:|---:|---:|
|5|91.651|129.513|
|6|91.660|130.689|
|7|91.463|132.307|

These are screening results, not repeated superiority comparisons. None is retained, and no new NCU speedup is claimed. They show that deeper independent weight buffering, in these implementations, is insufficient to convert the sampled wait into a full-call gain. The retained commit remains dafd8e4.

Evidence: [generator](../harness/make_math_probe.py), [run list](../harness/screen50.json), [raw summary and qualifications](../analysis/math_probe_summary.json), [resource usage](../analysis/math_probe_resources.txt), [deep-B generator](../harness/make_deep_b.py), [joint-completion generator](../harness/make_joint_deep_b.py), [joint-completion run list](../harness/screen52.json).
