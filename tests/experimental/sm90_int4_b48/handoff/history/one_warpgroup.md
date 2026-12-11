# One math warpgroup per BM8/BN256 CTA

Private prototype offset_bm8_one_wg, based on offset_bm8_sliced. Retained dafd8e4 and the decode service are unchanged.

The CTA uses64 dispatch threads,64 loader threads and128 math threads. The math warpgroup owns all256 weight rows as four64-row halves, preserving the existing prepared weight layout and one complete128-column post-SwiGLU scale group. One activation-bias WGMMA correction is shared across the four halves. Numerical order within each output remains the existing K128 promotion sequence.

Register decoding adds rows128/136/192/200, and the swap mainloop's fragment, accumulator, scale and fence logic expands consistently to four halves. The L1 direct epilogue computes one128-column amax and uses matching linear TMA output staging. L2 scatter emits two vectors per half-warp lane to cover256 columns. Compact sliced combine now uses four math warps (22528 bytes of private scratch).

The initial control launches132 CTAs, four complete pipeline stages, one RS fragment set and a192-math/48-producer register budget (30720 registers/CTA). Single-fragment execution explicitly prefetches scales before promotion. A successful native build is required before any test, and actual cubin resources must be inspected before launching a264-CTA follow-up. The existing private BM8 SF allocation growth and dense-route tiling tradeoff remain; this is not a retained integration.

Validation uses ten independent random/hot/masked/empty/uneven B4/B8 cases, full-call DeepEP+DeepGEMM comparison and same-Graph random→hot→random. Same warm10/continuous100/9 alternating blocks and rank-max aggregation.

Generator: harness/make_bm8_one_wg.py. Native build records: offset_bm8_one_wg_build/command.json, output.log and exit_code on slime_dev1. No performance claim follows from compile success.

## Compiler and correctness fixes

screen59 failed before execution: CUDA13.0.88 cicc exited139. The private capture_nvcc.py override saves the JIT source and arguments, then intentionally exits99; screen60_capture is diagnostic-only, not a correctness attempt. compile_captured_one_wg.py reproduced the frontend crash serially on CUDA13 and12.9.86. The unmodified parent header compiles with the same command. Moving kRSWeightHalves from a function-local constexpr into a default kernel template argument removes the frontend crash; v3 then reports an ordinary assertion in the unreachable regular scatter epilogue. v4 prunes both regular epilogues for the mandatory BM8 one-WG direct path. This preserves all other geometries.

v2 also fixes a source-audit finding before any successful execution: the nonshared L1 output descriptor stores four rows, so valid_m5–8 requires two TMA stores. It now iterates occupied four-row chunks. Initial packages and failed logs remain preserved.

v4 serial compilation succeeds with CUDA13:192 registers, zero stack/local allocation. screen62 passes all ten independent cases, full-call reference and same-Graph route switching. B4/B8 relative L2 against DeepEP+DeepGEMM remains0.015219094/0.016012818. Event/wall is94.4592/94.6759us at B4 and130.7488/130.9880us at B8. This132-CTA control is slower than retained and is not promoted.

The264-CTA follow-up keeps192 math/48 producer registers (30720/CTA), adds launch_bounds(...,2), and checks dynamic shared memory against half the device capacity in its private native build. Native build passed. Source-only controls reuse the existing per-WG release/acquire arrival counter to test redundant full-math barrier cost. Their effective device flags are recorded explicitly because the copied native input flags remain unchanged.

## Completed controls: all rejected

All six completed candidates pass ten independent cases, DeepEP+DeepGEMM comparison and same-Graph random/hot switching. screens62–65 are terminal with exit0. None improves retained. No new NCU performance claim or retained commit is warranted.

| Candidate | B4 Event/wall us | B8 Event/wall us |
| --- | --- | --- |
| one-WG132 CTA, single fragment192 |94.459/94.676|130.749/130.988|
| one-WG264 CTA, single fragment192 |101.018/101.333|133.212/133.446|
|132 CTA, arrival counter |94.925/95.150|130.986/131.303|
|264 CTA, arrival counter |100.952/101.182|133.226/133.484|
|132 CTA, two fragments232 |94.507/94.738|131.085/131.325|
|264 CTA, two fragments200 |100.880/101.140|133.140/133.380|

Actual launch-register counts are192/128/192/128/232/128, respectively. All have zero stack/local allocation and no static LDL/STL instructions. Two-CTA200 math/48 producer uses31744 registers/CTA after dynamic redistribution. Evidence: analysis/one_wg_measurements.json and one_wg_resources.json.

The fragment-count controls do **not** establish overlapping decode: inspection of the INT4 step shows wait<0>, promotion and stage release before the next decode even when two fragment arrays exist. They test register layout/count and code scheduling only. The next distinct experiment returns to retained BM64 and adds two genuinely outstanding K128 batches with separate accumulators/SFs, wait<1>, ordered promotion and a final drain. It is not the earlier barrier-pairing experiment.
