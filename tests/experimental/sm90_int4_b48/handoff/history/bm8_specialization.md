# True eight-row INT4 tile experiment

This is an isolated, unretained prototype based on offset_clean. The retained commit remains dafd8e4. No global installation or service change.

## Scope and layout

The existing Qwen H4096/I1024/E512/topk10/EP8 global token-bound4/8 predicate selects BLOCK_M8. Experts receiving more than8 tokens are split into multiple tiles by the existing scheduler; routing is unchanged. The private SM90 SF candidate set adds8, and the native extension is rebuilt so allocation, slicing and kernel offsets agree. Existing workspace metadata already uses minimum block granularity8. The larger SF-pool allocation is prototype-wide and must be scoped before promotion.

The eight-row kernel compiles only the swapped N8 register-operand WGMMA and direct epilogue. It reserves no expanded weight scratch. Four stages use eight-row A storage. Other geometry continues through the original tile selection.

## One-CTA control

offset_bm8_s4 keeps132 CTAs and the original register allocation. Its smaller shared memory cannot use the original dynamic sliced-combine slot ladder, so the first executable version uses generic chunked combine. Ten independent random/hot/masked/empty/uneven B4/B8 cases and same-Graph random→hot→random passed. DeepEP+DeepGEMM relative L2 remains0.015219094/0.016012818.

| Case | B4 Event / wall us | B8 Event / wall us |
|---|---:|---:|
|Retained control|91.595 /91.837|128.756 /128.993|
|BM8 one CTA, chunked combine|96.229 /96.496|133.867 /134.376|
|BM8 two CTA104/32, chunked combine|102.775 /103.001|138.490 /139.423|
|BM8 one CTA, compact sliced combine|91.724 /91.949|128.028 /128.335|
|BM8 two CTA104/32, compact combine|97.362 /97.599|132.085 /132.426|
|BM8 two CTA96/48, compact combine|98.048 /98.276|131.314 /132.795|
|BM8 one CTA, eight full stages|90.623 /90.892|128.568 /128.826|

Two target cubins use168 launch registers, zero stack/local allocation. The specialization alone is not a win. Evidence: screen53d, runs/offset_bm8_s4_bench_chunked/result.json, analysis/bm8_s4_resources.txt.

## Two-CTA and compact combine follow-ups

offset_bm8_two_s4 launches264 CTAs with four stages, a single RS fragment set,104 math registers and32 producer registers (30720 total per CTA). Host shared-memory accounting must fit half SM90 capacity. The initial compiled version had80 launch registers and40 stack bytes but failed numerical validation: switching to the generic single-fragment loop omitted the small-INT4 scale prefetch. The original production path does not use this single-fragment N8 configuration. The experiment now explicitly prefetches scales before WGMMA drain; failed source is saved separately and screen54b55 retests it.

offset_bm8_sliced and offset_bm8_two_sliced use compact dynamic-combine scratch: each of8 math warps owns ten512-byte input slices and one512-byte output slice,45056 bytes total. This restores SM-major token ownership while fitting the retired GEMM area. Static assertions check capacity and prohibit early-combine overlap for this specialization. Input slot summation order is unchanged. The one-CTA version passed all ten independent cases, DeepEP+DeepGEMM comparison and same-Graph switching, with the screening result above. Its small apparent advantage over retained has not been established by paired repeats and does not meet the target.

The corrected two-CTA chunked version also passed the full suite but is slower. Its cubins use80 launch registers and48 stack bytes, with21 static LDL and21 STL instructions; the inspected spill sites are in low-register scheduler/producer code. offset_bm8_two_r96p48 redistributes the same30720-register total budget to96 math/48 producer as a diagnostic. The native template argument remains104 but a documented BM8-only device constant overrides it. No measured benefit is assumed.

Both compact two-CTA versions passed all ten independent cases, DeepEP+DeepGEMM and same-Graph switching. The96/48 allocation eliminates stack allocation (80 launch registers, STACK0/LOCAL0), but remains slower than retained. Removing producer spills alone is insufficient. Neither two-CTA variant is retained.

offset_bm8_sliced_s8 keeps one CTA and doubles the complete A/SFA+B/SFB ring from4 to8 stages. This differs from rejected deep-B-only variants that left A at4. Removing expanded weight scratch and using eight-row A storage makes the full ring fit; native sizing is rebuilt and asserts capacity. This tests whether the combined full-stage wait was limited by A readiness rather than only B depth.

The eight-stage version passed the full correctness, DeepEP+DeepGEMM and same-Graph suite. Screening shows a small B4 improvement and no B8 gain. screen58 alternates retained/four-stage/eight-stage twice under the same protocol, then compares concentrated routing. The target remains unmet; no new NCU or serving speedup is claimed.

## Alternating controls and promotion decision

Two rounds of nine-block measurements, same Graph/warm10/replay100 protocol:

| Candidate | Random B4 Event us, rounds0/1 | Random B8 Event us, rounds0/1 | Hot B4 Event / wall us | Hot B8 Event / wall us |
|---|---:|---:|---:|---:|
|Retained|91.851 /91.777|128.687 /128.660|76.267 /76.555|103.315 /103.931|
|BM8 four stages|91.730 /91.210|127.743 /128.085|80.255 /80.525|129.072 /129.314|
|BM8 eight stages|90.765 /90.548|128.311 /128.303|78.675 /78.964|126.321 /126.542|

Four stages improve random B8 by about0.45–0.73%; eight stages improve random B4 by1.18–1.34%. However, concentrated B8 is24.93% slower with four stages and22.27% slower with eight. Dense experts require more eight-row tiles and weight reads. These small random-route gains do not justify replacing the retained implementation with this prototype, especially with its wider SF-pool allocation. **All BM8 candidates remain unretained and uncommitted.** The retained commit is unchanged and the target is unmet. Raw results: analysis/bm8_comparison.json and harness/screen58.json.

## Failed setup and compile records

The initial native generator had an args.config qualification typo, preserved in compile_typo.log and repaired by fix_bm8_host.py. Two launch attempts omitted the CU130 compatibility LD_LIBRARY_PATH and failed before kernel execution; both are marked INVALID. The first also preceded native build completion. New generators delete copied parent extensions and record native build exit status. A subsequent real JIT compile correctly rejected insufficient scratch for the old MXFP4 dynamic combine; screen53d selects generic chunked combine explicitly. These are not performance results.

Reproduce with /opt/sglang-cu130/bin/python, activated environment, and LD_LIBRARY_PATH=/opt/sglang-cu130/compat:/opt/sglang-cu130/lib/python3.12/site-packages/nvidia/cu13/lib. Keep GPU jobs serial and require completed native builds before launching. The usual same-Graph warm10/continuous100/max-rank/median-of9 full-call protocol is unchanged.
