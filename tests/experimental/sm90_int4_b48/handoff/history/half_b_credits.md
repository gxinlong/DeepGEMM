# Independent packed-B half-stage credits

Parent: retained e902d3d9, using the rejected but correct half-ready overlap candidate as the mechanical starting point. Scope remains bounded INT4, four stages, no split-K/cluster/early-combine. B4's six-stage specialization and generic FP8/MXFP4 remain unchanged.

The previous half-ready candidate split 16 KiB K128 B loads into two 8 KiB transfers but retained one late empty credit. This hypothesis additionally retires each half after decoding it to registers, while A remains protected until the final WGMMA wait. Eight full and eight empty barriers fit in idle INT4 weight-SF scratch; neither the shared-memory allocation nor weight layout changes. The original full barrier now covers A/SFA plus SFB. B0's empty credit also protects SFB: all math warps prefetch their K128 scale products before returning it. The loader publishes SFB before waiting for B1 credit. Other token buckets wait for both halves and return both credits at their original late release.

Ordering requirements: generic-proxy B/SFB reads precede `fence.proxy.async.shared`, warp synchronization and the per-warp empty arrival. All eight math warps release each half once. Stage/parity advance remains the original four-K128-stage ring; half index is twice the stage plus half. K128 accumulator and bias correction order remain unchanged. The A empty barrier is released only after WGMMA completion. No producer may overwrite SFB before every consumer has cached its scale products.

Acceptance: compile/resource/SASS audit first, then target FP32 correctness, DeepEP+DeepGEMM complete-call comparison, route switches, hot route and 2560 repeated graph calls with rank delays. Warm10/replay100 and nine alternating blocks remain unchanged. Reject a slower candidate without NCU; gains need repeated seeds and matched NCU before promotion.

## Completed result

All six screen116 jobs pass, including route switching and2560 generation-stress calls. Candidate B4/B8 Event is87.807360/126.093760us and wall88.04141/126.32708us. Adjacent retained control is88.806400/125.108480us Event and89.03531/125.53797us wall. B4 uses the unchanged six-stage specialization; its difference is not a half-credit gain. B8 regresses0.985us Event. Hot B8 is104.282236us, also worse than recent retained~99us. Reject the candidate; no NCU or commit. The CPU control has168 registers, zero stack/local instructions and no C7514. Actual JIT audits and complete results are in analysis/half_b_credits_evidence.json.
