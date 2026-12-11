# Split K128 packed-weight transport

Parent: validated head/barrier source e902d3d9b7069c22c91b4aa50366c60f1676d81d. B8 full-call Event/wall is125.056/125.279 us; all three NCU samples remain below80%. Prior probes found packed B/SFB readiness lagging A, while adding ring depth regressed. This experiment changes transaction granularity within each existing K128 stage, not arithmetic granularity or ring depth.

Scope: existing small INT4 Qwen specialization with four compile-time stages, cluster1, tiled packed weights and per-K128 activation/weight scales. B4's six-stage specialization and generic formats remain on their original path. Split a16KiB packed B tile into two contiguous8KiB transfers (K32 groups0/1 and2/3). The existing full barrier covers A/SFA, B half0 and all SFB; a second barrier covers B half1. Put the extra four8-byte barriers in unused INT4 block-weight-SF scratch, with static alignment/capacity and format checks. Keep the original empty barrier and release only after both halves are consumed; initialize and fence both sets before any producer uses them.

Two controls: transport-only waits for both halves before unchanged math; overlap waits for half0, decodes/issues its six WGMMA operations, then waits/decodes/issues half1 while preserving the same accumulator's K order. Each output and bias accumulator is initialized only on K0, accumulated through K96, corrected and promoted exactly once perK128. Separate fragment halves stay live until the final wait. N16 and larger/shared-operand fallbacks wait for both halves and use the old math. No prepared weight, scale, descriptor, native allocation or routing change.

Risks: additional TMA/barrier/commit instructions may exceed the benefit of earlier readiness; compiler accumulator serialization may defeat overlap. Inspect actual CUDA13 JIT SASS, C7514, stack/spills and B4 identity before GPU testing. Then ten routing cases, same-Graph route switching, hot routing and full-call Event/wall against the parent, serial jobs, warm10/replay100/median9. Only a repeatable gain justifies cross-seed/formal/NCU promotion. Preserve failures and reject slower variants.

## Completed screening

Both candidates are rejected: nine jobs passed, four correctness/switch logs, ten timing rows and eight actual JIT kernels with zero stack/local instructions. Transport-only B4/B8 Event/wall is88.314/88.565 and125.766/126.044us. Half-ready overlap is88.570/88.795 and125.772/126.008us. The adjacent retained control is88.332/88.558 and125.116/125.340us. Hot B8 is101.858/102.510us for transport-only and100.407/100.652us for overlap; prior retained hot observations are98.5–99.4us, and no benefit is established.

CPU and actual JIT controls are separate evidence. CPU controls have168 registers, no stack/spills and no C7514. The overlap SASS contains six N8 QGMMA operations, a second-half transaction-barrier wait and decode, then six more QGMMA operations accumulating into the same R32/R28/R24 outputs, followed by one final wait0. Thus overlap was emitted; the failed timing is not explained by a missing implementation. It does not establish the hardware mechanism causing the loss.

No new NCU collection or retained source change is justified. See analysis/half_b_evidence.json for all measured results, routing tests and per-template identity/resource checks.
