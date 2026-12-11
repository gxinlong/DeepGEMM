# Direct per-channel scale reads for sparse B8

Status: preparing a private experiment, not a measured improvement. Start from retained N8, without the rejected pair-barrier transport.

The retained B loader issues separate packed-weight and FP32 scale transactions per K128 slot. Scales already mostly hit L2, so this experiment does not assume a removable HBM stream. It asks whether removing the small scale TMA and its completion dependency helps the sparse path. Math instead loads the identical four FP32 scales per thread directly from the immutable prepared scale tensor. Physical scale storage, values, K128 groups and arithmetic remain unchanged.

Scope to bounded four-stage B8 and exact per-tile valid rows<=8. The B loader skips only that tile's SFB copy and its expected bytes. N8 consumers read global scales; N16/N32/shared fallback still use the existing SFB copy. B4 and generic formats must remain instruction-identical. Keep shared allocation and native binding unchanged.

Two controls distinguish latency placement: late global reads at the existing scale-prefetch point; early reads before the initial/next full-stage wait. Early reads use four register values, overwritten only after current promotion. Each uses the same per-channel addresses `[expert,K128,N]`; no next-K out-of-range prefetch is allowed. Inspect actual SASS placement and resources before attributing any result to overlap.

Risks include global-load latency, extra scalar address/register work and producer-side tile branching. Require original correctness,2560-generation checks, actual/preflight instruction matching, unchanged DeepEP comparison and adjacent complete-call Event/wall controls. A small apparent win requires balanced Graph capture order before acceptance. This experiment does not resolve the inherited checkpoint-ramp or hot-B17 limitations.


## Initial screen completed: rejected

Screen174 passes all eight jobs, including both original ten-route tests and2560-generation tests. All16 preflight forms pass; B4 and generic instruction bodies match retained. The12 actual JIT bodies match preflight; bounded bodies have zero stack/local instructions. B8 Event/wall is125.196/125.451us for late reads and125.628/125.851us for early reads. Adjacent retained controls are124.755/125.108us and124.172/124.400us. DeepEP relative L2 remains0.015219094/0.016012818. Neither candidate is selected, and no NCU speedup is claimed. These outcomes do not prove a particular cache or latency mechanism; actual-instruction source auditing is retained independently of performance.
