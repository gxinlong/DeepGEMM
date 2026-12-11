# Current experiments

Retained4e4b9621 adds bounded N8 LDSM loading to28210323. Three same-process sparse-route seeds improve for B4/B8, with a repeated approximately0.5% hot B8 regression accepted and documented. Formal editable checks pass; the owner dev, global package and service remain unchanged. Stable80% DRAM /116.25us B8 remains unmet. See REPORT.md and checkpoint_n8.md.

Expanded checkpoint-ramp uneven B4/B8 fails the original0.015 threshold on both parent and trial; all ten same-process cases are bitwise equivalent. This inherited failure and prior hot-B17 repeat issue remain unresolved and are not relabeled passing.

The lean rank4 NCU set is complete: N8 B8 126.144/125.760/124.608us and79.215/79.439/80.132% DRAM. Earlier outliers remain archived; one over80% sample does not establish the target.

The next private interaction control uses six compact stages for B8 on the new row-group LDSM path. It explicitly keeps B8 static L1 scheduling and B4's existing dynamic scheduling/K-group loads. A private native environment selector allows exact-SASS same-process four/six-stage comparisons. Original K128 quantization and opaque weights are preserved. Native and six-template CPU gates precede numerical/generation tests and three-seed/hot paired timing. No gain is assumed from deeper staging; older scalar-load deeper-stage variants were slower.

A separate CPU-only three-CTA investigation identifies the unspillable floor at the dense fallback N128 WGMMA. Splitting it into drained N64 operations compiles at80 launch registers but spills heavily: signed168-byte stack/342 local instructions; offset216-byte stack/743 local instructions. No three-CTA kernel is launched; residency, mapping and accuracy remain unproven, including the earlier narrow K64-vs-K128 difference.
