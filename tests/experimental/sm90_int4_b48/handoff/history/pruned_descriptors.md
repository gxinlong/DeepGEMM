# Omit unused bounded-INT4 descriptor prefetches

Parent e902d3d9, independent of the prologue barrier candidate. The retained kernel emits seven `UTMACCTL.PF` instructions per CTA. In bounded tiled INT4, both B operands and both activation-scale operands use descriptor-free bulk TMA. Their four tensor descriptors are never consumed on that specialization, including concentrated routes; only activation A and the L1 output use tensor descriptors.

Keep the three used prefetches and remove four unused hints only under `kINT4SmallDecode`, with a static tiled-INT4 guard. Preserve all actual copies, synchronization, descriptor parameters, memory allocation and arithmetic. Generic paths retain all seven hints. This tests a small front-end/setup cost, not a reduction of weight traffic.

Compile and test only after screen117 exits successfully. Require actual three-prefetch SASS, no local stack/spills, target correctness, route switching, hot routing and the complete Graph comparison. Do not promote an unrepeatable sub-percent difference.

The initial CPU compile failed because the guard referenced local constexpr kMXFP4Tiled before its declaration. Original source and compile failure are preserved; no GPU run was started. The v2 candidate uses its equivalent template predicate kMXFP4Weights && kMXFP4DecodeMode>=3 at that earlier program point, with a new package/cache/run specification. This is a compile-only correction, not a numerical failure or performance result.

## Completed result

All five screen118v2 jobs pass. Candidate B4/B8 Event88.219519/125.094404us and wall88.61165/125.32147us; adjacent retained88.187199/125.164156us Event and88.40832/125.58885us wall. B8's0.070us Event difference is0.056%, while B4 Event/wall regresses. No convincing complete-call gain; reject without NCU or promotion. Hot Event73.227839/99.742718us. CPU SASS verifies exactly three UTMACCTL.PF,168 registers and no local instructions/stack/C7514. See analysis/pruned_descriptors_evidence.json for actual JIT audits.
