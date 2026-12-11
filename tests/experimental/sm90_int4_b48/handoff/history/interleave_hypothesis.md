# L1/L2 task interleaving on a full pool

Status: both isolated controls passed validation and regressed complete-call throughput. Neither is retained.

The retained Qwen decode configuration has64 experts per wave and effective L2 lag0: a rank's L1 work precedes its dynamic L2 tail. The sparse diagnostic found longer next-stage waits in L2 than L1, but did not distinguish activation from packed-weight readiness. Interleaving may stagger short L2 tiles/epilogues among longer L1 tiles and sustain more concurrent weight requests; it can also introduce activation dependencies or task imbalance. This is a hypothesis, not a proven cause of the current bandwidth gap.

The existing scheduler supports `lag + 1000 * group`. Both controls begin with17 active expert units of L1 (136 N tiles for this shape). `grid_lag16_group1` then alternates one L1 unit with one L2 unit. `grid_lag14_group3` groups three of each. One active expert has eight L1 N tiles and sixteen L2 N tiles, with32 versus8 K blocks. With132 CTAs, a one-unit24-tile period has stride residue12 and can assign unequal L1 fractions across CTA classes. A three-unit72-tile period has24 L1 tiles, a multiple of gcd(132,72)=12, balancing that interior fraction. Finite prefixes and the existing dynamic L2 tail still require measurement; this is not a full scheduling-cost model.

Only the scheduler template's effective lag changes, starting from the private c406966-equivalent package `offset_combine_grid_clean`. The override requires `kINT4SmallDecode`, no split-K, all local experts in the wave and `kNumRingTokens == kNumMaxPoolTokens`. A full pool has no slot reuse; the existing dependency order puts every expert's L1 before its L2. Partial rings and other shapes use the original allocation's schedule. Tile-table capacity depends on the total block count, not lag, and all TMA descriptors, stage storage, scales, prepared weights and native ABI remain unchanged. No lag-sized allocation contract is bypassed.

Screen81 validates ten independent cases, DeepEP+DeepGEMM, sustained Graph throughput and same-Graph route switching for both controls, followed by a fresh retained control. Check actual resource usage and ensure the effective lag appears in generated scheduler code. Promotion requires repeatable full-call gains across seeds and hot routes; a theoretical task-balance argument is insufficient.

## Completed screening

All seven jobs in screen81 exited successfully. Both same-template CPU controls use168 registers, no stack or spills, twelve wait0 instructions and no C7514.

| Candidate | B4 Event/wall us | B8 Event/wall us |
|---|---|---|
|lag14/group3|97.570/97.787|133.434/133.712|
|lag16/group1|97.504/97.727|140.545/140.808|
|fresh retained|90.054/90.344|126.985/127.214|

The measured loss rejects these task-order changes. It does not prove a specific bank, cache or scheduling mechanism. Follow-up readiness diagnostics preserve the retained task order and distinguish A/SFA from B/SFB completion; see loader_readiness.md.
