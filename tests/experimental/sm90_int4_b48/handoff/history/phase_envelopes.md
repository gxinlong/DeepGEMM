# Retained phase-envelope diagnostic

The selected diagnostic is grid_phase_envelope_probe_ordered (screen97), an isolated copy of c406966. It stores immediate globaltimer observations after the original PDL dependency wait. Each writer clears its own fields before recording; four per-CTA shared counters count phase callbacks. No math, scheduling or synchronization is changed. The two actual B4/B8 JIT kernels have zero stack, LDL and STL.

## Perturbation controls

|Tokens/rank|Probe on Event/wall, us|Same binary off Event/wall, us|On/off Event difference|Independent retained Event/wall, us|
|---|---|---|---|---|
|4|91.191/91.409|90.491/90.712|0.774%|89.861/90.341|
|8|126.919/127.323|126.649/126.888|0.213%|127.033/127.352|

Warm10, continuous100 then sync, nine alternating blocks, slowest rank then median. Relative L2 against DeepEP+DeepGEMM is0.015219/0.016013. Probe-off preserves instrumentation-induced code generation and cannot replace an uninstrumented control. B4 overhead is0.77%, B8 is0.21%; timestamps are diagnostic, not an exact unperturbed critical-path breakdown.

## Final replay observations

All boundaries below are rank-local offsets from the earliest post-PDL anchor in that rank. Different GPUs' globaltimer epochs are not compared. Each phase envelope overlaps other CTAs and may overlap the other phase. Do not add these columns. The barrier includes publication, CTA skew and peer skew, not pure NVLink. Combine ends after asynchronous store issue, not its drain.

|Tokens|Rank|First L1 start, us|Last L1 exit, us|First L2 start, us|Last L2 exit, us|Last barrier exit, us|Last combine issue, us|
|---|---|---|---|---|---|---|---|
|4|0|6.848|56.544|48.320|76.288|85.632|86.912|
|4|1|6.784|56.256|30.720|62.912|85.696|86.944|
|4|2|7.072|51.680|30.304|56.448|85.728|86.976|
|4|3|6.880|74.944|48.608|79.424|85.632|86.912|
|4|4|6.848|76.384|48.128|80.928|85.344|86.592|
|4|5|7.136|55.904|31.104|69.408|85.696|86.976|
|4|6|7.008|55.520|30.592|62.496|85.856|87.104|
|4|7|6.848|56.672|31.680|70.912|85.664|86.944|
|8|0|6.912|80.512|53.600|104.576|120.960|122.240|
|8|1|6.944|79.744|53.312|102.560|120.960|122.304|
|8|2|6.976|75.264|52.192|88.320|120.992|122.304|
|8|3|6.720|80.960|55.328|108.800|120.736|122.048|
|8|4|6.336|102.656|69.152|115.904|120.192|121.440|
|8|5|6.912|80.448|54.464|104.544|120.992|122.464|
|8|6|6.784|79.488|51.776|94.432|120.800|122.112|
|8|7|6.816|80.320|54.304|99.680|120.864|122.272|

Rank4 B8 has3–4 L1 tiles per WG and2–8 dynamically assigned L2 tiles. L1 envelopes finish at102.656us, final math at115.904us, final barrier exit120.192us, and final combine store issue121.440us. Combine owner's own issue interval is1.056–1.248us (median1.152us). The4.288us math-to-barrier tail includes skew and cannot all be assumed removable. First L1 work starts6.336us after the earliest anchor. These observations motivate isolated metadata and barrier controls, while the main computation remains dominant.

The first probe (screen95) did not clear fields for phases absent from the final B4 replay;14 stale WG-phase records were detected. Its B4 phase analysis is invalid. The reset probe (screen96) resolved stale fields but made global diagnostic stores before the PDL wait. Both are superseded by the ordered version; their raw results remain archived, and are not used for conclusions.

Evidence: [ordered analysis](../analysis/grid_phase_envelope_probe_ordered_bench_summary.json), [raw words and timing samples](../runs/grid_phase_envelope_probe_ordered_bench/result.json), [uninstrumented control](../runs/phase_envelope_ordered_retained_control/result.json). No performance implementation was promoted by this diagnostic.
