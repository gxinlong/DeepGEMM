# Current receive-count checkpoint phase diagnostic

Parent90d1c9b3. `counts_phase_envelope_probe_v2` uses the previous ordered diagnostic method, but puts its four counters after the65-word count cache in the unused512-byte scale region. Its global trace stores remain after the PDL wait. The first generated version stopped on a non-unique source replacement (two warp0 blocks); it was never compiled or executed, and its package/script/error log are preserved.

Two actual B4/B8 JIT kernels have zero stack/local instructions. Probe on/off use the same instrumented binary. Complete Graph Event/wall is88.610/88.828 versus87.920/88.144us for B4 (0.785% Event perturbation), and124.417/124.729 versus124.366/124.588us for B8 (0.040%). Separate uninstrumented retained controls are87.777/88.153 and125.240/125.455us. Instrumented-off code generation is not the original kernel; the lower B8 instrumented timing is not a production optimization claim.

All times below are relative to the earliest post-PDL timestamp in that rank, from the final enabled replay. Different GPU clocks are not compared. Envelopes overlap, and the synchronization interval includes peer/CTA skew. Combine ends at store issue, not at asynchronous completion.

|Tokens/rank|Rank|Last math, us|Last barrier exit, us|Last cleanup exit, us|Last combine issue, us|
|---|---|---|---|---|---|
|4|0|74.848|83.552|83.968|84.832|
|4|1|61.696|83.616|84.032|84.896|
|4|2|54.144|83.456|83.840|84.768|
|4|3|80.256|83.424|83.840|84.768|
|4|4|76.704|83.168|83.552|84.448|
|4|5|70.144|83.616|84.000|84.896|
|4|6|60.864|83.744|84.128|85.056|
|4|7|70.016|83.552|83.968|84.864|
|8|0|103.328|118.272|118.688|119.584|
|8|1|101.376|118.560|118.976|119.904|
|8|2|87.936|118.304|118.688|119.648|
|8|3|107.168|118.304|118.720|119.648|
|8|4|114.208|117.472|117.856|118.752|
|8|5|103.200|118.208|118.624|119.552|
|8|6|93.536|118.464|118.848|119.808|
|8|7|97.312|118.144|118.528|119.488|

Rank4 B8 first math starts5.056us after its anchor. Last L1 exit is99.232us; L1 has3–4 tiles per WG and L2 has2–9 dynamically assigned tiles. Last math to barrier exit is3.264us, not pure NVLink time. Cleanup takes at most0.448us and ends before the final combine issue on all ranks in this observation; the rejected cleanup-count micro-change therefore has no demonstrated critical-path opportunity. Combine issue intervals are1.024–1.248us. No additive decomposition or exact unperturbed latency is claimed.

Evidence: analysis/counts_phase_envelope_probe_v2_bench_summary.json, runs/counts_phase_envelope_probe_v2_bench/result.json, runs/counts_phase_v2_retained_control/result.json.
