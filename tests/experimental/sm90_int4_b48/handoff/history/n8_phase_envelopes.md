# Current N8 phase envelopes

Screen175 is diagnostic only. The isolated source starts from kernel checkpoint 4e4b9621. Eight preflight forms pass, generic bodies remain identical, and both exercised bounded JIT bodies match preflight with zero stack/local instructions. Probe-on/off and captured outputs are bitwise equal; DeepEP relative L2 remains 0.015219094/0.016012818.

Warm10, continuous100, ten balanced replay-order blocks; DeepEP is timed separately. Both capture orders are preserved. Each timing row averages100 replays, while phase envelopes come from the final enabled replay. Timestamps are compared only within a GPU, relative to its earliest post-PDL anchor. Envelopes overlap and are not additive. Cross-rank barriers include CTA/peer skew; combine ends at store issue, not asynchronous completion.

| Capture order | B | On Event/wall, us | Off Event/wall, us |
|---|---:|---:|---:|
|forward|4|86.655/86.884|86.795/87.044|
|forward|8|123.754/124.079|123.755/124.047|
|reverse|4|86.730/86.965|86.321/86.552|
|reverse|8|123.934/124.224|123.637/123.941|

Apparent negative probe cost in forward-capture B4 is measurement variation, not a speedup. Both capture orders are needed to qualify sub-microsecond overhead. Instrumented-off code also differs from the uninstrumented kernel.

| B8 rank4 observation | Forward, us | Reverse, us |
|---|---:|---:|
|Last math|114.336|114.144|
|Last barrier exit|117.632|117.504|
|Last cleanup exit|118.016|117.920|
|Last combine issue|118.912|118.816|

B8 rank4 has three or four L1 tiles per warpgroup. L2 begins before all CTAs finish L1, so the implementation already overlaps these phases. Last math to last barrier exit is 3.296/3.360 us; that is not pure NVLink time. Other ranks finish math earlier, consistent with the preserved active-expert imbalance. The observation does not make their entire wait removable. Existing dynamic-L1 and tail split-K trials already failed to improve B8 consistently; these new envelopes alone do not justify repeating those sweeps.

Sources: analysis/n8_phase_envelope_{forward,reverse}_summary.json, analysis/n8_phase_envelope_resources.json, runs/n8_phase_envelope_{forward,reverse}/result.json.
