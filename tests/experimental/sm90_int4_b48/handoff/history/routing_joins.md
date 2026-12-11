# Bounded-routing join controls

Parent90d1c9b3. These are initialization/routing joins, distinct from the rejected per-tile math-prologue barrier experiment. In the head-only path only CTA0 writes source slots or publishes histogram counts.

ControlA guards the two routing/histogram64-thread joins and the final pre-flag64-thread join so that nonzero CTAs skip them only in the bounded head-only path. Those CTAs perform no routing/histogram access and publish no source-count flags. Their128-thread tile-table publication join, system-acquire64-thread join, count-cache publication and dispatch/math join remain. CTA0 and all generic paths keep every original join.

ControlB independently removes only the final pre-flag64-thread join for the bounded head-only path, including CTA0. The previous histogram64-thread join already orders all source-index/count stores, and the later128-thread tile-table join includes both dispatch warps before flags are released. There are no additional head-only global count stores between that join and the final join being removed. The system release flags, subsequent system acquires and64-thread join remain. No epilogue, mainloop or generation-barrier change.

Both use CTA-uniform predicates, keep named-barrier participant counts consistent, and preserve generic code. Require CPU zero-stack/local checks,10 target route cases,2560 bank-generation stress and complete-call/hot controls. Serialize behind screen137. Only repeated instruction-matched throughput could establish a gain; source redundancy alone is not performance evidence.

## First complete screen

All nine jobs pass, including two2560-call generation stresses. Event/wall B4/B8: nonzero87.967358/88.19993 and125.425282/125.72449us; last88.002882/88.25044 and125.208321/125.51615us; adjacent90d control88.024960/88.40340 and125.389118/125.62845us. Differences are small: the last-join B8 screen gain is only0.181us and has no repeated same-process evidence. Neither is retained; no NCU gain is claimed. Exact commands and raw samples remain in screen138.
