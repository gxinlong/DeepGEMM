# Publish bounded routing counts before local table initialization

Parent e902d3d9. Its CTA0 has completed every source-index and histogram store after the second named dispatch barrier in the direct-count branch. The system-release count flags are still delayed until after local tile-table clearing, the dispatch/loader rendezvous and a later dispatch barrier. Other CTAs already wait on these flags before pulling input rows.

Move only the bounded INT4 CTA0 flag stores immediately after that histogram-completion barrier. This barrier cumulatively orders all source-index/count stores before each system-release flag. Keep the original table initialization, loader rendezvous, remote acquire waits, previous-bank cleanup, dispatch/math join and all tail protocols. The later publication is skipped only for this already-published path. Generic formats/routes keep their previous code. No count flag is reused early: launch dependency/parity handling and alternating-bank lifetime are unchanged.

Hypothesis: overlap flag propagation and remote readiness with CTA0's local table initialization. This is a small critical-path reduction, not a change to communication volume. Compile/resource check, ten target routes, same-Graph switches and complete-call/hot controls precede promotion; a benefit additionally requires generation stress and matched NCU. Preserve all three NCU samples and the existing generic B17 qualification.

## Initial screen

Five jobs passed. B4 Event/wall88.115/88.354us versus88.442/88.689us retained. B8 Event125.108 versus125.279us, but wall125.629 versus125.507us; this small mixed result is not sufficient for promotion. Hot B4/B8 Event72.113/98.860us. A three-seed adjacent repeat plus2560-replay generation stress follows before deciding whether the apparent gain is repeatable. CPU control168 registers, zero stack/spills, no C7514.

## Cross-seed rejection

All seven follow-up jobs passed, including2560 generation-stress calls. B4 old→new Event: seed20293.654→94.313us, seed30389.133→89.053us, seed10188.176→88.083us. B8:124.463→124.381us,124.062→123.924us,125.286→125.377us. The mixed signs and small B8 changes fail the promotion gate; seed101 wall also regresses125.970→126.153us. Preserve this correct but unretained candidate and do not claim a repeatable gain. No NCU promotion capture is warranted.
