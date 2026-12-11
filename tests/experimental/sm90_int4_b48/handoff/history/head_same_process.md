# Same-process control of two small head changes

The prologue candidate's three independent-process B8 gains are0.031/0.374/0.282us for seeds101/202/303, while B4 is mixed. Shared receive counts improve initial B4 by0.751us but regress B8 by0.187us. These effects are small enough to require a tighter control before promotion.

A private native fixture prepends two validated literal0/1 macros during JIT code generation. Variants0/1/2 select retained behavior, single prologue barrier, or shared receive counts. The environment variable is consulted only when generating/capturing calls; each CUDA Graph freezes its own cubin. All variants share exactly the same prepared weights, inputs, routing and symmetric buffer in one process. No global installation, service or public API changes.

Capture four one-call Graphs: prologue, counts, retained control and DeepEP+DeepGEMM. Validate both candidate outputs and each captured Mega Graph bitwise against the control, then apply the unchanged DeepEP relative-L2 bound. Warm each Graph10 times, alternate forward/reverse Graph order across nine blocks, replay100 continuously and record both wall and Event totals/100. Keep all rank values and slowest-rank summaries. Report per-block candidate-minus-control differences in addition to medians. Run seeds101/202/303 and hot routing.

Before treating results as evidence, verify generated macros, all actual cubin resources, and function-body SASS equivalence to each independently validated source. The private native extension is a measurement fixture, not a production feature. No kernel correctness claim follows merely from compiling the fixture.

## First fixture rejected before interpreting timings

All four initial fixture jobs pass numerical checks, but only the two counts cubins match their independently validated instructions. Both control and prologue B4/B8 cubins differ. The common header still contains extra scheduler fields/control code; their exact contribution to the compiler differences was not isolated. Thus all screen121 timings are marked INVALID and excluded from performance acceptance. This is not evidence of a kernel numerical failure.

The v2 fixture selects three complete kernel headers and gives only the counts header its modified scheduler. The control package and scheduler remain byte-identical to retained. Six CPU-only B4/B8 compiles must match the original corresponding function-body SASS and have no stack/spills/C7514 before GPU measurements start. Actual JIT cubins will be checked again. Original failed fixture source, reports and times remain archived.

The corrected v2 CPU preflight now passes all six exact instruction comparisons (control/prologue/counts, B4/B8). Every cubin has no stack/local instructions or C7514. GPU timing is authorized by this gate; actual JIT identity remains to be checked after capture. See analysis/head_pair_v2_preflight/result.json.

## Valid v2 result

All four jobs pass and all six actual JIT cubins also match the independent sources. Inputs and captured Graph outputs match bitwise across variants; DeepEP+DeepGEMM error is unchanged. Counts candidate-minus-control paired Event medians for seeds101/202/303: B4 -0.543/-0.231/-0.587us (9/9 wins each); B8 -0.565/-1.528/-1.016us (9/9,8/9,8/9 wins). Hot B4/B8 -0.362/-1.750us. The prologue candidate regresses B4 consistently and has mixed B8 paired signs; reject it.

Seed101 control versus counts complete-call Event medians are88.109121 ->87.624960us for B4 and125.078716 ->124.447680us for B8. A difference of medians is distinct from the median of paired block differences above. Counts remains a candidate pending generic regressions, boundary diagnostics and matched NCU; this is not a target-completion claim. See analysis/head_pair_v2_evidence.json.
