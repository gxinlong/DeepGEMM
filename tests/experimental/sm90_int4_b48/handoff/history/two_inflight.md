# Two outstanding K128 batches on retained N8

Private candidate offset_two_inflight copies offset_clean, whose kernel header was compared byte-for-byte with the formal retained package. It keeps the retained BM64 scheduler, dynamic compact/full A stages, concentrated-route fallback and host binding. Only kINT4SmallDecode/N8 is changed; N16 and larger buckets remain original.

The original INT4 step waits for the current WGMMA, promotes, releases its stage, then decodes the next stage. Merely retaining two fragment arrays does not overlap work. Earlier stage_pair candidates joined TMA barrier bookkeeping; they did not keep two WGMMA batches in flight.

This candidate has two independently fenced fragment, accumulator, bias and scale slots. Prologue issues K0. Each next slot waits for its full TMA barrier, decodes, issues and prefetches scales. wait<1> then retires the older slot, promotes in original K order and releases only the older shared stage. A final wait<0> drains and promotes the last slot. No stage is released while an outstanding WGMMA can still read it, and no fragment/accumulator slot is overwritten before completion. The per-K correction and scale expression order is unchanged.

Hypothesis: overlap next-stage availability/decode/issue with the prior WGMMA and promotion. Risks: added live registers and one extra outstanding shared stage can reduce producer lead; waiting for the next full barrier before releasing the old stage may counteract the gain. Inspect actual spills and correctness first, then full-call timing. More stages would require a separate measured follow-up, not an assumed gain.

Generator and inserted body: harness/make_two_inflight.py, harness/two_inflight_body.cuh. screen66 passed ten correctness cases, sustained complete-call DeepEP+DeepGEMM comparison and same-Graph routing changes. Event/wall B4 is96.7478/96.9652us and B8 is134.2454/134.5178us; relative L2 is unchanged. Four target cubins use168 registers with zero stack/local and no LDL/STL.

## Compiler serialization and controlled follow-up

Despite PTX wait<1>, the first generated B8 SASS contains152 wait0 and zero wait1 instructions. A serial verbose recompile reports PTXAS C7514: non-WGMMA accumulator reads within the pipeline stage force serialization. The same-template retained header has no C7514 and only12 wait0 instructions. Consequently, the slower first result is not evidence about successfully overlapping two batches.

Changing promotion to read the accumulator without modifying it does not fix C7514 (CPU-only offset_two_inflight_readonly; no GPU correctness or performance claim). Draining both batches at each K-pair boundary does: offset_two_inflight_pair has no C7514,10 wait0 and2 wait1 instructions, one per specialized L1/L2 region. It still retires/promotes K0 before K1. screen67 passed validation of this distinct generated pipeline. Actual overlapping SASS, not the presence of two arrays or a PTX wait<1>, is required evidence.

CPU controls: harness/inspect_two_inflight_compile.py, compile_source_control.py, make_two_inflight_readonly_acc.py and make_two_inflight_pair.py; logs under analysis/two_inflight_compile, two_inflight_retained_control, two_inflight_readonly_control and two_inflight_pair_control. Retained remains dafd8e4; target unmet.

## Complete-call results and scope gate

Pair/group4/group8 all pass ten independent cases, DeepEP+DeepGEMM and same-Graph switching. CPU controls for group4/group8 preserve6/14 static wait1 instructions without C7514 or spills. Event/wall B4/B8:

| Candidate | B4 us | B8 us |
| --- | --- | --- |
| pair drain |92.194/92.513|128.364/128.813|
| group4 drain |91.604/92.115|129.475/129.697|
| group8 drain |93.702/93.925|130.360/130.621|

screen69 A/B/A controls completed: retained91.089/128.690us Event, pair91.799/128.354us, retained91.565/128.853us. Pair B8 is0.26–0.39% faster, while B4 regresses. This small difference does not justify replacing the retained implementation without wider checks.

offset_two_inflight_pair_b8 restricts the new path to kINT4SmallDecode/N8/kNumStages4. The retained global-bound4 specialization has six stages and therefore stays on its original path. screen70 passed correctness, same-Graph switching and all benchmark jobs. Its matching B4 benchmark SASS is identical to retained; both matching B8 instances are identical to the pair parent. One additional B4 uneven-route template has no cached retained counterpart and is not claimed as an instruction-identity comparison. See analysis/pair_b8_sass_comparison.json.

| B8 case | Retained Event/wall us | Candidate Event/wall us |
| --- | --- | --- |
| seed202 |128.454/128.746|128.827/129.126|
| seed303 |127.664/127.887|127.744/128.025|
| hot seed101 |103.677/103.907|103.078/103.318|

The scoped seed101 candidate also measured129.332/129.566us, despite matching the prior pair candidate's B8 SASS. The earlier0.26–0.39% benefit does not reproduce across routes: seed202/303 regress0.29%/0.06%. No stable random-route gain is established. All pipeline variants remain unretained; no commit, deployment or new NCU claim. Fresh retained controls remain91.09–91.57us B4 and128.69–128.85us B8. The80% /116.25us goal remains unmet.
