# Head and pre-combine barrier screens

Status: candidates, not a retained increment. The c406966 source/native hashes remain unchanged. Screens95–98,100,102,103,105 completed33 jobs,42 timing rows and12 correctness logs. Thirty actual JIT kernels have zero stack/local loads/stores. The two compile-only barrier attempts are excluded from GPU success counts. See phase_envelopes.md for the selected diagnostic and qualifications.

## Uninstrumented full-call controls

Event/wall microseconds, warm10, continuous100, median of9 slowest-rank blocks. These are adjacent independent processes, not same-process alternation between packages; all raw samples are preserved.

|Run|Route|B4 Event/wall|B8 Event/wall|
|---|---|---|---|
|grid_direct_head_counts_bench|random|89.365/89.577|126.237/126.483|
|grid_direct_head_counts_hot|hot|73.788/74.017|100.431/100.693|
|direct_head_counts_retained_control|random|90.107/90.420|126.827/127.064|
|grid_direct_head_nonzero_counts_bench|random|90.037/90.263|126.260/126.690|
|grid_direct_head_nonzero_counts_hot|hot|72.745/72.960|100.070/100.306|
|direct_head_nonzero_retained_control|random|89.867/90.159|126.918/128.246|
|grid_combine_all_cta_wait_trap_bench|random|89.175/89.396|126.866/127.091|
|grid_combine_all_cta_wait_trap_hot|hot|73.574/73.791|100.954/101.299|
|all_cta_wait_trap_retained_control|random|89.741/90.001|127.025/127.264|
|grid_last_arrival_barrier_bench|random|88.617/88.845|126.245/126.497|
|grid_last_arrival_barrier_hot|hot|73.174/73.398|100.490/100.745|
|last_arrival_retained_control|random|89.915/90.183|127.670/128.048|
|grid_head_counts_last_arrival_bench|random|88.501/88.741|125.698/126.324|
|grid_head_counts_last_arrival_hot|hot|72.845/73.089|98.508/98.763|
|head_counts_last_arrival_retained_control|random|89.613/89.833|127.173/127.431|

Direct CTA0 counts omit a redundant histogram pass and global count round trip. Skipping zero count stores does not establish an additional B8 gain and regresses the B4 screen. The existing known-counter barrier mode saves the second grid join, but its B8 improvement is too small to establish here. The initial printf-backed assertion activated local-stack/call machinery; that CPU-only control was not tested on GPU. The trap-only private helper preserves the same consistency predicate and has zero local allocation.

The last-arrival variant uses an acquire/release arrival chain and lets the final local CTA issue the existing system-release NVLink signals. It passes10 arbitrary-scale routing cases, same-Graph route switching, DeepEP+DeepGEMM, and2560 checked Graph replays across small/generic kernel transitions on one buffer with rotating2ms rank delays. The direct-count combination passes the same expanded suite (5120 checked stress replays across the two implementations). The combined screen reduces B4/B8 Event by1.112/1.475us versus its adjacent retained control; this awaits cross-seed confirmation.

The cleaned version removes unreachable legacy histogram code; its B8 CPU function-body SASS is identical to the combined prototype. Screen106 is scheduled for independent correctness, same-buffer generation stress, FP8/MXFP4 and boundary regressions, then seed101/202/303 and hot controls. No new NCU measurement or retained commit is implied by these screens. The80% /116.25us goal remains unmet.

Evidence: [complete screen audit](../analysis/phase_head_loop_evidence.json), [metadata design](direct_head_counts_plan.md), [known-counter control](all_cta_wait_plan.md), [last-arrival protocol and validation](last_arrival_plan.md), [clean CPU identity](../analysis/head_last_clean_cpu_identity.json).

## Expanded boundary gate stopped

Screen106 passed clean B4/B8 correctness,2560 same-buffer generation replays, FP8 and MXFP4. The expanded1/2/16/17/32 boundary run stopped at the third hot B17 replay: relative L2 stayed0.003486557, but a composite check failed. The original failure log remains and no cross-seed or NCU work was launched past this gate. A diagnostic separates finiteness, routing stats and repeated-output equality on both c406966 and the candidate. The matched non-small INT4 template currently has identical function-body SASS; the unmatched non-small template is still being checked. No promotion is authorized by the incomplete gate.

## Exact-clean completion

The boundary failure is preserved and the full-order diagnostic reproduces it in c406966: 6 versus 7 non-bitwise rank-replays, all hot B17, with finite outputs, exact counts and max relative L2 0.008357267. Both non-small template bodies match retained instructions. See analysis/boundary_repeat_audit.json; this is not an all-boundary-tests-pass claim.

All eight cross-seed/hot benchmark jobs passed. Formal staged B4/B8 Event/wall is 88.273/88.504 and125.056/125.279 us versus90.038/90.255 and127.033/127.282 us. All2560 formal generation-stress replays passed; six new formal cubins match clean SASS with no stack/spills. Four NCU captures are complete; all three B8 samples are76.566/78.122/78.244% DRAM. See REPORT.md for the full table and qualifications.
