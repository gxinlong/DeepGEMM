# Phase-specific B-ring depth: rejected candidates

Screens89–94 completed31 jobs, including12 correctness/switch runs and38 measurement rows. All jobs exited0. The retained c406966 source/native hashes are unchanged and the archive audit found no GPU compute processes. No NCU acceptance capture was warranted: no candidate improved full-call B8 timing.

All variants use original signed INT4 values and FP32 K128 scales. Separate B-full/B-empty state and occupancy guards allow B depth4 in L1 and7/8 in L2. The first variant retains independent A/B completion; later controls use joint completion, preserve the original L1 path, or statically enumerate L2 stage indices. B8 extra storage aliases unused expanded-B and, for B8 depth, unoccupied A rows, only when every expert has at most8 rows. Hot routing uses the original storage path. See each make_l2*.py generator for transition proofs and guards.

## Full-call results

Event/wall microseconds, warm10, continuous100, slowest rank then median of9 blocks. Each candidate passed DeepEP+DeepGEMM comparison (relative L2<0.03), independent arbitrary-scale tests (<0.015), and same-Graph random→hot→random.

|Run|Route|B4 Event/wall|B8 Event/wall|
|---|---|---|---|
|l2_deep_b_retained_before|random|88.955/89.288|126.528/126.764|
|grid_l2_deep_b7_bench|random|90.039/90.271|128.605/128.834|
|grid_l2_deep_b7_hot|hot|74.510/74.741|101.615/101.829|
|l2_deep_b_retained_after|random|90.115/90.635|126.940/127.182|
|grid_l2_deep_b7_joint_l1_bench|random|89.856/90.247|129.864/130.346|
|grid_l2_deep_b7_joint_l1_hot|hot|74.601/74.827|104.062/104.300|
|grid_l2_joint_b7_bench|random|89.559/89.793|128.508/128.739|
|grid_l2_joint_b7_hot|hot|74.008/74.237|101.866/102.100|
|l2_joint_modes_retained_control|random|89.962/90.265|127.014/127.336|
|grid_l2_joint_b8_bench|random|90.416/90.660|129.858/130.208|
|grid_l2_joint_b8_hot|hot|73.950/74.201|101.974/102.200|
|l2_b8_retained_control|random|89.807/90.110|127.050/127.312|
|grid_l2_only_b8_bench|random|89.879/90.151|129.204/129.513|
|grid_l2_only_b8_hot|hot|75.084/75.358|103.870/104.154|
|l2_only_b8_retained_control|random|90.106/90.365|127.011/127.305|
|grid_l2_only_b8_static_bench|random|89.774/90.004|128.525/128.770|
|grid_l2_only_b8_static_hot|hot|74.333/74.551|105.850/106.062|
|l2_static_retained_control|random|89.870/90.098|126.809/127.096|
|l2_depth_final_hot_retained|hot|74.579/74.943|100.688/100.942|

The final hot retained control is contemporaneous but separate from the earlier candidate jobs; do not interpret it as an interleaved same-process pair. None establishes a hot B8 gain. All six CPU controls and24 actual JIT kernels have zero stack/local spills. Of12 matched B4 templates, only the first independent B7 variant has two instruction-identical retained matches; the other variants perturb B4 code generation. These resource facts do not substitute for timing.

## Decision

Do not retain any of these six changes. More B lookahead does not remove a measured full-call bottleneck in this schedule. Sparse readiness waits cannot be treated as additive critical-path cost. The next diagnostic records full-kernel phase envelopes from retained c406966, with probe-on/off and uninstrumented controls. The80% DRAM /116.25us objective remains unmet.

Evidence: [complete audit](../analysis/l2_depth_loop_evidence.json), [design](l2_bring_hypothesis.md), [next diagnostic](phase_timeline_plan.md).
