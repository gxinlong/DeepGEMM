# Cleanup and hierarchical completion controls

Parent90d1c9b3. The old c406 phase probe observed a4.3us last-math-to-barrier envelope, but this is not a current pure synchronization cost; the retained last-arrival change already shortened it. These are new isolated hypotheses, with no assumed performance benefit.

`head_cleanup_counts` replaces the cleanup's repeated eight-source global count sum with `scheduler.get_num_tokens(i)`. Both dispatch warps have fetched all exact counts at the head, and the scheduler register array survives the pull loop. This avoids reading the shared count scratch after it may alias combine storage. Generic paths keep their old loads; arithmetic and cleanup targets remain identical.

`head_completion_g8` and `head_completion_g16` independently replace the single132-CTA arrival chain with8 or16 groups. Every CTA reads the generation before its acquire/release group increment. Only each group's last arrival increments the original rank counter. The last group publisher therefore cumulatively acquires every CTA scatter and generation read before the existing system-release signals. All per-CTA system waits and math joins remain. Group size accounts for132 not being divisible by8/16.

The reserved HeadLL sum bank supplies padded group counters:64-byte spacing for8 groups,32-byte spacing for16 groups, within the existing512-byte allocation. These words are unused by the retained per-CTA shared-count implementation. Current-bank counters are never reset early; the existing previous-bank cleanup clears them before their next use. The original rank counter is reset only by the final publisher. This experiment is not composed with the rejected rank-wide count-cache variants, which use the same reserved area.

Screen128 runs each candidate's ten target route cases and2560 repeated Graph calls with small/generic transitions and rank delays before full-call and hot-route benchmarking. The final control uses the immutable per-CTA count package. CPU compilation precedes all GPU timing; actual JIT audit and complete results are archived after the screen ends. A successful compile or stress test is not a speedup claim.

## Completed result

All13 jobs pass, including three separate2560-call generation tests. Eighteen actual JIT kernels have zero local-memory instructions. All complete-call controls regress against the adjacent retained pair; none is retained or NCU-profiled.

|Variant|B4 Event/wall, us|B8 Event/wall, us|
|---|---|---|
|Register-cached cleanup|87.811518/88.03426|125.464315/125.94054|
|Completion groups8|88.800964/89.07314|125.825596/126.05036|
|Completion groups16|88.379517/88.60390|126.120644/126.57788|
|Adjacent retained|87.737284/88.00450|125.312004/125.59004|

The group protocols passed the stated synchronization tests but their extra atomic stage did not improve this workload. Evidence: analysis/completion_controls_evidence.json; all initial source, command, resources and raw timings are preserved.
