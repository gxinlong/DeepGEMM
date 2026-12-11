# CTA count-aggregation controls

Both controls start from retained90d1c9b3. `head_counts_dual_warp` assigns disjoint expert sums across both dispatch warps and publishes shared ready after a64-thread join. `head_counts_u32` keeps one warp but loads only the low32 bits of each source count. Every system acquire and cleanup protocol remains. CPU instructions differ from retained; no stack/local-memory instructions. Screen127 completes7 jobs,10 timing rows,2 ten-case correctness logs and8 actual zero-local-instruction cubins.

|Control|B4 Event/wall, us|B8 Event/wall, us|
|---|---|---|
|Dual warp|87.735043/87.94747|125.158081/125.45830|
|Low32-bit loads|88.095684/88.62491|125.510721/125.78856|
|Adjacent retained|87.881279/88.10646|125.222082/125.52647|

Dual-warp apparent differences are only0.146/0.064us and do not establish a repeatable gain. Low32-bit loads regress. Neither candidate is retained or NCU-profiled. Source, raw samples and actual resources: analysis/counts_parallel_evidence.json. These initial controls do not imply generation-stress coverage; that was not run for these two candidates.
