# Dynamic first-GEMM ticket controls

Parent90d1c9b3. The current one-wave schedule assigns L1 tiles round-robin to CTAs; L2 tail tickets are dynamic. Two isolated candidates add a monotonically increasing L1 ticket in the reserved alternating HeadLL sum bank. `all` dynamically assigns every L1 tile. `after_first` preserves each CTA's original first tile and only dynamically distributes indices≥132, avoiding a startup atomic burst. The reserved word is not combined with the rejected rank-cache or grouped-completion experiments.

Each publisher walks its monotonically increasing expert-major ticket sequence, publishes the same compact tile entry, and invokes the unchanged B loader. It checks table capacity before fetching work and leaves space for the end marker. Aggregate existing table capacity covers both GEMMs; a full CTA stops taking new work so remaining CTAs can consume it. L2 begins only after a ticket exceeds the L1 range, so every L1 tile is assigned; pending L1 work does not wait on L2, and unchanged L2 arrival masks protect its activation dependencies. No full-grid barrier or host synchronization is added. Generic, lagged, split-K and cluster-pair schedules retain the original branch.

Screen129 validates target routes and2560 generation calls per candidate before continuous100 timing, hot routing and an adjacent immutable retained control. CPU audits precede GPU work. Numerical success alone does not demonstrate load balance or a speedup.

## Same-process result and B4 scope

The complete-header fixture reuses the verified v2 selector binary; its0/1/2 selectors mean retained/all-dynamic/after-first. All six CPU and actual-JIT instruction bodies match independent candidates. All four jobs pass bitwise output comparisons on shared inputs and the same symmetric buffer, including captured Graph outputs. No changed tolerance.

|Route/seed|B4 all-dynamic paired Event delta, us|B4 after-first delta, us|B8 all-dynamic delta, us|B8 after-first delta, us|
|---|---|---|---|---|
|Random101|-1.383686|-1.268482|-0.961285|-1.022720|
|Random202|+0.002556|+0.249596|+0.440960|+1.964483|
|Random303|-0.408640|-0.444479|+0.082884|+2.101440|
|Hot|-4.017596|-1.063042|+0.984955|+1.492481|

Both B8 dynamic choices are rejected for mixed/regressing performance. All-dynamic B4 is beneficial for two random seeds and hot routing; seed202 is neutral (Event+0.002556us, wall-0.02997us), not a claimed speedup. The B4 candidate therefore enables it only for `kINT4AdaptiveA`, the host's six-stage global-bound4 specialization. B8 and generic schedules keep the retained code.

Screen132 passes target cases,2560 generation calls, FP8, MXFP4, route switching and benchmarks. Eight exercised actual JIT templates match the intended independent references: B4 equals the validated all-dynamic source; B8 and exercised generic templates equal90d1c9b3. No new stack/local instructions. The old generic hot B17 repeat-equality qualification remains; instruction identity is scoped to exercised templates. Matched B4 NCU is pending; no additional retained commit yet.

Evidence: analysis/dynamic_l1_pair_evidence.json, analysis/dynamic_l1_pair_fixture.json, analysis/b4_dynamic_l1_preflight/result.json, analysis/b4_dynamic_l1_sass.json.

## NCU qualification and formal staging

All initial and repeat samples are retained. Initial trial B4 has an unexplained285.696us first main sample, followed by88.320/88.704us. Two complete matched reruns do not reproduce that excursion: repeat1 control90.048/90.080/89.696 versus trial90.048/87.392/87.552us; repeat2 control89.696/90.080/89.120 versus trial89.440/87.680/88.576us. Trial DRAM utilization spans70.881–73.210% in reruns. No sample is dropped and the first outlier's cause is not established. Coarse telemetry observes no keepalive worker but does not rule out other interference.

The accepted B4 case rests on instruction-matched same-process Graph throughput across the specified routes/seeds, with seed202 neutral, and full numerical/generation qualification. The anomalous NCU sample prevents claiming uniformly lower latency. Formal staging will copy both exact headers to the isolated retained worktree, run adjacent old/new complete-call benchmarks,2560-generation checks and generic FP8/MXFP4 checks, then compare every newly generated function body against the qualified candidate before any local commit. B8 remains unchanged.

Formal screen134 completed all five jobs. Eight fresh formal function bodies exactly match the qualified candidate. Independent B4 old/new Event87.541761/86.714239us, wall87.75728/86.94216us; B8 old/new Event125.351038/125.312643us, wall125.59463/125.72452us is mixed measurement variation with unchanged instructions. The change is locally retained as28210323fd4deb269ea5d8346509773a9644d110, parent90d1c9b3; no push/global install/service change. Exact headers, native hash, scopes and qualifications: analysis/b4_l1_retained_commit.json.
