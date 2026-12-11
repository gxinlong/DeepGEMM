# Static grid-wide sliced combine

Status: prototype validated with a repeatable full-call gain; control variants and clean implementation remain under validation. No retained commit yet.

Earlier early-combine and no-defer variants passed but did not improve the full call. The retained small-decode path dynamically assigns512-byte slices within the CTA owning a token. With four/eight local tokens only four/eight CTAs perform this work, each with sixteen slices. The phase trace's busiest-rank combine issue envelope was3.264us; it is diagnostic rather than an additive latency budget.

`offset_combine_grid` assigns the linear (token,slice) item to `sm + warp * num_sms`, striding by the complete grid's combine-warp count. For B8,128 items spread over128 CTAs, one warp each. All items have exactly one owner, including uneven/empty local ranks. It removes the now-unused dynamic shared worklist initialization only in `kINT4SmallDecode`. The existing all-rank barrier, dispatch rendezvous, TMA staging, ascending valid-slot FP32 reduction, cast and final store drain are preserved. Hot routing still uses the retained math fallback and this same combine, since token ownership does not depend on expert occupancy.

The B8 compile control succeeds without C7514 and retains12 wait0 instructions. Screen72 runs the ten independent cases, the same Graph with ten warmups and100 consecutive replays across nine alternating blocks, and same-Graph route switching. A potential improvement must reproduce against fresh retained controls and routing seeds before promotion.

## Prototype validation

Screen72 completed all three jobs. Independent arbitrary-scale correctness and same-Graph random/hot switching passed. DeepEP+DeepGEMM relative L2 was0.015219094/0.016012818 for B4/B8. First Event/wall medians:90.151/90.431us and127.449/127.693us. The CPU compile has168 registers and zero stack/spills.

Screen73 uses fresh controls, two further seeds and hot routing. All jobs passed, and each candidate/reference pair has the same numerical error.

| Route / seed | Retained B4 Event / wall, us | Static B4 Event / wall, us | Retained B8 Event / wall, us | Static B8 Event / wall, us |
|---|---|---|---|---|
|Random101, A/B/A|91.689/92.010;91.659/91.880|90.007/90.251|128.738/129.814;128.794/129.026|126.690/126.981|
|Random202|97.996/98.229|95.909/96.149|128.247/128.485|126.000/126.277|
|Random303|92.448/93.013|90.891/91.204|127.991/128.215|125.834/126.075|
|Hot101|76.499/76.732|74.705/74.931|103.431/103.666|101.652/101.875|

This is a1.56–2.09us B4 and1.78–2.25us B8 reduction across these controls, not a new80% or serving claim. The first B8 control has a larger wall/Event gap; both values are retained in the table. A CPU enumeration of both proposed owner maps verifies exact coverage and no duplicates for every local token count0..8.

Screen74 compares the same map with L1-bypassing `ld.global.cg.v4.u32` loads (all valid slots loaded before ordered reduction) and a four-active-warps-per-CTA assignment. It preserves cache visibility for reused workspace; it does not use read-only non-coherent `__ldg` on mutable combine data. Screen75 will validate a clean form sharing the original TMA/reduction/store body with the dynamic path, including B16/17/32 and FP8/MXFP4 regressions.

Both screen74 controls passed ten cases and same-Graph switching. Direct global loads measured B4/B8 Event89.844/126.903us (wall90.082/127.149), and four active warps per CTA90.277/127.108us (wall90.522/127.541). Neither establishes a B8 improvement over the simpler static TMA path; neither is selected.

## Clean implementation

`offset_combine_grid_clean` shares the original sliced-combine load/reduction/store body. Only item ownership, item count and unused shared-worklist initialization change for `kINT4SmallDecode`. Each element still visits the same valid slots in ascending order. Screen75 passes ten independent cases, DeepEP+DeepGEMM, same-Graph changes, B16/17/32 and FP8/MXFP4. Event/wall: B4 89.865/90.096us, B8 127.202/127.425us.

The same-template B8 SASS differs from the standalone prototype, so prototype controls alone are not accepted as exact-final-code evidence. Screen76 adds fresh controls for this cleaned code at seeds101/202/303 and hot routing. Both versions retain168 registers with no stack/local allocation; all compiled candidate cubins are archived in `analysis/combine_grid_resources.json`.

## Matched NCU captures

NCU2025.2.1, `--clock-control base --cache-control none`, same Graph primed then warmed10 times, three main kernels on rank4 with seven ordinary peers. All three main samples are included. Priming actions are excluded.

| Case | Main durations, us | DRAM, % | Read range, MB |
|---|---|---|---|
|B4 dafd8e4 control|94.432/95.008/93.504|67.597/67.225/68.299|213.820–213.835|
|B4 clean static combine|92.032/92.448/93.632|69.349/69.081/68.272|213.801–213.814|
|B8 dafd8e4 control|135.232/131.552/131.360|73.773/75.873/75.963|334.247–334.282|
|B8 clean static combine|130.624/129.408/129.376|76.690/77.423/77.481|335.490–335.655|

Counter-derived SM rate is1.43–1.47GHz and DRAM2.617–2.619GHz. B8 read traffic is about1.3MB greater for the candidate, so the DRAM-percentage change is not entirely a duration change; useful-weight accounting remains unchanged. The B4 control observed keepalive workers only early in process startup: they disappeared at9.028s, before the priming log at21.572s and all three main logs at22.074s. No workers were observed in the other three captures. Coarse0.5s telemetry does not establish exact absence of interference.

Raw reports are `profile/int4-b48-grid-{control,combine-clean}-b{4,8}-r4-20261211`; `analysis/grid_combine_ncu.json` preserves each action and its clocks. Neither the80% hardware DRAM target nor the116.25us full-call target is met.

## Exact-code acceptance and staged validation

All eight screen76 jobs passed. Exact-clean seed101/202/303 B4 reductions are1.867/1.919/2.133us and B8 reductions1.784/2.201/1.964us. Hot B4 improves75.829→73.947us and hot B8 103.514→101.276us. The header was then staged in the retained worktree without changing native bindings or prepared weights.

Screen77's formal package passed DeepEP+DeepGEMM and route switching: B4 Event/wall89.915/90.140us and B8 127.805/128.335us. The slower B8 observation prompted an actual newly-compiled-cubin comparison (two cubins, both function-body SASS identical to the clean candidate) and a final adjacent old/new pair through the same formal test entrypoint. Screen78 passed: old B4/B8 Event90.848/128.385us, new90.188/127.043us; old wall91.063/128.768us, new90.452/127.269us. This confirms a smaller positive gain without discarding the preceding variation. No further repetitions are needed to establish this scoped increment.

Only the cleaned static TMA ownership implementation is selected for the next local checkpoint. The39 jobs in screens71–78 all completed successfully. The unchanged native extension SHA256 is11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578. No global installation, push or service update is part of this loop.
