# Loader and readiness loop, screens79–88

Retained remains **c406966e8168981ec8a3fc471836d4082112b99e**, clean and byte-identical to the accepted static-combine kernel. The owner checkout remains cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681. No new implementation is promoted, installed globally, pushed or deployed. The80% DRAM /116.25us B8 goal remains unmet; the latest accepted NCU evidence is still76.690–77.481% and the final retained pair remains90.188/127.043us Event.

## Completed controls

All38 jobs in screens79,80,81,82,84,85,86,88 exited0. The archive contains33 measured rows,20 correctness/switch logs,43 actual JIT resource records and15 CPU compile controls. Full-call methodology remains warm10,100 continuous Graph replays then synchronization, independent wall/Event averages, nine alternating blocks and slowest-rank aggregation. DeepEP+DeepGEMM seed101 relative L2 remains0.015219094/0.016012818 for B4/B8, below the unchanged0.03 tolerance. Arbitrary-scale independent cases use the separate0.015 tolerance.

| Case | B4 Event/wall us | B8 Event/wall us |
|---|---|---|
|vector swizzle|90.401/90.634|126.497/126.727|
|vector load batching|89.994/90.218|126.567/126.855|
|vector retained control|88.982/89.201|126.556/126.791|
|L1/L2 group3|97.570/97.787|133.434/133.712|
|L1/L2 group1|97.504/97.727|140.545/140.808|
|interleave retained control|90.054/90.344|126.985/127.214|
|split full-barrier control|90.605/90.830|126.967/127.452|
|B leader only|90.595/90.829|126.663/126.904|
|SFB before packed B|89.931/90.164|127.445/127.668|
|B-issue retained control|89.925/90.168|126.940/127.186|
|loader warp XOR2|89.977/90.439|127.201/127.675|
|swap A/B loader warps|89.952/90.266|126.794/127.539|
|placement retained control|90.156/90.374|126.903/127.135|
|producer registers56|89.669/89.902|127.032/127.280|
|producer56 retained control|90.296/90.570|126.830/127.075|

The vector layout achieves the intended scalar-to-vector LDS change but no repeatable complete-call gain. Interleaving regresses both bounds. B-leader and warp-placement B8 differences are below0.3%, with regressions in B4 or wall timing; they do not support promotion. Producer56 has a0.69% B4 screening improvement but a0.16% B8 regression; no cross-seed B4 benefit is established. These remain isolated, uncommitted experiments. See offset_vector_hypothesis.md and interleave_hypothesis.md for layout/schedule details.

## Separate A/SFA and B/SFB completion

The split control keeps the original physical stages, depths and shared empty-ring releases. A/SFA and B/SFB each receive an independent one-arrival full barrier. The extra B barriers fit idle block-weight-SF scratch; INT4 per-channel SFB uses its pipeline stages, and stage-mode0 has no conflicting junk stores. The plain control passed ten independent cases and same-Graph route switching. It is a diagnostic control, not a retained optimization.

The first polling probe compiles with32 bytes stack,68 bytes spill stores and88 bytes spill loads. Its actual JIT SASS has22 LDL and17 STL instructions. Immediate timestamp stores did not remove those spills; that second version was compiled only. Their timing cannot be treated as an unperturbed mainloop.

The serial-wait probe moves tile counters into checked shared scratch, records first-poll A/B readiness and then timestamps the ordered A and B waits. It has168 launch registers and no stack/spills or LDL/STL. Probe on/off Event is127.764/127.612us; wall127.990/127.828us, an on/off Event difference of0.119%. Rank4 L1 first-poll masks are156 both-ready and108 A-only; L2 has62 both-ready and202 A-only, out of264 WG samples per phase. The L2 median ordered B-minus-A observation is448ns, versus32ns when both were already ready. The observed timer quantum is32ns. B timestamps cannot precede A by construction; the masks, not the lack of negative gaps, establish which operand was ready first.

Each WG contributes one selected K step from the final probe-enabled replay: L1 tile1/K8, L2 tile2/K3. These are neither100-replay distributions nor whole-kernel critical-path percentages. Probe-off keeps instrumentation-induced machine-code changes.

## Paired producer and consumer timeline

The added B-producer probe stamps before its empty wait, after that wait, and after issue plus warp rendezvous. It records K9/K4 for the same L1/L2 tiles, and matches expert/N/K identity against both consumer WGs. All132 producers and264 consumer samples match per rank/phase. The original48-register producer probe has an8-byte stack and4-byte spill load/store and was compiled only. The measured version uses the existing producer-WG slack:128*56+256*224=64512 registers, with unchanged math budget. Both its CPU control and actual JIT binary have168 launch registers and zero spills. The uninstrumented56-register control is included in the table above.

| Rank4 selected phase | Producer empty-wait region ns | B-issue region ns | Issue-end lead before consumer entry ns | Issue-end to observed B-ready ns | Observed B minus A ns |
|---|---|---|---|---|---|
|L1|256.0|160.0|1632.0|1952.0|64.0|
|L2|1152.0|192.0|1152.0|1792.0|544.0|

The measured probe on/off Event is127.331/127.578us; wall127.550/127.818us. The-0.194% signed difference is a diagnostic timing observation, not a probe speedup. All rank4 sampled issues finished before consumer wait entry. L2 first-poll masks are59 both-ready,191 A-only and14 neither-ready. Regions include instrumentation/issue overhead; the completion time is a consumer observation, not a hardware TMA completion timestamp. Do not add medians or label the interval pure memory service latency.

This favors a phase-specific lookahead experiment over more producer instruction changes. L2's observed issue-to-ready interval is not larger than L1's, so this evidence does not establish L2 partition camping. The next proposal is B4 during L1 and B7 only during L2, scoped to bound8, with explicit generation/aliasing checks and the original concentrated-route fallback. Earlier all-phase deeper rings failed; the new phase scope must earn its own complete-call result. See l2_bring_hypothesis.md.

## Evidence and terminal state

analysis/loader_loop_evidence.json contains terminal jobs, measurements, correctness logs, actual JIT resources, CPU controls and hashes. analysis/grid_readiness_probe_serial_bench_summary.json and analysis/b_issue_probe_summary.json preserve all ranks and qualifications. analysis/manifest.json and patches/ archive155 packages and481 total measured rows across all loops. No new NCU performance claim is made for rejected candidates. Final archive audit UTC2026-12-10T19:48:10.995738+00:00 observed no compute applications; it did not stop the machine's keepalive supervisor.
