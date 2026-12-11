# Prospective 32 KiB paired weight transport

Status: private source generator and preflight harness prepared after completed screens170–172. No gain is assumed. Screen173 first compiles both variants and checks resources, B4/generic instruction identity; only then runs original correctness,2560-generation tests and adjacent independent-process throughput controls. Native ABI, installed package and retained sources remain unchanged.

The retained B8 path issues one16 KiB packed-weight TMA for each K128 step. Its opaque format places consecutive K128 blocks contiguously within each N256 tile, and its four physical B stages are contiguous16 KiB slices. L1/L2 K counts32/8 and stage depth4 are even. This permits a candidate with one32 KiB weight copy for two consecutive stages. Logical weight traffic and arithmetic would be unchanged.

A single copy has one completion barrier, so both full readiness and empty credits must cover the pair. The earlier stage_pair experiment grouped barrier bookkeeping but retained two16 KiB copies; this proposal changes bulk transfer granularity as a separate interaction. It must compare both a barrier-only control and the32 KiB copy against retained. No gain is implied.

For B8 only, map slots0/1 and2/3 to paired full/empty barriers, initialize each full barrier for four producer arrivals, and release empty only after both consumers finish their two stages. A/SFA still contributes once per stage. B/SFB contributes twice: even slot accounts for32 KiB B plus its SFB, odd slot accounts only for its SFB. The physical layout, allocated bytes and native binding remain. Shared/full-phase mapping, first fill, wrap, next-tile phase and dense fallback all require audit. B4 remains group1.

The expected benefit is fewer B transactions/issue operations; the risks are coarser readiness and delayed empty credits. Require exact B4/generic instruction identity where applicable, resource checks, original correctness and generation tests, unchanged DeepEP comparison, and qualified full100-replay timing. Existing stage-pair outcomes and all failed controls remain preserved.


## Initial screen completed: rejected

Screen173 passes all eight jobs: both candidates pass the ten original route cases and2560 generations. All16 preflight bodies have no C7514; bounded bodies have zero stack/local instructions, while B4 and four generic bodies remain instruction-identical. B8 Event/wall is126.834/127.428us for barrier-only and125.637/125.953us for32KiB transport, versus adjacent retained controls124.066/124.299us and124.235/124.470us. B4 instructions are unchanged and its independent timings are85.989–86.410us. DeepEP errors remain0.015219094/0.016012818. The32KiB candidate is faster than its paired-barrier control but slower than retained; neither is selected. No NCU or further performance promotion is justified. All12 actual JIT bodies match preflight, with zero local instructions in bounded forms. See analysis/ldmatrix_bulk_pair_evidence.json.
