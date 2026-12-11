# Narrow BN128 / one-math-WG experiments

Status: private experimental controls, not retained. The initial one-CTA paths are slower. The chronological notes below distinguish the K64 internal-quantization reference from the retained K128 algorithm; the original K128-reference failure remains a failure.

Current retained BM64/BN256 has two128-thread math warpgroups, each computing128 weight rows. Previous one-WG BM8/BN256 experiments instead gave one WG256 weight rows and doubled its register fragments; they were slower. A distinct possible direction is BM64/BN128 with one math WG, retaining128 weight rows per WG and the current two-half register mapping while doubling tile count. A256-thread CTA could potentially permit two resident CTAs with an appropriate register/shared-memory budget. No implementation, compile or speed claim exists yet.

The post-SwiGLU tile would be64 columns. This requires per-K64 internal L2 activation scales (the existing code has a per64 promotion path), while checkpoint INT4 weights and their per-channel K128 scales remain exact. Numerical compatibility must be checked against unchanged FP32 and DeepEP+DeepGEMM thresholds. The extra L2 promotion/issue work may outweigh load-balancing gains.

Required source audit before implementation: matching opaque tile packer and native tensor maps; host shared-memory and register calculation; one-WG synchronization and per64 quantization; complete hot/large-row fallback; symmetric-buffer size for two L2 scale rows per128K; bounded specialization predicates; output arrival count; dynamic tile-table capacity for the increased tile count; compact combine capacity; preservation of non-INT4 public paths. Initial correctness should use one CTA/SM before any two-CTA residency experiment. This is not a plan to silently change benchmark routing, weights, accuracy tolerance or timing boundaries.

## Audit findings

- Existing opaque weights use N256/K128 tiles, each four4096-byte K32 rows. Keeping that format may be possible with a2D bulk-TMA descriptor over uint64 elements: global width512, box256x4, x=256*(N128 tile%2), y=4*((N128 tile/2)*Ktiles+Ktile). This would gather one8KiB half into contiguous N128 stage storage without repacking. Descriptor datatype/box support and exact coordinate coverage must be verified before use; four2KiB1D copies are a simpler diagnostic fallback with additional issue overhead.
- One WG gives only256 bytes of generic weight-SF scratch; the retained64 receive counts plus readiness word require260 bytes. Increase the private INT4 allocation to384 bytes, with an identical native calculation, or use separately checked scratch. Do not overwrite a barrier.
- N128 doubles L1/L2 tile counts, so recalculate compact table capacity and L1 arrival masks. Default max-pool sizing is still BM64.
- The wrapper and native INT4 API currently enforce L2 K128 scales. A narrow experiment must explicitly request/allocate K64 buffers and validate their dimensions; it cannot reuse a K128 symmetric buffer.
- Current prefetch promotion caches only the first SFA half; L2 per64 must either stage two independent scale sets or retain the generic per64 promotion. Simply allowing the shape would silently produce wrong L2 scaling. L1 can keep prefetch.
- Occupied-row L1 stores currently specialize the shared-SF branch. The new non-shared-SF single-WG branch must likewise loop over4-row TMA slices using a matching descriptor, including the large-row fallback.
- Keep initial one-CTA/SM validation separate from any two-resident-CTA budget experiment. Every path must retain hot routing and numerical thresholds.

## First implementation

The standalone UINT64 2D-TMA test passes on GPU0:16 tiles,131072 bytes, exact output values and one-to-one source coverage. The first diagnostic's C++ barrier object declaration failed because CUTLASS deletes its constructor; v2 uses aligned raw barrier storage and passes. Original failure log remains. This proves the gather layout only, not a MoE speedup.

Private `head_narrow_n128_one_wg` preserves opaque N256 weight packing and uses the verified2D gather for N128 stages. It explicitly selects K64 L2 buffers only for Qwen H4096/I1024/E512/topk10/EP8, and retains K128 behavior for normal callers. Native and kernel scratch sizing both reserve384 bytes for counts; table capacity is recalculated; occupied-row SFA loads transfer both K64 groups in L2; L1 retains scale prefetch and L2 uses its existing two-half promotion. The non-shared-SF L1 store now emits matching4-row slices. Initial geometry is one256-thread CTA with128 math threads, four stages,208 math registers, and two separate expanded buffers. No CD alias or two-CTA residency change yet.

The experimental benchmark and correctness copies explicitly request `l2_act_sf_gran_k=64`. DeepEP+DeepGEMM remains on its original K128 internal L2 quantization, with identical integer weights and unchanged accuracy tolerance; this numerical-format distinction must remain visible in reported comparisons. No global install, owner-source modification or service change is made. Native compilation and subsequent numerical checks are still pending.

A later possible shared-memory experiment would alias one expanded buffer with retired CD storage. The existing large-row transpose uses two16KiB regions and cannot simply delete a buffer. Any alias must prove that previous L1 TMA stores have drained, previous L2 shared reads have joined, and every transpose read finishes before epilogue CD writes. This is not part of the first prototype.

## First numerical result and reference distinction

Native build succeeded (SHA256 a777e1f94da4a0ddf063357183c3020bd1a221d0f1f91195d52b462cf2b42d7f). Screen145 ran the narrow kernel but failed its first B4 random test: relative L2 to the original K128-quantized FP32 reference0.021712/0.022719/0.022719, above0.015. This failure is preserved and is not relabeled a pass. The old reference explicitly quantizes the intermediate in128-column groups, whereas this candidate quantizes64 columns.

Screen146 separately checks an independent FP32 emulation of K64 intermediate quantization with the same0.015 threshold, exact stats and repeat checks; it also records every difference to the original K128 reference. This changes the reference algorithm, not the threshold. It cannot establish equivalence to the original internal quantization or full-model quality. The original DeepEP+DeepGEMM comparison/tolerance0.03 is still required before performance acceptance. No benchmark or implementation is accepted yet.

Screen146 passes all ten B4/B8 routes against the explicitly K64-quantized FP32 reference, including changed routes/inputs, exact expert counts and repeated captured outputs. Legacy K128 discrepancies remain separately logged. The first actual JIT template has208 launch registers and zero stack/local instructions. This is a one-CTA prototype; its current launch allocation does not establish that two CTAs can reside simultaneously. Screen147 next checks2560 generations including generic B16 on the same K64 buffer, then unchanged DeepEP tolerance0.03 and continuous100 replay timing.

## Conditional occupancy follow-up (not implemented)

The initial one-WG kernel has208 launch registers. Its four8KiB B stages provide half the packed-weight queue of the retained four16KiB stages. Two possible controls, only after initial numerical/performance results: eight stages with132 CTAs; or four stages with264 CTAs if two-CTA residency is verified. Never launch264 globally synchronizing CTAs when only132 can reside.

For two CTAs, a256-thread launch-bound minimum of2 would cap the initial allocation to128 registers/thread. Producer48 plus math208 gives128*(48+208)=32768 registers/CTA. Shared-memory capacity must independently admit2 blocks. Aliasing one16KiB expanded buffer with the retired16KiB CD region could save16KiB while preserving two logical expanded buffers. Both native sizes and every kernel offset must agree. The current separate-buffer prototype does not use this alias.

Before any264-CTA kernel execution, compile its actual template and query driver occupancy using its cubin,256 threads and exact dynamic shared bytes after setting the dynamic-SMEM attribute. Require at least2 active blocks/SM, then run small bounded correctness with a timeout. Occupancy and source lifetime reasoning are necessary gates, not proof of correctness or performance.

Screen147 completed all three jobs. Same-buffer K64 generation stress passes2560 replays, including B16. Original DeepEP+DeepGEMM relative L2 is0.023436792/0.023491418 for B4/B8, below unchanged0.03. B4/B8 Event/wall96.188/96.463 and139.251/139.868us; adjacent retained86.661/86.892 and126.130/126.351us. The one-CTA four-stage prototype is slower and is not retained. No performance improvement follows from its numerical success. Next controls isolate deeper B8 staging and shared CD/expanded-buffer reuse before any two-CTA execution.

## Screen148 controls

`head_narrow_n128_s8` changes only the B8 host stage choice from4 to8; other bounds retain4. `head_narrow_n128_cd_alias` instead keeps4 stages and132 CTAs, aliases the first logical expanded buffer with CD, subtracts16384 physical bytes in matching native/kernel accounting, and preserves two logical expanded buffers. A static assertion enforces one math WG,16KiB CD, two expanded buffers and no early-combine/split-M path. The native combine pre-barrier capacity is reduced by the same amount. These controls build sequentially, then run K64-reference checks,2560 generations and original-DeepEP complete-call benchmarks serially. No264-CTA launch is present in either candidate.

The s8 and CD-alias controls both pass the ten K64-reference cases and2560-generation stress. Their B8 Event/wall139.700/139.989us and138.968/139.369us remain slower than retained (adjacent control pending). Neither is a speedup. CD alias establishes a tested memory-lifetime implementation for the next occupancy experiment, not a retention decision.

The prepared two-CTA prototype uses a minimum2-block launch bound,264-CTA grid and matching table sizing. A private native gate returns after JIT compilation when `DG_NARROW_COMPILE_ONLY=1`; otherwise it refuses the main launch unless `DG_NARROW_TWO_CTA_RESIDENCY_VERIFIED=1`. The compile-only harness checks untouched NaN outputs for capacities16/32/128 and bounds4/8/16. The enable flag must only be supplied after a recorded driver occupancy check of every exercised cubin with exact dynamic shared memory. Neither flag is part of a retained/public configuration.

## Two-CTA residency and validation

The public buffer wrapper aligns requested capacities16/32/128 to actual128, so the nine compile-only cases produce two distinct main templates: small bounds4/8 and generic bound16. Every compile-only case preserves NaN outputs and skips the main launch. Both actual cubins have128 launch registers, zero stack/local memory and zero local instructions. Driver queries with256 threads and113176 dynamic shared bytes report two active blocks/SM on each of all eight devices. Native SHA256 is `2fd540ade7efef60902c54875e677a0c9e9182a041a9094861d7e244405fa61a`; the complete audit and cubin hashes are in `analysis/narrow_two_cta_occupancy_all_devices.json`.

The test launcher rechecks all-device residency and native/cubin hashes before opening the private launch gate. Screen150 passes all ten K64-reference route cases and2560 same-buffer generation replays including generic B16. This proves the tested numerical/synchronization cases, not K128 algorithm equivalence or performance. Original DeepEP tolerance and adjacent retained throughput are measured next.


Screen150 complete-call results (Event/wall, us): B4 trial87.704639/88.310620 versus adjacent retained86.932478/87.235870; B8 trial125.781116/126.144210 versus125.142078/125.372080. Original DeepEP relative L2 remains0.023436792/0.023491418, below0.03. Two CTAs recover much of the one-CTA regression but do not beat retained; this candidate is not retained. These are independent-process comparisons, not same-process paired candidate/control measurements.

The first memory-metric NCU application replay fails during TCPStore initialization with EADDRINUSE. Its partial report is not usable performance evidence; `analysis/failed_capture.json` in that profile directory records the failure. The retry changes only profiling rendezvous selection to a free port in18000–29999, outside the ephemeral range; this reduces the identified race but does not guarantee exclusivity against unrelated listeners. Every successful report must still contain exactly three main samples.

## Prepared adaptive seven-stage control

`head_narrow_n128_two_cta_a7` targets bounds4/8 with seven compact8-row A stages. A device-side exact maximum receive-count check selects this layout only when all experts on that rank have at most8 rows. Larger counts select three full64-row A stages. Three full A+B stages fit inside seven compact stages; the original four-full-stage fallback would not fit for N128. The per-stage scale storage remains full-sized for both layouts. Native/kernel shared-memory accounting, the extra16-byte layout flag and native combine-region calculation are updated together. B16 retains four full stages. Dynamic L1 scheduling is explicitly disabled for this narrow control so the comparison isolates the pipeline layout. The K64 quantization format, INT4 packing, register budget and264-CTA grid remain.

This control is initially compile-only behind the inherited main-launch gate. All-device actual-cubin occupancy and zero-local-memory checks, followed by the same numerical and generation tests, are prerequisites for performance measurements. At preparation time no correctness or speed claim exists. Native compilation waits for both matched NCU captures to finish.


## Completed matched NCU and seven-stage results

The successful retry and retained control both capture exactly three main kernels, warm10, base clock, cache control none, rank4 with seven ordinary peers. Trial duration128.864/127.008/126.560us, DRAM77.7241/78.8223/79.0919%, read335.379/335.234/335.107MB. Control129.472/127.008/126.112us, DRAM77.1399/78.6881/79.2072%, read334.579/334.563/334.514MB. All samples are kept; neither the80% target nor a consistent latency improvement is established. Trial tensor activity8.01–8.20%, ALU24.11–24.67%, issue-active41.20–41.33%; these aggregate counters do not isolate per-warp dependency stalls. Source: `analysis/narrow_two_cta_ncu.json`. The machine's observed ephemeral range is32768–65000; the retry rendezvous uses18000–29999.

Screen151 compiles the seven-stage candidate without launching main kernels. All eight devices report two resident CTAs for both exercised templates: small dynamicSMEM115288 bytes, generic113176,256threads,264blocks, zero stack/local instructions. Screen152 passes ten K64-reference route cases and2560 generation replays. Its B4/B8 Event88.426237/125.669756us and wall88.644300/125.977720us are slower than adjacent retained Event86.526718/125.377598 and wall86.742270/125.611370. Original DeepEP errors remain0.023436792/0.023491418. Screen153 additionally passes1280 boundary replays, changing exact expert occupancies0/7/8/9/16/full on the same captured graphs and symmetric buffer. Seven stages are not retained.

## Eight-stage sparse expanded-buffer reuse

The private `head_narrow_n128_two_cta_a8` retains the complete16KiB CD region. For exact per-rank maximum expert occupancy<=8, register-A plus the direct epilogue do not access expanded B, so A/B staging starts at16KiB instead of32KiB relative to the GEMM base. Full-row fallback restores the A/B start to32KiB and uses three full stages; both logical expanded tiles remain available there. The fallback span32+3*16=80KiB fits before the sparse layout's scale storage at16+8*9=88KiB. The native combine and allocation calculations use the same physical extent; an adaptive layout cannot use the static-stage loop. Generic B16 retains the original layout.

Screen154 compile-only and all-device occupancy checks pass: small dynamicSMEM109160 bytes, generic113176, two resident CTAs on every device, zero local instructions. Numerical, generation, boundary and throughput checks are then required before any acceptance. This memory saving alone is not a performance claim.

## Signed-MAD control preparation

A separate control starts from the tested four-stage two-CTA source. It disables q+8 offset encoding and regenerates opaque signed-MAD weights from identical signed integers. The same signed-MAD decoder already exists; removing its Tensor Core bias-correction instructions trades against additional scalar decoding instructions. N128 geometry detection is separated from the offset-encoding predicate. The native ABI, K64 internal activation quantization, TMA layout, stages and grid remain the four-stage control's. Its native binary is reused exactly, but fresh JIT residency and numerical gates remain mandatory. No result is claimed yet.

Source audit clarification: the512-byte per-stage SFB region contains real per-channel FP32 INT4 scales consumed by prefetch/promote. It is not disposable MXFP4 dummy storage. A future shared-memory experiment must preserve these values and their lifetimes.


Screen155 completes all five jobs: ten K64-reference route cases,2560 generation replays,1280 exact-occupancy boundary replays, original DeepEP comparison, and adjacent retained benchmark. Eight-stage B4/B8 Event89.451199/126.849279us and wall89.668770/127.073840 regress versus retained86.714878/125.250559us Event and86.976250/125.488300us wall. Its relative L2 remains0.023436792/0.023491418. The shared-memory reuse is numerically validated for these cases but is not retained as a speedup. Signed MAD is instead tested on the original four-stage two-CTA layout, isolating encoding/math changes from the rejected deeper pipelines.


Signed MAD passes compile-only all-device two-CTA residency and zero-local-instruction checks, then ten K64-reference cases and2560 generations. Screen157 B4/B8 Event87.173758/126.144323us and wall87.390090/126.422010us do not beat adjacent retained86.875839/125.344963us Event and87.127240/125.649950us wall. Original DeepEP errors0.023494931/0.023399582 remain below0.03. It is not retained.

The first CPU-only three-CTA register probe used one dispatch warp and three loader warps. All three variants fail existing topology assertions (dispatch threads>=64 and multiple64; loader threads64 or128; dispatch completion needs at least two warps). This does not measure register pressure and no main kernel was launched. A separately recorded v2 keeps two dispatch/two loader warps and tests only32 producer/128 math register budgets plus min3-block launch bounds; shared-memory residency remains unproven.


## Locating the three-CTA register floor

The exact failed signed-one-fragment source is re-emitted as PTX without generating or launching a cubin. Reported line7145 is the dense shared-operand fallback's `wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3`, with64 accumulator registers. It is not an N8 register-operand instruction. This makes further N8 fragment slimming alone a poorly targeted response to the C7602 failure. Source: analysis/narrow_three_cta_ptx_origin/reported_instruction.txt.

A new CPU-only probe replaces that logical N128 operation with two drained N64 operations while retaining the64-value logical accumulator layout. It preserves the original narrow source's K64 internal quantization and does not resolve its K128-reference mismatch. It tests whether the identified instruction imposes the compiler register floor; expanded-weight descriptor mapping, shared-memory capacity, residency, numerical behavior and performance remain unvalidated. No three-CTA kernel may be launched from this probe.


Both split-N64 CPU controls compile at80 launch registers without C7514. However, signed one-fragment uses168 stack bytes and342 static LDL/STL instructions; offset uses216 stack bytes and743 local instructions. This confirms the identified wide WGMMA blocked compilation, while showing that removing that instruction alone leaves heavy pressure. No descriptor correctness, three-block residency or speed claim follows; no kernel is launched. Source: analysis/narrow_three_cta_split64_probe/results.json.
