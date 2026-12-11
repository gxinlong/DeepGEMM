# One prologue rendezvous for bounded INT4

Parent e902d3d9. The tile prologue has two identical128-thread named barriers around generic block-SF shared staging. In bounded INT4, `kMXFP4Weights` selects an empty staging branch and SF prologue prefetch is disabled. The generated B8 code contains two immediately consecutive `BAR.SYNC.DEFER_BLOCKING` instructions on the same barrier ID in each phase. This is direct static evidence of duplicate synchronization, not a claim about its elapsed cost.

Keep the first barrier, preserving the prior tile's shared-memory read/write ordering. Omit only the second when `kINT4SmallDecode && !kSFProloguePrefetch`; statically require the empty MXFP4 staging branch. No per-K, WGMMA, proxy, epilogue, publication or cleanup synchronization changes. Larger INT4 and other formats retain their existing barriers.

Compile only after screen116 finishes. Confirm the consecutive pair becomes one, no stack/spills or WGMMA warning, then validate B4/B8 routes, changed-input Graph replay, hot route and complete-call DeepEP+DeepGEMM comparison. A small theoretical saving is insufficient: acceptance needs repeated complete-call measurements, cross-seed/hot checks and matched NCU.

## Initial screen

All five screen117 jobs pass. B4/B8 candidate Event is88.775997/125.010881us, wall89.00100/125.35095us. Adjacent control is88.241920/125.537596us Event,88.46819/125.79072us wall. B4 regresses0.534us while B8 improves0.527us. Hot candidate Event73.538241/98.807364us. The B8 difference is small and baseline timing varies; schedule fresh seed101/202/303 control pairs before accepting it. A B8-only scope would require its own unchanged-B4 SASS proof if that result survives.

## Three-seed adjacent repeats

B4/B8 Event control -> candidate, us: seed10188.436480/125.300484 ->88.497915/125.269442; seed20294.477119/125.184956 ->94.558716/124.810877; seed30389.396801/124.009924 ->89.034882/123.727684. B8 gains0.031/0.374/0.282us, while B4 remains mixed. All six jobs pass. No promotion yet: measure the variants in one process with separately captured Graphs and prove control/candidate instruction identity to remove source and process differences from the comparison.

## Final disposition

The instruction-identical same-process v2 test rejects this candidate: all three B4 paired Event medians regress (+0.718/+0.500/+0.448us), with only1/9,2/9,2/9 faster blocks; B8 is mixed (+0.030/-0.248/-0.108us). Hot B4/B8 also regress in paired medians. Do not promote or profile this path further. The earlier independent-process apparent gains were insufficient controls.
