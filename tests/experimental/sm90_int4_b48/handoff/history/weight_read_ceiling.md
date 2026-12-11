# Weight-read diagnostic

This is not an MoE implementation and does not satisfy either optimization target. It reads the prepared packed weights for the exact seed101 active experts, using the retained q+8 layout. No GEMM, activation, scale, routing or combine work is included. The retained full-call result remains B4/B8 91.581/128.614 us.

The most loaded B8 rank is rank4 with53 active experts and333,447,168 packed bytes; the rank average is288,620,544 bytes. Imbalance is preserved. Each active L1/L2 16KiB tile is read exactly once. A per-CTA checksum checks tile address coverage and completion. After Graph capture the checksum is cleared, then a replay must reconstruct it, proving that the Graph contains the kernel.

`contiguous` partitions the active physical tiles into contiguous per-CTA lists. `n_tile` distributes N tiles round robin over CTAs, with each tile retaining its contiguous K sweep. The latter is a layout diagnostic, not a reproduction of Mega's dynamic L1/L2 wave schedule or its ready dependencies. Both use TMA bulk reads and evict-first policy. The kernel uses one active issuing lane per CTA and a shared ring of4/6/8 16KiB slots.

## Continuous Graph timing

Warm10; continuous100 replays followed by synchronization; nine alternating-order blocks; independent wall and Event timings. Each block uses the slowest rank, followed by the median across blocks. Full raw rank/block values are in [the valid run](../runs/weight_read_ceiling_v2/result.json).

| B | Order | CTAs | Stages | Event us | Wall us | Packed TB/s |
|---|---|---:|---:|---:|---:|---:|
|4|contiguous|132|4|71.587|71.804|2.988|
|4|n_tile|132|4|74.737|74.957|2.862|
|4|n_tile|264|8|71.613|71.835|2.987|
|8|contiguous|132|4|108.936|109.153|3.061|
|8|n_tile|132|4|111.295|111.523|2.996|
|8|n_tile|264|8|106.852|107.066|3.121|

Additional6/8-stage132-CTA cases do not improve B8 over4 stages. More depth alone is therefore not a demonstrated fix. The264-CTA result also changes work distribution and is not proof of two resident CTAs per SM (eight slots require about128KiB per CTA).

## NCU

Rank4; application replay; one priming kernel before10 Graph warmups; then3 main kernels; `--clock-control base --cache-control none`. Every main sample is retained.

| B8 configuration | Main kernel us | DRAM % | Read MB |
|---|---|---|---|
|132 CTAs,4 stages|112.608 /113.152 /112.832|88.350 /87.957 /88.187|333.239 /333.258 /333.277|
|264 CTAs,8 stages|108.480 /109.728 /108.512|91.761 /90.739 /91.754|333.446 /333.454 /333.460|

The retained MoE counterpart is132.128–134.400us and74.266–75.518% DRAM. This proves the same active weight footprint can sustain higher bandwidth under a lighter access kernel. It does not make the time difference wholly removable: the diagnostic omits scales, activations, arithmetic, inter-GPU dependencies and output work, and its scheduling is simpler.

## Excluded run and next hypothesis

`weight_read_ceiling` is invalid: the driver wrapper retained the pre-capture stream and captured empty Graphs. Its timings are excluded. `weight_read_ceiling_v2` resolves the current stream at each launch and passes the cleared-checksum replay check.

Three isolated candidates used one TMA bulk L2 prefetch per16KiB tile, with lookahead4/8/16, instead of the earlier per-cacheline `prefetch.global.L2` variant. They preserved numerical work and shared-memory size. All ten routing cases and the DeepEP+DeepGEMM comparison passed, but full-call Event times regressed:

| Lookahead tiles | B4 us | B8 us | B8 DeepEP+DeepGEMM control us |
|---:|---:|---:|---:|
|4|104.136|145.967|310.116|
|8|107.006|149.211|310.436|
|16|108.172|153.695|308.494|

These candidates are rejected, not committed. The baseline reference remained near309us. More prefetch requests are not established as a solution; no specific hardware mechanism is claimed without counter evidence. Source and runs are preserved in [screen48](../harness/screen48.json).
