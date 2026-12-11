# Small-decode routing prefix controls

Parent90d1c9b3; independent private packages, not composed with pending B4 dynamic L1. The phase envelope places first L1 work around5us in B8. Two previously untested prefix controls target that interval without weakening any dependency.

1. Flatten CTA0 top-k iteration to warp-sized32-slot chunks instead of three-token30-slot chunks. Only the bounded INT4 head-only path changes. Loop conditions and warp barriers remain warp-uniform; negative indices remain masked. Generic routing preserves the original loop.
2. Skip zeroing the shared512-expert histogram on nonzero CTAs only when the same bounded head-only predicate is true. Only CTA0 consumes histogram values in that path; every CTA still initializes the aliased tile table before loader use. All ready words, initialization joins, count release/acquire flags and subsequent joins remain.

Test these separately, not as a combined change. CPU compile first; then target routing correctness, rotating-bank2560-call stress, continuous100 complete-call Graph timing and hot routing, followed by an adjacent immutable90d control. Require zero target spills/stack; reject regressions. Any gain must survive exact-source same-process cross-seed pairing before retention. Preserve prior generic B17 repeat-equality qualification; never relax numerical tolerances.

## Initial screen and paired rejection

All nine screen135 jobs pass, including two2560-call stress runs. Independent Event B4/B8 flat88.147840/124.502401us, skip-zero87.894402/125.595837us, adjacent control88.189116/125.463362us. The apparent flat B8 improvement does not survive same-process pairing. Random101/202/303 paired flat Event deltas versus90d are B4+0.416317/+0.161600/+0.182085us, B8+0.054722/+0.518713/+0.144958us. Reject flat; do not promote or profile it based on the initial favorable B8 timing. Skip-zero has no demonstrated B8 gain and cannot replace the better retained B4 path. Neither is retained. Full final pair data and actual-JIT identity remain in prefix_pair_evidence.json after the hot job completes.
