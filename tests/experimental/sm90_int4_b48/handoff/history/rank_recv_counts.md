# Rank-wide receive-count cache controls

Parent90d1c9b3 (the exact independent head_shared_recv_counts package). Screen125 aggregates64 sums once on CTA0, stores each sum+ready as a GPU-release u64 in the reserved alternating count bank, and lets every other CTA acquire it before publishing shared counts. Every original source-system acquire remains. No allocation, weight format, arithmetic or native-extension change.

All six jobs pass: ten target route cases, DeepEP+DeepGEMM, route switching and2560 generation-stress calls. All six actual JIT resources have zero local instructions. B4/B8 Event88.927040/126.184320us versus88.030081/125.424643 control; wall89.16129/126.40460 versus88.45257/125.66281. The candidate is rejected for complete-call regression. Hot Event73.901439/98.253756us. Evidence: analysis/rank_recv_counts_evidence.json. No promotion or NCU.

## Follow-up: carry source acquisition through the cached publication

Screen126 keeps all CTA0 system acquires and the64-thread rendezvous, then GPU-release-publishes derived sums. Other CTAs GPU-acquire those words and rendezvous64 threads before prior-bank cleanup or remote token pulls. Their original pre-cache system-acquire rendezvous is moved after the cache acquisition, preserving one join on that path. The payload and ready occupy one atomic-width64-bit word; the existing alternating-bank cleanup clears both halves. CTA0 source flags and all later rank/global completion remain.

The intended ordering is remote writes → system release/acquire at CTA0 → dispatch barrier → GPU release/acquire of cached payload → consumer dispatch barrier → cleanup/token reads. PTX release/acquire patterns extend through transitive causality, subject to scope inclusion; here the second edge is within one GPU. This is a source-level ordering argument, not a claim established by numerical tests alone. [NVIDIA PTX memory model, release/acquire patterns](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#release-and-acquire-patterns). No additional benefit is assumed; CPU SASS, route and generation tests plus complete-call controls remain required.

Screen126 completes all six jobs and six zero-local-instruction JIT kernels, including2560 generation calls. It still regresses: B4/B8 Event88.910084/125.843201us versus87.970562/125.359364 control; wall89.19100/126.09265 versus88.25009/125.98549. Hot Event74.003839/98.629436us. Rejected; no NCU or promotion. Evidence: analysis/rank_counts_acquire_evidence.json.
