# Next directions after N8 and transport controls

Current retained checkpoint4e4b9621. Full B8 calls remain about122–124us depending on routing seed; stable80% DRAM and116.25us targets remain unmet. N8 incremental gains are qualified by the capture-order A/A controls in screens170–172.

Direct-SF late/early controls are complete and rejected: B8 Event 125.196/125.628 us versus adjacent retained 124.172–124.755 us. Correctness, generation stress and actual/preflight instruction checks pass; no performance gain is established.

The N8 phase-envelope diagnostic (screen175) is complete, with independently measured probe-on/off overhead and both Graph capture orders. It records within-rank L1/L2, cross-rank completion and combine envelopes; see n8_phase_envelopes.md. Rank4 B8 last math is about114.1–114.3 us after its anchor and the subsequent last barrier exit is about3.3 us later. The next source audit will target a structural change rather than repeat rejected L1 dynamic-ticket or tail split-K sweeps. Older probes belong to earlier kernels. SourceCounters increased duration by more than 2x; do not use those stall proportions as unprofiled critical-path percentages. Keep the required warm10/continuous100 throughput separate from diagnostic instrumentation.

Structural options, not implementations: disentangle small-M resource demand from the dense fallback, whose wide WGMMA was identified at the three-CTA compile failure; or redesign N128 tiles while preserving K128 intermediate quantization through a correctly synchronized cross-tile SwiGLU scale reduction. The existing N128/K64 prototype changed the numerical algorithm and did not improve retained performance. Both structural options need fallback, synchronization, residency and numeric proofs before execution; neither is an assumed speedup.

Do not repeat rejected stage-depth, prefetch-distance or register-budget sweeps without a new mechanism or evidence. Keep failed and diagnostic candidates isolated, and promote only measured complete-call improvements.
