# Next mainloop hypothesis: vector loads with a row-dependent packed swizzle

Status: implemented and validated in isolated candidates; screening did not establish a gain. Not retained.

The retained q+8 N8 path loads sixteen32-bit shared words per thread to form two weight-row halves. Its earlier `vector_load` experiment used the signed decoder and an all-register fallback parent; it does not test the present offset decoder or preserve the present shared-operand fallback. A new experiment must retain every fallback and use a matching prepared layout.

Within each16KiB N256/K128 tile, consider `[row256, word4, K32_group4, byte4]` rather than `[K32_group4, row256, byte16]`. One aligned128-bit LDS can then deliver all four K32 groups for one register-A row/word, reducing sixteen scalar LDS instructions to four vector instructions without changing bytes. A naive row-major version makes the one-thread-per-row shared fallback bank-conflicted. Swizzle the physical word as `logical_word XOR ((row >> 1) & 3)`. This preserves the register-A quarter-warp's contiguous64-byte row coverage and rotates the fallback's16-byte word blocks across banks for successive rows. The register-A helper's row offsets0/8/64/72 leave those swizzle bits unchanged.

In the fallback, load four uint4 values per row (each holds one word across four K32 groups), transpose their register selection at compile time, and reuse the original signed decode and expanded shared stores. This keeps four LDS.128 per row rather than replacing them with sixteen scattered scalar loads. The bank argument is an address-layout inference; check actual SASS and shared wavefront metrics rather than claiming a hardware gain from it.

Scope preparation and both decoders to the exact `kINT4OffsetEncoding` geometry; other shapes keep their current format. Preserve opaque tensor shape, half-byte HBM footprint, FP32 K128 scales and global bound behavior. No duplicate prepared weights or extra HBM reads may be hidden from the bandwidth accounting. Rebuild prepared weights before Graph capture. Validate arbitrary per-channel scales, hot routing, changed-input Graph replay, B16/17/32 and compressed checkpoint extremes before performance acceptance.

The comparison uses the accepted static-combine checkpoint c406966. This hypothesis changes the mainloop instruction mix; it must not be conflated with the combine-tail gain. Promotion requires a repeatable full-call benefit across seeds and hot routing. No blind sweep of already-rejected deeper rings, prefetch distance or occupancy is justified by this design.

## Implemented result (screens79–80)

`grid_offset_vector_swizzle` implements the matching opaque preparation, vector RS helper and four-vector fallback transpose. All ten arbitrary-scale B4/B8 routing cases, DeepEP+DeepGEMM and same-Graph route switching passed. B4 Event/wall90.401/90.634us, B8 126.497/126.727us. The B8 same-template SASS changes scalar LDS364→108 and LDS.12829→93, with LDS.64 unchanged at36. Both versions have168 registers, zero stack/spills, twelve wait0 instructions and no C7514. Static whole-function opcode counts establish the intended code change, not dynamic instruction savings or bank-conflict measurements.

`grid_offset_vector_batch` issues all four vector loads before unpacking any row. It also passes all correctness/reference/switch checks. Its B4 Event/wall89.994/90.218us and B8 126.567/126.855us do not improve the fresh c406966 control88.982/89.201us and126.556/126.791us. The first vector B8 difference from that control is only0.059us, with B4 regression; neither version is selected. Broader promotion regressions and NCU performance captures are not warranted for these non-improving candidates.

The retained opaque layout and installed environment remain unchanged. Subsequent experiments returned to c406966 for task-order and loader controls, rather than stacking this unselected layout on another hypothesis. See interleave_hypothesis.md and loader_readiness.md.
