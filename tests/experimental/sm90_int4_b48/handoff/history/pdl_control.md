# Matched native PDL-off control

Proposed parent: e902d3d9. Native dispatch automatically enables programmatic dependent launch for calls with at most256 tokens/rank, independently of the DeepJIT global setting. Both the kernel template and launch attribute use the same local `pdl` value. The existing pre-dispatch APIs explicitly disable PDL for their own launch.

Create a private native binding that sets this value false only for the existing bounded INT4 Qwen specialization. Preserve all descriptors, allocation, stages, precision and kernel source. This changes both launch ordering and the matching grid-dependency wait/trigger specialization together; never remove the device wait while retaining a PDL launch attribute. Full ordinary graph dependencies remain, so this is stronger launch ordering rather than weakened memory publication.

Hypothesis: at very small token counts, the PDL bookkeeping may cost more than the overlap it enables. The opposite is also plausible; no benefit is assumed. Only the complete Graph containing pre-dispatch and Mega is an acceptance metric. Rebuild the private native extension, verify its path/hash and the actual false-PDL JIT instantiation, then target correctness, route switching, hot routing, generation stress and adjacent retained timing. Any gain still needs cross-seed and matched NCU evidence. Do not build concurrently with GPU benchmarks. No global installation or service change.

## Completed result

All six jobs in screen115 pass, including2560 generation-stress calls. The matching host/template PDL-off candidate gives B4/B8 Event88.997440/125.559359us and wall89.23467/125.80150us. Adjacent retained control is88.355198/125.113602us Event and88.61712/125.37423us wall. Hot route is73.404160/99.315519us Event. No target benefit is established; reject this control, retain the original PDL setting and perform no NCU capture. Actual specialization/resource and private native-build audit is recorded in analysis/pdl_evidence.json. No global installation or service change.

The final audit covers six actual main cubins: all four small-INT4 instantiations use PDLfalse; both generic transitions retain PDLtrue. All have no local instructions/stack. Private native SHA256150a935e0ce9e11b35615ccfefb79af617a819c0acf2ac29496ea32b15acbb0a; header SHA256a711a624bdc500e49e2c4e808ef2406c3cc8becfd04d42e8773314193458632c matches retained.
