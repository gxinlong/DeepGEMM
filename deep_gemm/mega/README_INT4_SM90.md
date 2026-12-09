# SM90 INT4 × FP8 routed Mega MoE

`fp8_int4_mega_moe` adds symmetric signed INT4 weights to the SM90 fused
routing/GEMM/SwiGLU/combine path. Weights stay packed in HBM. The kernel
converts integer values [-8, 7] exactly to E4M3 register operands and applies
arbitrary per-output-channel K128 group scales in FP32 accumulator promotion.
It does not requantize the weight scales or expand weights permanently to FP8.

## Contract

- SM90; BF16 input staging/output; dynamic per-token K128 FP8 activations.
- Symmetric INT4 weights, nonnegative finite group scales, group size 128.
- L1 checkpoint rows `[gate | up]`; L2 conventional output/input row layout.
- `packing='compressed-tensors'`: int32 checkpoint words with eight unsigned
  offset-coded nibbles. `packing='signed'`: int8/uint8 bytes with consecutive
  two's-complement nibbles, lower nibble first.
- Prepare weights once before graph capture. Returned tiles are opaque;
  they are not interchangeable with MXFP4 tiles or ordinary packed INT4.
- SwiGLU routed experts only; shared experts run separately.
- Decode schedule: at most 256 tokens per rank. The token bound must cover
  **every** rank and must be identical across ranks, including idle ranks.
- Target validated shape: Qwen3.5-397B-A17B, H=4096, I=1024, E=512, top-k=10,
  EP=8. Larger prefill, other shapes, full-checkpoint quality and serving
  throughput are not established by the layer tests.

## Editable SGL package

From the repository root, in the intended CUDA/PyTorch environment:

```bash
bash develop_sgl_deep_gemm.sh
```

This builds the native Torch library and installs `build/editable` with
`pip install -e --no-build-isolation --no-deps`. Python modules and JIT headers
are symlinked to the checkout. Re-run the script after native binding changes;
Python/JIT changes apply to subsequent processes. On Debian/Ubuntu the native
build needs `libdw-dev`. Run applications outside the repository root to avoid
shadowing the SGL loader with the separate upstream `deep_gemm` package.

## API example

```python
import deep_gemm

# (packed_weight, float_scale), with shapes [E_local,N,K/8] int32
# and [E_local,N,K/128] float32 respectively.
l1, l2 = deep_gemm.transform_weights_for_fp8_int4_mega_moe_sm90(
    checkpoint_l1, checkpoint_l2, packing="compressed-tensors", group_size=128
)
buf = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
    ep_group, 512, 16, 10, 4096, 1024,
    use_fp8_fp4=True, l2_act_sf_gran_k=128,
)
deep_gemm.mega_moe_pre_dispatch_sm90(
    x_bf16, topk_ids_int32, topk_weights_fp32,
    buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
    num_tokens=x_bf16.shape[0], group_size=128,
)
deep_gemm.fp8_int4_mega_moe(y_bf16, l1, l2, buf, num_tokens_bound=16)
```

The allocator may round capacity up; the logical call bound can remain 16.
An idle rank passes a zero-row `y_bf16` and still launches the collective.

## Validation and comparison

Run tests from outside the repository root, using absolute script paths:

- `sgl_deep_gemm/tests/test_sm90_int4_weights.py`: CPU format/scale contracts.
- `torchrun --standalone --nproc-per-node=8 .../test_sm90_int4_mega_moe.py`:
  independent dequantized reference, skew/masking/idle ranks, counts and graphs.
- `.../test_sm90_int4_mega_moe.py --tokens 32 128 256 --routes random hot --clamp 0.5`:
  schedule boundaries and activation clamp.
- `.../test_sglang_sm90_int4.py`: companion SGLang load/graph integration.
- `.../bench_sm90_int4_mega_moe.py --output result.json`: EP8 comparison with
  DeepEP low-latency dispatch, masked FP8 DeepGEMM, activation quantization,
  and combine. It reports the median of alternating paired CUDA Graph blocks,
  100 calls/block, nine measurements/backend, maximum across ranks.

The baseline stores exactly representable INT4 integers as FP8, with scales
tied within each N128 block to satisfy its scale contract. It is an FP8
DeepGEMM + DeepEP baseline, not a native packed-INT4 grouped GEMM. Independent
correctness tests use arbitrary per-channel scales. Intermediate rounding and
the placement of top-k multiplication differ, so cross-path equality is not
bitwise. Router/shared-expert/model latency and weight preparation are outside
the timed routed layer.
