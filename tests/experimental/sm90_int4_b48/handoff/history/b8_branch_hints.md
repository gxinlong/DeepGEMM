# B8 hot-branch compiler hints

The current phase probe changes code generation even when disabled; its B8 on/off timings are lower than a separate uninstrumented control. This does not identify a cause or justify retaining probe code. Earlier source sampling found only a small no-instruction component. A narrow independent control tests maintainable branch-probability hints, not diagnostic stores or padding.

Both candidates start from90d1c9b3 and scope hints to small INT4 with four stages (B8). `head_b8_likely_n8` hints that the runtime token bucket is N8. `head_b8_likely_path` additionally hints the swapped mainloop and direct epilogue predicates. Every fallback remains reachable and uses the same arithmetic. CUDA documents `__builtin_expect` as returning its input and supplying probability information; it is not an assumption or an unreachable assertion. [NVIDIA language extensions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).

CPU compilation runs only after B4 NCU completes. If a candidate's function-body SASS is identical to retained, its GPU tests are skipped and recorded as no code-generation effect. Otherwise require zero local/stack instructions, target correctness and complete-call/hot-route controls. A layout change alone is not a speedup claim. No promotion is implied.

Both CPU-compiled candidates have exactly the same function-body SASS as retained90d1c9b3, with no local/stack instructions. Screen133 is intentionally empty. No GPU timing or gain is claimed. Evidence: analysis/b8_branch_hints_preflight.json.
