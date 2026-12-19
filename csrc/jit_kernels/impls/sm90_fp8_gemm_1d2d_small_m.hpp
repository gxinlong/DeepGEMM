#pragma once

#include <format>
#include <torch/torch.h>

#include "../../runtime/runtime.hpp"

namespace deep_gemm {

static bool try_sm90_fp8_gemm_1d2d_small_m(const torch::Tensor &a, const torch::Tensor &sfa, const torch::Tensor &b,
                                           const torch::Tensor &sfb, const torch::Tensor &d, int m, int n, int k,
                                           int sf_granularity) {
    // Restrict dispatch to the measured H800 (132-SM SM90) workloads and exact
    // storage/alignment contract. Other shapes, scale layouts, devices, and SM
    // budgets fall back to the generic SM90 1D2D path.
    if (not deep_jit::get_env<int>("DG_SM90_FP8_SMALL_M_OPT", 1) or m != 8 or sf_granularity != 128 or
        runtime->get_num_sms() != 132 or a.scalar_type() != torch::kFloat8_e4m3fn or
        b.scalar_type() != torch::kFloat8_e4m3fn or sfa.scalar_type() != torch::kFloat or
        sfb.scalar_type() != torch::kFloat or not a.is_contiguous() or not b.is_contiguous() or not d.is_contiguous() or
        sfa.dim() != 2 or sfb.dim() != 2 or sfa.size(0) != 8 or sfa.size(1) != k / 128 or sfa.stride(0) != 1 or
        sfa.stride(1) != 8 or sfb.size(0) != n / 128 or sfb.size(1) != k / 128 or not sfb.is_contiguous() or
        reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 != 0 or reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 != 0 or
        reinterpret_cast<uintptr_t>(sfa.data_ptr()) % 16 != 0 or
        reinterpret_cast<uintptr_t>(sfb.data_ptr()) % 16 != 0 or reinterpret_cast<uintptr_t>(d.data_ptr()) % 8 != 0)
        return false;

    if (n == 20480 and k == 4096) {
        constexpr int kw = 2;
        const auto kernel = jit->compile("sm90_fp8_gemm_1d2d_small_m_wgmma_impl", std::format(R"(
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d_small_m.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_small_m_wgmma_impl<{}, {}, {}>);
}};
)",
                                                                                              n, k, kw));
        jit->launch(kernel,
                    {
                        .num_smem_bytes = 2 * kw * 72 * 128,
                        .grid_dim = dim3(n / 64, 1, 1),
                        .block_dim = dim3(128 * kw, 1, 1),
                        .enable_pdl = false,
                    },
                    a.data_ptr(), sfa.data_ptr(), b.data_ptr(), sfb.data_ptr(), d.data_ptr());
        return true;
    }

    int mt = 0, kw = 0, stages = 0;
    bool l2_128b = false;
    if (n == 2048 and k == 4096) {
        mt = 1; kw = 8; stages = 6; l2_128b = false;
    } else if (n == 4096 and k == 1024) {
        mt = 1; kw = 4; stages = 3; l2_128b = false;
    } else if (n == 4096 and k == 8192) {
        mt = 2; kw = 8; stages = 2; l2_128b = true;
    } else if (n == 17408 and k == 4096) {
        mt = 1; kw = 16; stages = 2; l2_128b = true;
    } else {
        return false;
    }

    const int bn = 16 * mt;
    const auto kernel = jit->compile("sm90_fp8_gemm_1d2d_small_m_impl", std::format(R"(
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d_small_m.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_small_m_impl<{}, {}, {}, {}, {}, {}>);
}};
)",
                                                                                    n, k, mt, kw, stages,
                                                                                    l2_128b ? "true" : "false"));
    jit->launch(kernel,
                {
                    .num_smem_bytes = stages * kw * (bn + 9) * 128,
                    .grid_dim = dim3(n / bn, 1, 1),
                    .block_dim = dim3(32 * kw, 1, 1),
                    .enable_pdl = false,
                },
                a.data_ptr(), sfa.data_ptr(), b.data_ptr(), sfb.data_ptr(), d.data_ptr());
    return true;
}

} // namespace deep_gemm
