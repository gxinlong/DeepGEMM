#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace deep_gemm {
namespace sm90_small_m_detail {

template <bool L2_PREFETCH_128B>
__device__ __forceinline__ void copy16_b(void *dst, const void *src) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    if constexpr (L2_PREFETCH_128B) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(address), "l"(src) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(address), "l"(src) : "memory");
    }
}

__device__ __forceinline__ void copy16_ca(void *dst, const void *src) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(address), "l"(src) : "memory");
}

__device__ __forceinline__ void commit_group() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void wait_group() {
    if constexpr (N_WAIT <= 0)
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    else if constexpr (N_WAIT == 1)
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    else if constexpr (N_WAIT == 2)
        asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if constexpr (N_WAIT == 3)
        asm volatile("cp.async.wait_group 3;" ::: "memory");
    else if constexpr (N_WAIT == 4)
        asm volatile("cp.async.wait_group 4;" ::: "memory");
    else if constexpr (N_WAIT == 5)
        asm volatile("cp.async.wait_group 5;" ::: "memory");
}

__device__ __forceinline__ void wait_group_const(int rem) {
    switch (rem) {
        case 0: wait_group<0>(); break;
        case 1: wait_group<1>(); break;
        case 2: wait_group<2>(); break;
        case 3: wait_group<3>(); break;
        case 4: wait_group<4>(); break;
        default: wait_group<5>(); break;
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t &r0, uint32_t &r1, const void *ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(float *d, const uint32_t *a, const uint32_t *b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int KW>
__device__ __forceinline__ void wg_sync128(int group) {
    if constexpr (KW > 0) if (group == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
    if constexpr (KW > 1) if (group == 1) asm volatile("bar.sync 2, 128;" ::: "memory");
    if constexpr (KW > 2) if (group == 2) asm volatile("bar.sync 3, 128;" ::: "memory");
    if constexpr (KW > 3) if (group == 3) asm volatile("bar.sync 4, 128;" ::: "memory");
}

} // namespace sm90_small_m_detail

// Transposed single-warp-per-K-slice multi-stage FP8 WarpMMA kernel for M = 8:
// - Weight tiles (BN = 16 * MT) map to MMA M=16 and 8 activation rows fill MMA N=8 (100% Tensor Core utilization).
// - Each warp independently pipelines STAGES-1 cp.async groups with zero mainloop barriers.
// - Per-warp stage stride is (BN + 9) * 128B == 128B mod 1024B, eliminating SM90 shared-memory sub-partition collisions.
// - Single CTA-wide __syncthreads() in the epilogue reduces KW FP32 partials and writes 64-bit BF16x4 vectors.
template <int N, int K, int MT, int KW, int STAGES, bool L2_128B>
__global__ __launch_bounds__(32 * KW)
void sm90_fp8_gemm_1d2d_small_m_impl(const uint8_t *__restrict__ a,
                                     const float *__restrict__ sa,
                                     const uint8_t *__restrict__ b,
                                     const float *__restrict__ sb,
                                     __nv_bfloat16 *__restrict__ out) {
    static_assert(MT == 1 || MT == 2);
    static_assert(KW == 2 || KW == 4 || KW == 8 || KW == 16);
    static_assert(STAGES >= 2 && STAGES <= 6);
    static_assert(N % (16 * MT) == 0 && K % 128 == 0 && (K / 128) % KW == 0);
    using namespace sm90_small_m_detail;

    constexpr int BN = 16 * MT;
    constexpr int BN_PAD = BN + 4;
    constexpr int KB_TOTAL = K / 128;
    constexpr int NUM_ITERS = KB_TOTAL / KW;
    constexpr int PROLOGUE = (STAGES - 1 < NUM_ITERS) ? (STAGES - 1) : NUM_ITERS;
    constexpr int STEADY_ITERS = NUM_ITERS - PROLOGUE;
    constexpr int TOTAL_THREADS = 32 * KW;

    constexpr int B_BYTES = BN * 128;
    constexpr int A_BYTES = 8 * 128;
    constexpr int SA_BYTES = 128; // Pads TILE_BYTES to (BN + 9) * 128 (coprime to 1024B SMEM sub-partitions)
    constexpr int TILE_BYTES = B_BYTES + A_BYTES + SA_BYTES;

    const int lane = threadIdx.x & 31;
    const int wk = threadIdx.x >> 5;
    const int block_n0 = blockIdx.x * BN;
    const int col_local = lane >> 2;
    const int m = (lane & 3) << 1;

    const int b_ldm_base = (lane & 15) * 128 + (((lane >> 4) ^ (lane & 7)) << 4);
    const int a_ldm_base = (lane & 7) * 128 + ((((lane >> 3) & 1) ^ (lane & 7)) << 4);

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(16) float s_sb[KW][KB_TOTAL];

    auto stage_ptr = [&](int slot) -> uint8_t * {
        return smem + (slot * KW + wk) * TILE_BYTES;
    };

    const int sb_row = (block_n0 >> 7) * KB_TOTAL;

    auto issue_stage = [&](int it, int slot, bool load_sb) {
        const int kb = wk + it * KW;
        uint8_t *dst_b = stage_ptr(slot);
        uint8_t *dst_a = dst_b + B_BYTES;
        uint8_t *dst_sa = dst_a + A_BYTES;
#pragma unroll
        for (int i = lane; i < BN * 8; i += 32) {
            const int r = i >> 3;
            const int c16 = i & 7;
            copy16_b<L2_128B>(dst_b + r * 128 + ((c16 ^ (r & 7)) << 4),
                              b + static_cast<size_t>(block_n0 + r) * K + kb * 128 + (c16 << 4));
        }
#pragma unroll
        for (int i = lane; i < 64; i += 32) {
            const int r = i >> 3;
            const int c16 = i & 7;
            copy16_ca(dst_a + r * 128 + ((c16 ^ r) << 4),
                      a + r * K + kb * 128 + (c16 << 4));
        }
        if (lane < 2) {
            copy16_ca(dst_sa + lane * 16, sa + kb * 8 + lane * 4);
        }
        if (load_sb) {
#pragma unroll
            for (int c = lane; c < KB_TOTAL / 4; c += 32) {
                copy16_ca(&s_sb[wk][c * 4], sb + sb_row + c * 4);
            }
        }
        commit_group();
    };

    float total[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            total[mt][i] = 0.f;
    }

    auto compute_stage = [&](int it, int slot) {
        __syncwarp();
        const uint8_t *src_b = stage_ptr(slot);
        const uint8_t *src_a = src_b + B_BYTES;
        const uint8_t *src_sa = src_a + A_BYTES;

        float part[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                part[mt][i] = 0.f;
        }

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t br[2];
            ldmatrix_x2(br[0], br[1], src_a + (a_ldm_base ^ (kk * 32)));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t ar[4];
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], src_b + mt * (16 * 128) + (b_ldm_base ^ (kk * 32)));
                mma_m16n8k32_e4m3(part[mt], ar, br);
            }
        }

        const int kb = wk + it * KW;
        const float bs = s_sb[wk][kb];
        const float2 sa2 = *reinterpret_cast<const float2 *>(src_sa + m * sizeof(float));
        const float s0 = sa2.x * bs;
        const float s1 = sa2.y * bs;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            total[mt][0] = fmaf(part[mt][0], s0, total[mt][0]);
            total[mt][1] = fmaf(part[mt][1], s1, total[mt][1]);
            total[mt][2] = fmaf(part[mt][2], s0, total[mt][2]);
            total[mt][3] = fmaf(part[mt][3], s1, total[mt][3]);
        }
        __syncwarp();
    };

#pragma unroll
    for (int s = 0; s < PROLOGUE; ++s) {
        issue_stage(s, s, s == 0);
    }

    int cur_slot = 0;
    int free_slot = PROLOGUE % STAGES;

    if constexpr (STEADY_ITERS > 0) {
#pragma unroll 1
        for (int it = 0; it < STEADY_ITERS; ++it) {
            issue_stage(it + PROLOGUE, free_slot, false);
            wait_group<STAGES - 1>();
            compute_stage(it, cur_slot);
            cur_slot = (cur_slot + 1 == STAGES) ? 0 : (cur_slot + 1);
            free_slot = (free_slot + 1 == STAGES) ? 0 : (free_slot + 1);
        }
    }

#pragma unroll
    for (int d = 0; d < PROLOGUE; ++d) {
        wait_group_const(PROLOGUE - 1 - d);
        compute_stage(STEADY_ITERS + d, cur_slot);
        cur_slot = (cur_slot + 1 == STAGES) ? 0 : (cur_slot + 1);
    }

    __syncwarp();
    auto my_partial = reinterpret_cast<float (*)[BN_PAD]>(smem + wk * TILE_BYTES);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int c0 = mt * 16 + col_local;
        my_partial[m][c0] = total[mt][0];
        my_partial[m + 1][c0] = total[mt][1];
        my_partial[m][c0 + 8] = total[mt][2];
        my_partial[m + 1][c0 + 8] = total[mt][3];
    }
    __syncthreads();

    constexpr int QUADS_PER_ROW = BN / 4;
    constexpr int TOTAL_QUADS = 8 * QUADS_PER_ROW;
    if constexpr (TOTAL_QUADS <= TOTAL_THREADS) {
        if (threadIdx.x < TOTAL_QUADS) {
            const int idx = threadIdx.x;
            const int r_out = idx / QUADS_PER_ROW;
            const int c_out = (idx % QUADS_PER_ROW) * 4;
            auto p0 = reinterpret_cast<const float (*)[BN_PAD]>(smem);
            float4 acc = *reinterpret_cast<const float4 *>(&p0[r_out][c_out]);
#pragma unroll
            for (int j = 1; j < KW; ++j) {
                auto pj = reinterpret_cast<const float (*)[BN_PAD]>(smem + j * TILE_BYTES);
                float4 v = *reinterpret_cast<const float4 *>(&pj[r_out][c_out]);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            union {
                uint2 u64;
                __nv_bfloat162 bf2[2];
            } packed;
            packed.bf2[0] = __floats2bfloat162_rn(acc.x, acc.y);
            packed.bf2[1] = __floats2bfloat162_rn(acc.z, acc.w);
            *reinterpret_cast<uint2 *>(&out[r_out * N + block_n0 + c_out]) = packed.u64;
        }
    } else {
#pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_QUADS; idx += TOTAL_THREADS) {
            const int r_out = idx / QUADS_PER_ROW;
            const int c_out = (idx % QUADS_PER_ROW) * 4;
            auto p0 = reinterpret_cast<const float (*)[BN_PAD]>(smem);
            float4 acc = *reinterpret_cast<const float4 *>(&p0[r_out][c_out]);
#pragma unroll
            for (int j = 1; j < KW; ++j) {
                auto pj = reinterpret_cast<const float (*)[BN_PAD]>(smem + j * TILE_BYTES);
                float4 v = *reinterpret_cast<const float4 *>(&pj[r_out][c_out]);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            union {
                uint2 u64;
                __nv_bfloat162 bf2[2];
            } packed;
            packed.bf2[0] = __floats2bfloat162_rn(acc.x, acc.y);
            packed.bf2[1] = __floats2bfloat162_rn(acc.z, acc.w);
            *reinterpret_cast<uint2 *>(&out[r_out * N + block_n0 + c_out]) = packed.u64;
        }
    }
}

// Double-buffered transposed Hopper WGMMA (m64n8k32) kernel for large-N workloads (GDN input projection):
// - Matches Hopper GMMA dot-product accumulation precision (NRMSE ~2.2e-5 vs original WGMMA path, 2.4e-7 on wide_scales).
// - Uses L1-bypassing 16B cp.async.cg for both B and A so unified L1 cache remains dedicated to sfa/sfb scale factors.
// - Early-exits non-reducing warpgroups after __syncthreads() to free warp slots across 320-CTA multi-CTA-per-SM execution.
template <int N, int K, int KW>
__global__ __launch_bounds__(128 * KW)
void sm90_fp8_gemm_1d2d_small_m_wgmma_impl(const uint8_t *__restrict__ a,
                                           const float *__restrict__ sa,
                                           const uint8_t *__restrict__ b,
                                           const float *__restrict__ sb,
                                           __nv_bfloat16 *__restrict__ out) {
    static_assert(KW == 2 || KW == 4);
    static_assert(N % 64 == 0 && K % 128 == 0 && (K / 128) % KW == 0);
    using namespace sm90_small_m_detail;
    using MMA = deep_gemm::mma::sm90::FP8MMASelector<8>::type;

    constexpr int BN = 64;
    constexpr int TILE_BYTES = 72 * 128; // 9216B = 9 * 1024B (1024B-aligned for SM90 WGMMA descriptors)

    const int tid = threadIdx.x & 127;
    const int wg = threadIdx.x >> 7;
    const int lane = tid & 31;
    const int rn = ((tid >> 5) << 4) + (lane >> 2);
    const int m = (lane & 3) << 1;
    const int block_n0 = blockIdx.x * BN;
    const int sb_row = (block_n0 >> 7) * (K / 128);

    extern __shared__ __align__(1024) uint8_t staging[];
    auto tile = [&](int bank) -> uint8_t * {
        return staging + (bank * KW + wg) * TILE_BYTES;
    };
    auto swizzle = [](int r, int c) { return r * 128 + (c ^ ((r & 7) << 4)); };

    auto prefetch = [&](int kb, int bank) {
        uint8_t *dst = tile(bank);
#pragma unroll
        for (int i = tid; i < BN * 8; i += 128) {
            copy16_b<false>(dst + swizzle(i >> 3, (i & 7) << 4),
                            b + static_cast<size_t>(block_n0 + (i >> 3)) * K + kb * 128 + ((i & 7) << 4));
        }
        if (tid < 64) {
            copy16_b<false>(dst + 64 * 128 + swizzle(tid >> 3, (tid & 7) << 4),
                            a + (tid >> 3) * K + kb * 128 + ((tid & 7) << 4));
        }
        commit_group();
    };

    prefetch(wg, 0);
    float total[4] = {0.f, 0.f, 0.f, 0.f};
    int bank = 0;
#pragma unroll 1
    for (int kb = wg; kb < K / 128; kb += KW) {
        if (kb + KW < K / 128) {
            prefetch(kb + KW, bank ^ 1);
            wait_group<1>();
        } else {
            wait_group<0>();
        }
        wg_sync128<KW>(wg);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        uint8_t *cur = tile(bank);
        auto ad = deep_gemm::mma::sm90::make_smem_desc(cur, 1);
        auto bd = deep_gemm::mma::sm90::make_smem_desc(cur + 64 * 128, 1);
        float part[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            deep_gemm::ptx::warpgroup_fence_operand(part[i]);
        deep_gemm::ptx::warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            auto aa = ad, bb = bd;
            aa.reg32_[0] += kk * 2;
            bb.reg32_[0] += kk * 2;
            MMA::wgmma(aa, bb, part, kk);
        }
        deep_gemm::ptx::warpgroup_commit_batch();
        deep_gemm::ptx::warpgroup_wait<0>();
#pragma unroll
        for (int i = 0; i < 4; ++i)
            deep_gemm::ptx::warpgroup_fence_operand(part[i]);

        const float bs = sb[sb_row + kb];
        const float s0 = sa[kb * 8 + m] * bs;
        const float s1 = sa[kb * 8 + m + 1] * bs;
        total[0] = fmaf(part[0], s0, total[0]);
        total[1] = fmaf(part[1], s1, total[1]);
        total[2] = fmaf(part[2], s0, total[2]);
        total[3] = fmaf(part[3], s1, total[3]);
        bank ^= 1;
    }

    __shared__ float partial[KW][512];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[wg][i * 128 + tid] = total[i];
    __syncthreads();
    if (wg != 0)
        return;
#pragma unroll
    for (int j = 1; j < KW; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            total[i] += partial[j][i * 128 + tid];
    }
    const int r = block_n0 + rn;
    out[m * N + r] = __float2bfloat16_rn(total[0]);
    out[(m + 1) * N + r] = __float2bfloat16_rn(total[1]);
    out[m * N + r + 8] = __float2bfloat16_rn(total[2]);
    out[(m + 1) * N + r + 8] = __float2bfloat16_rn(total[3]);
}

} // namespace deep_gemm
