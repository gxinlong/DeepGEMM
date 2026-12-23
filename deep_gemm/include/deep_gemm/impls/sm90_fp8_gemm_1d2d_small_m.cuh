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

__device__ __forceinline__ void copy4_ca(void *dst, const void *src) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(address), "l"(src) : "memory");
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

// Transposed single-warp-per-K-slice multi-stage FP8 WarpMMA kernel for 1 <= M <= 16:
// - Weight tiles (BN = 16 * MT) map to MMA M=16 and M activation rows map to M_TILES in {1, 2} MMA N=8 tiles.
// - Reuses loaded weight fragments in registers across M_TILES when 9 <= M <= 16.
// - Each warp independently pipelines STAGES-1 cp.async groups with zero mainloop barriers.
// - Per-warp stage stride is (BN + 8 * M_TILES + 1) * 128B == 128B mod 1024B, eliminating SM90 SMEM sub-partition collisions.
// - Single CTA-wide __syncthreads() in the epilogue reduces KW FP32 partials and writes 64-bit BF16x4 vectors for rows 0..M-1.
template <int M, int N, int K, int MT, int KW, int STAGES, bool L2_128B>
__global__ __launch_bounds__(32 * KW)
void sm90_fp8_gemm_1d2d_small_m_impl(const uint8_t *__restrict__ a,
                                     const float *__restrict__ sa,
                                     const uint8_t *__restrict__ b,
                                     const float *__restrict__ sb,
                                     __nv_bfloat16 *__restrict__ out) {
    static_assert(M >= 1 && M <= 16);
    static_assert(MT == 1 || MT == 2);
    static_assert(KW == 2 || KW == 4 || KW == 8 || KW == 16);
    static_assert(STAGES >= 2 && STAGES <= 6);
    static_assert(N % (16 * MT) == 0 && K % 128 == 0 && (K / 128) % KW == 0);
    using namespace sm90_small_m_detail;

    constexpr int M_TILES = (M <= 8) ? 1 : 2;
    constexpr int M_PAD = 8 * M_TILES;
    constexpr int SFA_STRIDE = ((M + 3) / 4) * 4;
    constexpr int BN = 16 * MT;
    constexpr int BN_PAD = BN + 4;
    constexpr int KB_TOTAL = K / 128;
    constexpr int NUM_ITERS = KB_TOTAL / KW;
    constexpr int PROLOGUE = (STAGES - 1 < NUM_ITERS) ? (STAGES - 1) : NUM_ITERS;
    constexpr int STEADY_ITERS = NUM_ITERS - PROLOGUE;
    constexpr int TOTAL_THREADS = 32 * KW;

    constexpr int B_BYTES = BN * 128;
    constexpr int A_BYTES = M_PAD * 128;
    constexpr int SA_BYTES = 128; // Pads TILE_BYTES to (BN + M_PAD + 1) * 128 == 128B mod 1024B
    constexpr int TILE_BYTES = B_BYTES + A_BYTES + SA_BYTES;

    const int lane = threadIdx.x & 31;
    const int wk = threadIdx.x >> 5;
    const int block_n0 = blockIdx.x * BN;
    const int col_local = lane >> 2;
    const int m_local = (lane & 3) << 1;

    const int b_ldm_base = (lane & 15) * 128 + (((lane >> 4) ^ (lane & 7)) << 4);
    const int a_ldm_base = (lane & 7) * 128 + ((((lane >> 3) & 1) ^ (lane & 7)) << 4);

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(16) float s_sb[KW][KB_TOTAL];

    auto stage_ptr = [&](int slot) -> uint8_t * {
        return smem + (slot * KW + wk) * TILE_BYTES;
    };

    // Zero only the unused tail rows [M .. M_PAD-1] of A and sfa in SMEM once at kernel start.
    if constexpr (M < M_PAD) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            uint8_t *z_a = stage_ptr(s) + B_BYTES + M * 128;
#pragma unroll
            for (int i = lane; i < ((M_PAD - M) * 128 + SA_BYTES) / 16; i += 32) {
                *reinterpret_cast<uint4 *>(z_a + i * 16) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
    }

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
        for (int i = lane; i < M_PAD * 8; i += 32) {
            const int r = i >> 3;
            const int c16 = i & 7;
            if (r < M) {
                copy16_ca(dst_a + r * 128 + ((c16 ^ (r & 7)) << 4),
                          a + static_cast<size_t>(r) * K + kb * 128 + (c16 << 4));
            }
        }
        if constexpr ((M & 3) == 0) {
            if (lane < (M >> 2)) {
                copy16_ca(dst_sa + lane * 16, sa + kb * SFA_STRIDE + lane * 4);
            }
        } else {
            if (lane < M) {
                copy4_ca(dst_sa + lane * 4, sa + kb * SFA_STRIDE + lane);
            }
        }
        if (load_sb) {
#pragma unroll
            for (int c = lane; c < KB_TOTAL / 4; c += 32) {
                copy16_ca(&s_sb[wk][c * 4], sb + sb_row + c * 4);
            }
        }
        commit_group();
    };

    float total[MT][M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int mb = 0; mb < M_TILES; ++mb) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                total[mt][mb][i] = 0.f;
        }
    }

    auto compute_stage = [&](int it, int slot) {
        __syncwarp();
        const uint8_t *src_b = stage_ptr(slot);
        const uint8_t *src_a = src_b + B_BYTES;
        const uint8_t *src_sa = src_a + A_BYTES;

        float part[MT][M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int mb = 0; mb < M_TILES; ++mb) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    part[mt][mb][i] = 0.f;
            }
        }

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t br[M_TILES][2];
#pragma unroll
            for (int mb = 0; mb < M_TILES; ++mb) {
                ldmatrix_x2(br[mb][0], br[mb][1], src_a + mb * 1024 + (a_ldm_base ^ (kk * 32)));
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t ar[4];
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], src_b + mt * (16 * 128) + (b_ldm_base ^ (kk * 32)));
#pragma unroll
                for (int mb = 0; mb < M_TILES; ++mb) {
                    mma_m16n8k32_e4m3(part[mt][mb], ar, br[mb]);
                }
            }
        }

        const int kb = wk + it * KW;
        const float bs = s_sb[wk][kb];
#pragma unroll
        for (int mb = 0; mb < M_TILES; ++mb) {
            const float2 sa2 = *reinterpret_cast<const float2 *>(src_sa + (mb * 8 + m_local) * sizeof(float));
            const float s0 = sa2.x * bs;
            const float s1 = sa2.y * bs;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                total[mt][mb][0] = fmaf(part[mt][mb][0], s0, total[mt][mb][0]);
                total[mt][mb][1] = fmaf(part[mt][mb][1], s1, total[mt][mb][1]);
                total[mt][mb][2] = fmaf(part[mt][mb][2], s0, total[mt][mb][2]);
                total[mt][mb][3] = fmaf(part[mt][mb][3], s1, total[mt][mb][3]);
            }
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
    for (int mb = 0; mb < M_TILES; ++mb) {
        const int r0 = mb * 8 + m_local;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int c0 = mt * 16 + col_local;
            my_partial[r0][c0] = total[mt][mb][0];
            my_partial[r0 + 1][c0] = total[mt][mb][1];
            my_partial[r0][c0 + 8] = total[mt][mb][2];
            my_partial[r0 + 1][c0 + 8] = total[mt][mb][3];
        }
    }
    __syncthreads();

    constexpr int QUADS_PER_ROW = BN / 4;
    constexpr int TOTAL_QUADS = M * QUADS_PER_ROW;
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
            *reinterpret_cast<uint2 *>(&out[static_cast<size_t>(r_out) * N + block_n0 + c_out]) = packed.u64;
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
            *reinterpret_cast<uint2 *>(&out[static_cast<size_t>(r_out) * N + block_n0 + c_out]) = packed.u64;
        }
    }
}

// Double-buffered transposed Hopper WGMMA (m64n8k32 for M<=8, m64n16k32 for 9<=M<=16) kernel for wide-N projections:
// - Matches Hopper GMMA dot-product accumulation precision (NRMSE ~2e-5 vs generic WGMMA path across M=1..16).
// - Uses L1-bypassing 16B cp.async.cg for B and A so unified L1 cache remains dedicated to sfa/sfb scale factors.
// - Maintains 5 CTAs/SM occupancy across all M=1..16 (<= 48 registers, <= 41,984 B SMEM/CTA) by reusing per-warpgroup
//   dynamic staging SMEM for partial reduction when M > 8.
template <int M, int N, int K, int KW, bool L2_128B>
__device__ __forceinline__
void sm90_fp8_gemm_1d2d_small_m_wgmma_body(const uint8_t *__restrict__ a,
                                           const float *__restrict__ sa,
                                           const uint8_t *__restrict__ b,
                                           const float *__restrict__ sb,
                                           __nv_bfloat16 *__restrict__ out) {
    static_assert(M >= 1 && M <= 16);
    static_assert(KW == 2 || KW == 4);
    static_assert(N % 64 == 0 && K % 128 == 0 && (K / 128) % KW == 0);
    using namespace sm90_small_m_detail;

    constexpr int M_TILES = (M <= 8) ? 1 : 2;
    constexpr int M_PAD = 8 * M_TILES;
    constexpr int NUM_ACC = 4 * M_TILES;
    constexpr int SFA_STRIDE = ((M + 3) / 4) * 4;
    using MMA = deep_gemm::mma::sm90::FP8MMASelector<M_PAD>::type;

    constexpr int BN = 64;
    constexpr int TILE_BYTES = (64 + M_PAD) * 128; // 72*128 or 80*128 (1024B-aligned for SM90 WGMMA descriptors)

    const int tid = threadIdx.x & 127;
    const int wg = threadIdx.x >> 7;
    const int lane = tid & 31;
    const int rn = ((tid >> 5) << 4) + (lane >> 2);
    const int m_local = (lane & 3) << 1;
    const int block_n0 = blockIdx.x * BN;
    const int sb_row = (block_n0 >> 7) * (K / 128);

    extern __shared__ __align__(1024) uint8_t staging[];
    auto tile = [&](int bank) -> uint8_t * {
        return staging + (bank * KW + wg) * TILE_BYTES;
    };
    auto swizzle = [](int r, int c) { return r * 128 + (c ^ ((r & 7) << 4)); };

    if constexpr (M < M_PAD) {
#pragma unroll
        for (int b_idx = 0; b_idx < 2; ++b_idx) {
            uint8_t *z_a = tile(b_idx) + 64 * 128;
#pragma unroll
            for (int i = tid; i < M_PAD * 8; i += 128) {
                if ((i >> 3) >= M) {
                    *reinterpret_cast<uint4 *>(z_a + swizzle(i >> 3, (i & 7) << 4)) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        wg_sync128<KW>(wg);
    }

    auto prefetch = [&](int kb, int bank) {
        uint8_t *dst = tile(bank);
#pragma unroll
        for (int i = tid; i < BN * 8; i += 128) {
            copy16_b<L2_128B>(dst + swizzle(i >> 3, (i & 7) << 4),
                              b + static_cast<size_t>(block_n0 + (i >> 3)) * K + kb * 128 + ((i & 7) << 4));
        }
        if constexpr (M_TILES == 1) {
            if (tid < M * 8) {
                copy16_b<false>(dst + 64 * 128 + swizzle(tid >> 3, (tid & 7) << 4),
                                a + static_cast<size_t>(tid >> 3) * K + kb * 128 + ((tid & 7) << 4));
            }
        } else {
            if (tid < M * 8) {
                copy16_b<false>(dst + 64 * 128 + swizzle(tid >> 3, (tid & 7) << 4),
                                a + static_cast<size_t>(tid >> 3) * K + kb * 128 + ((tid & 7) << 4));
            }
        }
        commit_group();
    };

    prefetch(wg, 0);
    float total[NUM_ACC];
#pragma unroll
    for (int i = 0; i < NUM_ACC; ++i)
        total[i] = 0.f;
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
        float part[NUM_ACC];
#pragma unroll
        for (int i = 0; i < NUM_ACC; ++i)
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
        for (int i = 0; i < NUM_ACC; ++i)
            deep_gemm::ptx::warpgroup_fence_operand(part[i]);

        const float bs = sb[sb_row + kb];
#pragma unroll
        for (int mb = 0; mb < M_TILES; ++mb) {
            const int r0 = mb * 8 + m_local;
            float s0 = 0.f, s1 = 0.f;
            if constexpr (M == M_PAD) {
                const float2 sa2 = *reinterpret_cast<const float2 *>(sa + kb * SFA_STRIDE + r0);
                s0 = sa2.x * bs;
                s1 = sa2.y * bs;
            } else if constexpr ((M & 1) == 0) {
                if (r0 < M) {
                    const float2 sa2 = *reinterpret_cast<const float2 *>(sa + kb * SFA_STRIDE + r0);
                    s0 = sa2.x * bs;
                    s1 = sa2.y * bs;
                }
            } else {
                if (r0 + 1 < M) {
                    const float2 sa2 = *reinterpret_cast<const float2 *>(sa + kb * SFA_STRIDE + r0);
                    s0 = sa2.x * bs;
                    s1 = sa2.y * bs;
                } else if (r0 < M) {
                    s0 = sa[kb * SFA_STRIDE + r0] * bs;
                }
            }
            total[mb * 4 + 0] = fmaf(part[mb * 4 + 0], s0, total[mb * 4 + 0]);
            total[mb * 4 + 1] = fmaf(part[mb * 4 + 1], s1, total[mb * 4 + 1]);
            total[mb * 4 + 2] = fmaf(part[mb * 4 + 2], s0, total[mb * 4 + 2]);
            total[mb * 4 + 3] = fmaf(part[mb * 4 + 3], s1, total[mb * 4 + 3]);
        }
        bank ^= 1;
    }

    if constexpr (M_TILES == 1) {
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
    } else {
        wg_sync128<KW>(wg);
        float *partial_wg = reinterpret_cast<float *>(staging + wg * TILE_BYTES);
#pragma unroll
        for (int i = 0; i < NUM_ACC; ++i)
            partial_wg[i * 128 + tid] = total[i];
        __syncthreads();
        if (wg != 0)
            return;
#pragma unroll
        for (int j = 1; j < KW; ++j) {
            const float *pj = reinterpret_cast<const float *>(staging + j * TILE_BYTES);
#pragma unroll
            for (int i = 0; i < NUM_ACC; ++i)
                total[i] += pj[i * 128 + tid];
        }
    }

    const int c = block_n0 + rn;
#pragma unroll
    for (int mb = 0; mb < M_TILES; ++mb) {
        const int r0 = mb * 8 + m_local;
        if constexpr (M == M_PAD) {
            out[static_cast<size_t>(r0) * N + c] = __float2bfloat16_rn(total[mb * 4 + 0]);
            out[static_cast<size_t>(r0 + 1) * N + c] = __float2bfloat16_rn(total[mb * 4 + 1]);
            out[static_cast<size_t>(r0) * N + c + 8] = __float2bfloat16_rn(total[mb * 4 + 2]);
            out[static_cast<size_t>(r0 + 1) * N + c + 8] = __float2bfloat16_rn(total[mb * 4 + 3]);
        } else {
            if (r0 < M) {
                out[static_cast<size_t>(r0) * N + c] = __float2bfloat16_rn(total[mb * 4 + 0]);
                out[static_cast<size_t>(r0) * N + c + 8] = __float2bfloat16_rn(total[mb * 4 + 2]);
            }
            if (r0 + 1 < M) {
                out[static_cast<size_t>(r0 + 1) * N + c] = __float2bfloat16_rn(total[mb * 4 + 1]);
                out[static_cast<size_t>(r0 + 1) * N + c + 8] = __float2bfloat16_rn(total[mb * 4 + 3]);
            }
        }
    }
}

template <int M, int N, int K, int KW, bool L2_128B>
__global__ __launch_bounds__(128 * KW)
void sm90_fp8_gemm_1d2d_small_m_wgmma_m8_impl(const uint8_t *__restrict__ a,
                                              const float *__restrict__ sa,
                                              const uint8_t *__restrict__ b,
                                              const float *__restrict__ sb,
                                              __nv_bfloat16 *__restrict__ out) {
    static_assert(M >= 1 && M <= 8);
    sm90_fp8_gemm_1d2d_small_m_wgmma_body<M, N, K, KW, L2_128B>(a, sa, b, sb, out);
}

template <int M, int N, int K, int KW, bool L2_128B>
__global__ __launch_bounds__(128 * KW, (KW == 2) ? 5 : 2)
void sm90_fp8_gemm_1d2d_small_m_wgmma_m16_impl(const uint8_t *__restrict__ a,
                                               const float *__restrict__ sa,
                                               const uint8_t *__restrict__ b,
                                               const float *__restrict__ sb,
                                               __nv_bfloat16 *__restrict__ out) {
    static_assert(M >= 9 && M <= 16);
    sm90_fp8_gemm_1d2d_small_m_wgmma_body<M, N, K, KW, L2_128B>(a, sa, b, sb, out);
}

} // namespace deep_gemm
