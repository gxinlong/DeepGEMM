#pragma once

#include <deep_gemm/common/sm90_mxfp4_decode.cuh>

namespace deep_gemm {

// Decode 8 signed INT4 nibbles (MAD-coded) to exact E4M3 q/512 bytes.
CUTLASS_DEVICE uint2 sm90_int4x8_to_e4m3x8_bits(uint32_t packed) {
    const auto decode4 = [](uint32_t val) {
        const uint32_t low = val & 0x0f0f0f0fu;
        const uint32_t sign = (val >> 3) & 0x01010101u;
        uint32_t result;
        asm("mad.lo.u32 %0, %1, 121, %2;" : "=r"(result) : "r"(sign), "r"(low));
        return result;
    };
    return {decode4(packed), decode4(packed >> 4)};
}

template <uint32_t kGroupBytes, uint32_t kRow, uint32_t kS>
CUTLASS_DEVICE void sm90_int4_decode_rs_row(const uint32_t& word_addr, uint32_t (&frag)[4][4]) {
    #pragma unroll
    for (uint32_t g = 0; g < 4; ++g) {
        uint32_t word;
        const uint32_t addr = word_addr + g * kGroupBytes + kRow * 16;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(word) : "r"(addr));
        const uint2 d = sm90_int4x8_to_e4m3x8_bits(word);
        frag[g][kS] = d.x;
        frag[g][2 + kS] = d.y;
    }
}

// Four K32 matrices share the scalar decoder's output ownership.
template <uint32_t kRow, uint32_t kS>
CUTLASS_DEVICE void sm90_int4_decode_rs_row_ldmatrix(
    const uint32_t& matrix_addr, uint32_t (&frag)[4][4]) {
    uint32_t word[4];
    const uint32_t addr = matrix_addr + kRow * 16u;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(word[0]), "=r"(word[1]), "=r"(word[2]), "=r"(word[3])
        : "r"(addr) : "memory");
    #pragma unroll
    for (uint32_t g = 0; g < 4; ++g) {
        const uint2 decoded = sm90_int4x8_to_e4m3x8_bits(word[g]);
        frag[g][kS] = decoded.x;
        frag[g][2 + kS] = decoded.y;
    }
}

// Four row-part matrices at one K32 slice.
template <uint32_t kStride, uint32_t kG>
CUTLASS_DEVICE void sm90_int4_decode_rs_rows_ldmatrix(
    const uint32_t& matrix_addr, uint32_t (&frag)[2][4][4]) {
    uint32_t word[4];
    const uint32_t addr = matrix_addr + kG * kStride;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(word[0]), "=r"(word[1]), "=r"(word[2]), "=r"(word[3])
        : "r"(addr) : "memory");
    #pragma unroll
    for (uint32_t part = 0; part < 4; ++part) {
        const uint2 decoded = sm90_int4x8_to_e4m3x8_bits(word[part]);
        frag[part / 2][kG][part % 2] = decoded.x;
        frag[part / 2][kG][2 + part % 2] = decoded.y;
    }
}

} // namespace deep_gemm
