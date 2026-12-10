#pragma once

#include <deep_gemm/common/sm90_mxfp4_decode.cuh>

namespace deep_gemm {

// Load-time encoding: q>=0 -> q, q<0 -> 7-q. Four byte lanes
// decode to E4M3 q/512; FP32 weight scales are multiplied by 512.
// Byte i holds codes i and i+4 in its low and high nibbles.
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

} // namespace deep_gemm
