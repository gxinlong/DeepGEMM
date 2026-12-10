#pragma once

#include <deep_gemm/common/sm90_mxfp4_decode.cuh>

namespace deep_gemm {

// Match either MAD-coded or q+8-coded opaque tiles.
// Shared-operand fallback reconstructs signed E4M3 q/512 in both cases.
template <bool kOffsetEncoding = false>
CUTLASS_DEVICE uint2 sm90_int4x8_to_e4m3x8_bits(uint32_t packed) {
    if constexpr (not kOffsetEncoding) {
        const auto decode4 = [](uint32_t val) {
            const uint32_t low = val & 0x0f0f0f0fu;
            const uint32_t sign = (val >> 3) & 0x01010101u;
            uint32_t result;
            asm("mad.lo.u32 %0, %1, 121, %2;" : "=r"(result) : "r"(sign), "r"(low));
            return result;
        };
        return {decode4(packed), decode4(packed >> 4)};
    } else {
        const auto decode4 = [](uint32_t val) {
            uint32_t pos;
            asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(pos) : "r"(val << 4));
            // Positive: low3. Negative: 7-low3 plus129 gives136-low3.
            // Each byte is at most136, so the packed addition cannot carry.
            const uint32_t magnitude = (val ^ ~pos) & 0x07070707u;
            return magnitude + (~pos & 0x81818181u);
        };
        return {decode4(packed), decode4(packed >> 4)};
    }
}

// E4M3 bytes 0..15 exactly represent n/512 for all unsigned INT4 n.
CUTLASS_DEVICE uint2 sm90_uint4x8_to_e4m3x8_bits(uint32_t packed) {
    return {packed & 0x0f0f0f0fu, (packed >> 4) & 0x0f0f0f0fu};
}

template <uint32_t kGroupBytes, uint32_t kRow, uint32_t kS, bool kOffsetEncoding = false>
CUTLASS_DEVICE void sm90_int4_decode_rs_row(const uint32_t& word_addr, uint32_t (&frag)[4][4]) {
    #pragma unroll
    for (uint32_t g = 0; g < 4; ++g) {
        uint32_t word;
        const uint32_t addr = word_addr + g * kGroupBytes + kRow * 16;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(word) : "r"(addr));
        const uint2 d = kOffsetEncoding ? sm90_uint4x8_to_e4m3x8_bits(word) : sm90_int4x8_to_e4m3x8_bits<false>(word);
        frag[g][kS] = d.x;
        frag[g][2 + kS] = d.y;
    }
}

} // namespace deep_gemm
