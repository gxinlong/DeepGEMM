#pragma once

#include <deep_gemm/common/sm90_mxfp4_decode.cuh>

namespace deep_gemm {

// Exact INT4 -> E4M3 conversion. Magnitude selectors retain the low three
// two's-complement bits. Signs are reordered at load time so byte i holds
// signs i and i+4 in bits 3 and 7, respectively. PRMT sign extension expands
// four signs directly, avoiding per-half selector shifts and masks.
CUTLASS_DEVICE uint2 sm90_int4x8_to_e4m3x8_bits(uint32_t packed) {
    uint2 out;
    const auto decode4 = [](uint32_t selector, uint32_t mask) {
        const uint32_t positive = __byte_perm(0x44403800u, 0x4e4c4a48u, selector);
        const uint32_t negative = __byte_perm(0xcaccced0u, 0xb8c0c4c8u, selector);
        return (positive & ~mask) | (negative & mask);
    };
    const uint32_t selector = packed & 0x77777777u;
    // CUDA __byte_perm masks the selector's high bit; use PTX PRMT to get
    // its sign-extension mode (selectors 8,9,a,b).
    uint32_t mask0, mask1;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask0) : "r"(packed << 4u));
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask1) : "r"(packed));
    out.x = decode4(selector, mask0);
    out.y = decode4(selector >> 16u, mask1);
    return out;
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
