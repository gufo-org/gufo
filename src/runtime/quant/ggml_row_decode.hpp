#ifndef GUFO_CORE_QUANT_GGML_ROW_DECODE_HPP_
#define GUFO_CORE_QUANT_GGML_ROW_DECODE_HPP_

#include <cstddef>
#include <cstdint>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {

// The row decoders of ggml_dequant.hpp, which the extension API promises as
// gufo/ext/ggml_dequant.hpp. Block layouts, codebooks and dot products stay in
// ggml_dequant.hpp, without a promise.
//
// Each Dequantize* function writes `k` floats, where `k` is a whole number of
// the format's blocks; elements past the last whole block are not written.

/// Converts the bits of an IEEE 754 half-precision value to float.
float Fp16ToFloat(std::uint16_t h) noexcept;

// Dequantize row of Q4_K to float
void DequantizeQ4_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q5_K to float
void DequantizeQ5_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q6_K to float
void DequantizeQ6_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q3_K to float
void DequantizeQ3_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q8_K to float
void DequantizeQ8_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q8_0 to float
void DequantizeQ8_0(const void* src, float* dst, std::size_t k);

// Dequantize row of Q5_1 to float
void DequantizeQ5_1(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ4_NL to float
void DequantizeIQ4_NL(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ4_XS to float
void DequantizeIQ4_XS(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ3_S to float
void DequantizeIQ3_S(const void* src, float* dst, std::size_t k);

// The remaining GGML block formats, element for element as ggml-quants.c's
// dequantize_row_* (Q4_0, Q4_1, Q5_0: 32 elements; Q2_K and the IQ1/IQ2/IQ3
// formats: 256).
void DequantizeQ4_0(const void* src, float* dst, std::size_t k);
void DequantizeQ4_1(const void* src, float* dst, std::size_t k);
void DequantizeQ5_0(const void* src, float* dst, std::size_t k);
void DequantizeQ2_K(const void* src, float* dst, std::size_t k);
void DequantizeIQ2_XXS(const void* src, float* dst, std::size_t k);
void DequantizeIQ2_XS(const void* src, float* dst, std::size_t k);
void DequantizeIQ2_S(const void* src, float* dst, std::size_t k);
void DequantizeIQ3_XXS(const void* src, float* dst, std::size_t k);
void DequantizeIQ1_S(const void* src, float* dst, std::size_t k);
void DequantizeIQ1_M(const void* src, float* dst, std::size_t k);

/// Dequantizes `k` elements of one row of F32, F16, BF16 or any block format
/// with a decoder above. Returns false and writes nothing for the other types
/// (Q8_1, MXFP4 and I32) and for `k` that is not a whole number of blocks.
[[nodiscard]] bool DequantizeRow(core::GgmlType type, const void* src,
                                 float* dst, std::size_t k);

}  // namespace gufo::quant

#endif  // GUFO_CORE_QUANT_GGML_ROW_DECODE_HPP_
