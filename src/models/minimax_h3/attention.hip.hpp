#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::minimax_h3::dit_ops {

// Dense, noncausal BF16 attention, head dimension 128, over the queries, keys
// and values of LaunchQkv. The output is packed for the attention output
// projection, heads * 128 columns over PaddedRows(rows).
void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream);

}  // namespace gufo::minimax_h3::dit_ops
