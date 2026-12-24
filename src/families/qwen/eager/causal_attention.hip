#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/eager/causal_attention.hpp"
#include "src/families/qwen/eager/causal_attention_rows.hpp"

namespace gufo::qwen::eager {
namespace {

using causal::kHeadDim;
using causal::kSharing;
using causal::kThreads;

constexpr std::size_t kMaxSharedBytes = 64U * 1024U;

struct CausalGroups {
  CausalSpan spans[kMaxCausalSpans]{};
  /// The first token and workgroup row of each span.
  std::uint32_t tokens[kMaxCausalSpans]{};
  std::uint32_t groups[kMaxCausalSpans]{};
  std::uint32_t count{0};
};

// The workgroups of a key head follow each other and find its keys and values
// in the L2, which has no room for those of all the heads. The ones with the
// most keys go first.
template<int kTokens>
__launch_bounds__(kThreads) __global__
    void CausalAttentionKernel(const float* __restrict__ query,
                               float* __restrict__ output,
                               hip_bfloat16* __restrict__ output_bfloat16,
                               CausalGroups arguments, int heads) {
  constexpr int kRows = kTokens * kSharing;
  const int thread = threadIdx.x;
  const int kv_head = blockIdx.y;
  const int group = gridDim.x - 1 - blockIdx.x;
  int index = 0;
  while (index + 1 < static_cast<int>(arguments.count) &&
         group >= static_cast<int>(arguments.groups[index + 1])) {
    ++index;
  }
  const CausalSpan span = arguments.spans[index];
  const int position = static_cast<int>(span.position);
  const int span_tokens = static_cast<int>(span.tokens);
  // Token `t` of the workgroup sees `visible + t` keys, so all of them are on
  // the same side of `kLaneSums`.
  const int visible = ((position + 1) / kTokens +
                       (group - static_cast<int>(arguments.groups[index]))) *
                      kTokens;
  const int length = min(visible + kTokens - 1, position + span_tokens);
  const int first_token = visible - 1 - position;
  const auto token_at = [&](int row) GUFO_INLINE {
    return first_token + (row / kSharing);
  };
  const auto row_offset = [&](int row) GUFO_INLINE {
    const int token = min(max(token_at(row), 0), span_tokens - 1);
    return ((static_cast<std::size_t>(arguments.tokens[index]) + token) *
                heads +
            (kv_head * kSharing) + (row % kSharing)) *
           kHeadDim;
  };
  const std::size_t cache_offset =
      static_cast<std::size_t>(kv_head) * span.capacity * kHeadDim;

  extern __shared__ __align__(16) std::uint16_t scores[];
  float context[kRows];
  causal::Attend<kTokens>(
      span.keys + cache_offset, span.values + cache_offset, visible, length,
      length, thread,
      [&](int row, int vector) GUFO_INLINE {
        return stages::Constant(
            reinterpret_cast<const float4*>(query + row_offset(row))[vector]);
      },
      []() GUFO_INLINE {}, scores, context);
#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    const int token = token_at(row);
    if (token >= 0 && token < span_tokens) {
      const std::size_t offset = row_offset(row) + thread;
      if (output != nullptr) {
        output[offset] = context[row];
      }
      output_bfloat16[offset] = hip_bfloat16(context[row]);
    }
  }
}

template<int kTokens>
bool Launch(const float* query, float* output, void* output_bfloat16,
            const CausalGroups& arguments, std::uint32_t groups,
            std::uint32_t length, std::size_t heads, hipStream_t stream) {
  const std::size_t shared = static_cast<std::size_t>(causal::Pitch<kTokens>(
                                 static_cast<int>(length))) *
                             kTokens * kSharing * sizeof(std::uint16_t);
  if (shared > kMaxSharedBytes) {
    return false;
  }
  CausalAttentionKernel<kTokens>
      <<<dim3(groups, static_cast<unsigned>(heads / kSharing)), kThreads,
         shared, stream>>>(query, output,
                           static_cast<hip_bfloat16*>(output_bfloat16),
                           arguments, static_cast<int>(heads));
  return true;
}

}  // namespace

bool LaunchCausalAttention(const float* query, float* output,
                           void* output_bfloat16,
                           std::span<const CausalSpan> spans, std::size_t heads,
                           std::size_t kv_heads, std::size_t head_dim,
                           hipStream_t stream) {
  if (query == nullptr || output_bfloat16 == nullptr || spans.empty() ||
      spans.size() > kMaxCausalSpans || head_dim != kHeadDim || kv_heads == 0 ||
      heads != kv_heads * kSharing) {
    return false;
  }
  std::uint32_t length = 0;
  std::uint32_t tokens = 0;
  for (const CausalSpan& span : spans) {
    if (span.keys == nullptr || span.values == nullptr || span.tokens == 0 ||
        span.position >= span.capacity ||
        span.tokens > span.capacity - span.position) {
      return false;
    }
    length = std::max(length, span.position + span.tokens);
    tokens = std::max(tokens, span.tokens);
  }
  const auto launch = [&]<int kTokens>() {
    CausalGroups arguments;
    std::uint32_t first_token = 0;
    std::uint32_t groups = 0;
    for (std::size_t index = 0; index < spans.size(); ++index) {
      const CausalSpan& span = spans[index];
      arguments.spans[index] = span;
      arguments.tokens[index] = first_token;
      arguments.groups[index] = groups;
      first_token += span.tokens;
      groups += ((span.position + span.tokens) / kTokens) -
                ((span.position + 1) / kTokens) + 1;
    }
    arguments.count = static_cast<std::uint32_t>(spans.size());
    return Launch<kTokens>(query, output, output_bfloat16, arguments, groups,
                           length, heads, stream);
  };
  // Tokens that share a read of the caches save bandwidth, but a few of them
  // are faster in more workgroups. Long caches leave no room to share.
  return (tokens > 32 && launch.template operator()<4>()) ||
         (tokens > 8 && launch.template operator()<2>()) ||
         launch.template operator()<1>();
}

}  // namespace gufo::qwen::eager
