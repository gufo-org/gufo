#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace gufo::models::qwen4exp {

/// The final hidden rows of one prompt pass, merged and normed: what the
/// output head reads. `data` holds rows x width F32 on the device, valid only
/// for work queued on `stream` (a hipStream_t) during the call.
struct HiddenRows {
  std::uint32_t position;  ///< of the first row in the prompt
  std::uint32_t rows;
  std::uint32_t width;
  const float* data;
  void* stream;
};
/// Returns false, with a message, to fail the pass.
using HiddenSink = std::function<bool(const HiddenRows&, std::string*)>;

}  // namespace gufo::models::qwen4exp
