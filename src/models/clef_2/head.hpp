// The joint schema head of Clef-2: it turns the final hidden state of every
// prompt token into one logit per option (docs/internal/models/clef-2).
//
// The hidden states are consumed pass by pass and never kept: a pass leaves
// its rows of the 1024-wide memory and its share of the span means.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <string>
#include <vector>

#include "src/models/clef_2/request.hpp"

namespace gufo::models::clef_2 {

/// Not thread-safe. Throws hip::DeviceError when the device fails.
class JointHead {
public:
  /// Uploads the head in `reader`, which must outlive it, and allocates the
  /// buffers for prompts of `max_tokens`. Null with `error` when a tensor is
  /// missing or has another shape.
  [[nodiscard]] static std::unique_ptr<JointHead> Load(
      const core::GgufReader& reader, std::uint32_t max_tokens,
      std::string* error);
  ~JointHead();
  JointHead(const JointHead&) = delete;
  JointHead& operator=(const JointHead&) = delete;

  /// What Load takes on the device.
  [[nodiscard]] static std::uint64_t DeviceBytes(std::uint32_t max_tokens);

  /// Starts a request, which must outlive Finish.
  void Begin(const EncodedRequest& request);
  /// The rows [position, position + rows) of the hidden states, 2048 floats
  /// each, on the device. The work is queued on `stream`, a hipStream_t, which
  /// stays the stream of the request.
  void Consume(std::uint32_t position, std::uint32_t rows, const float* hidden,
               void* stream);
  /// The logits after the last row, in the request's order.
  [[nodiscard]] std::vector<std::vector<float>> Finish();

private:
  struct Impl;
  explicit JointHead(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::clef_2
