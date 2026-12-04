#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/text.hpp"

namespace gufo::models::qwen4_35b_a3b {

[[nodiscard]] bool ProbeQwen4(std::string_view model_root);
/// A Qwen4-35B-A3B `qwen4exp` GGUF (2048-wide stream) whose trunk experts
/// this engine can load.
[[nodiscard]] bool ProbeQwen4Gguf(const core::GgufReader& reader);
/// The MTP block to load: `requested` (a sidecar) when set, else the model
/// file itself when it carries its `nextn` block (blk.<trunk>.nextn.*),
/// else empty.
[[nodiscard]] std::string ResolveMtpPath(const core::GgufReader& reader,
                                         const std::string& model_path,
                                         const std::string& requested);
/// The model card's: thinking temperature 1.0, top-p 0.95, top-k 20;
/// non-thinking 0.7, 0.8, top-k 20, presence penalty 1.5 (the Qwen3.8
/// preset's values). The runner descriptor and the provider probe use them.
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
Qwen4SamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
Qwen4SamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::qwen4_35b_a3b
