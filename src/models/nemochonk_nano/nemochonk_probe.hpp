#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>

namespace gufo::models::nemochonk {

/// Strict and GPU-free: true only for a NemoChonk trunk GGUF whose
/// hyper-parameters, tensors, shapes and types are all the ones this extension
/// loads (Unsloth's UD-Q4_K_XL layout: MXFP4 experts, Q8_0 projections).
[[nodiscard]] bool ProbeNemoChonkGguf(const core::GgufReader& reader,
                                      std::string* reason);
/// The registry's signature.
[[nodiscard]] bool ProbeNemoChonkGguf(const core::GgufReader& reader);
/// Opens `model_root` (the first shard) and probes it.
[[nodiscard]] bool ProbeNemoChonk(std::string_view model_root);

}  // namespace gufo::models::nemochonk
