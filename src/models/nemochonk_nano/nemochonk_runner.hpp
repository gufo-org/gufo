#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::nemochonk {

/// Runner factory: loads the trunk, the tokenizer and (with --speculative mtp)
/// the MTP layer. Null with `*error` set when the model cannot be served.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::nemochonk
