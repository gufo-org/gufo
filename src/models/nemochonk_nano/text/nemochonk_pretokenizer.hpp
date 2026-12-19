// Hand-written scanner equivalent to the Tekken "tekken-num3" split regex
// (Mistral 5's tekken.json pre-tokenizer, behavior Isolated). std::regex is
// not used.
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// |
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
// | ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace nemochonk::text {

/// Appends the [begin, end) byte ranges of the pieces of `text`, in order. The
/// ranges tile `text` exactly.
void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out);

}  // namespace nemochonk::text
