#ifndef GUFO_SERVER_FRONTIER_TEXT_HPP_
#define GUFO_SERVER_FRONTIER_TEXT_HPP_

#include <cstddef>
#include <optional>
#include <span>
#include <string>

#include "gufo/ext/text.hpp"
#include "src/serving/text/continuation_types.hpp"

namespace gufo::server {

// Text matching for ComponentTextCache::AlignToLiveFrontier (#1154).
struct FrontierEnd {
  // Prompt tokens the frontier's text covers.
  std::size_t prompt{};
  // Bytes of the last of them past the frontier's end, when it ends inside
  // one, as a reply cut off by the token limit can.
  std::string partial;
  // Frontier tokens whose text the prompt covers: all of them, or fewer when
  // the whole prompt is byte-identical text ending at a frontier token
  // boundary (an unchanged retry of a prompt that was itself aligned).
  std::size_t frontier{};
};

// Where a chat template may have trimmed whitespace from a reply in
// `frontier`: at the start of a reply, or at its end or before its final
// (end-of-turn) token. Without a template nothing was trimmed.
struct TrimEdges {
  std::span<const std::size_t> starts, ends;
};

// Where the text of all of `frontier` ends in `prompt`, or nothing when the
// texts differ first. A prompt whose whole text exactly equals a longer prefix
// of the frontier, ending at one of its token boundaries, covers that prefix.
// Only tokens past an ID mismatch are decoded; equal IDs at a shared boundary
// are skipped as they are. The template trims whitespace
// around message content, and the response parser around reasoning, so frontier
// whitespace the prompt lacks matches only at the edges of a reply or at the
// end of its reasoning, where the frontier ends or both continue with the same
// token. Whitespace a client removed elsewhere is an edit.
std::optional<FrontierEnd> FrontierTextEnd(
    std::span<const ContinuationToken> frontier,
    std::span<const ContinuationToken> prompt, std::size_t common,
    const ext::TextModelRunner& runner, TrimEdges edges);

}  // namespace gufo::server

#endif  // GUFO_SERVER_FRONTIER_TEXT_HPP_
