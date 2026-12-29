// A fake libloom_text_embed for testing the Loom runner without a GPU: a
// byte-level model whose logit rows are a scripted function of (last consumed
// token, position). It implements the C API the runner calls, including the
// ABI 2 logits readback, and records every epoch so tests can assert which
// ones left logits.
#ifndef GUFO_LOOM_FAKE_EMBED_HPP_
#define GUFO_LOOM_FAKE_EMBED_HPP_

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace fake {

inline constexpr int kBytes = 256;
inline constexpr int kEos = 256;
inline constexpr int kVocabulary = 257;  // 256 byte tokens and EOS
inline constexpr int kWidth = 384;       // padded to 128

// Scripts a row: fills `out` (kWidth floats, pre-filled with -3e38) for the
// state after consuming `last` at position `position`.
using Script = std::function<void(int last, int position, float* out)>;

struct Epoch {
  std::vector<std::uint32_t> rows;
  std::vector<int> tokens;
  std::vector<bool> exported;  // per row: its logit row was downloaded
  bool host_tokens{false};
  bool prefill{false};  // a row's prompt or catch-up, not a decode epoch
};

struct State {
  Script script;
  std::vector<Epoch> epochs;
  bool declares_logits{true};
  // Verified tokens per step of the package's drafter; 0 without one.
  std::uint32_t draft_depth{0};
  // Tokens the package's own drafter gets right in each step without copies.
  std::uint32_t own_accepts{0};
  // What the drafter reports it proposed per drafted step.
  std::uint32_t proposals{UINT32_MAX};
  // The package cannot open without its drafter, failing with this error.
  std::string undrafted_error;
  // How the last open that succeeded was asked for, and how many were tried.
  bool opened_undrafted{false};
  std::uint32_t opens{0};
  // What the fake chat program renders for the placeholder tool call.
  std::string tool_call_text{
      "<tool_call>\n{\"name\": \"qprobe\", \"arguments\": {\"zz\": "
      "7}}\n</tool_call>"};
  std::string reasoning_close{"</think>"};
  // The body of the last request bound to a row: its sampling.
  std::string bound_body;
  // The body of the last chat render.
  std::string chat_body;
  // The document a request naming Q7copy9 renders in its prompt.
  std::string copy_text;
  // The output reader withholds tool calls from this marker on, as
  // packages' readers do.
  bool withhold_calls{false};
  std::string call_marker{"<tool_call>"};
  // Byte tokens that stand for a control token, and its text.
  std::map<std::int32_t, std::string> controls;
  // What the package's parser returns for the withheld calls: their JSON
  // array, or, when tools_error is nonempty, a failure with that error.
  std::string tools_json;
  std::string tools_error;
  // Nonempty: a decode epoch fails with this error, as Loom formats it.
  std::string decode_error;
  // Opening with fewer epoch spans fails as Loom's compiler rejects a
  // kernel; the spans the last open asked for.
  std::uint32_t reject_spans_below{0};
  std::uint32_t opened_spans{0};
  // Runs as each decode epoch starts, under the runner's model lock.
  std::function<void()> on_decode;
  // Input ranges {offset, count} a prepared request reports as images.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> media;
  // The consumed positions images were projected from, per request to do so.
  std::vector<std::size_t> projected_from;
  // Nonzero: request input that continues a row stops at the last multiple of
  // this many tokens it reaches, as Qwen4 35B-A3B's epochs do.
  std::size_t request_block{0};
  // Whether each span of request input asked for a selection.
  std::vector<bool> request_selects;
  // Pinning a row succeeds (no capacity otherwise); the pins made.
  bool pinnable{false};
  std::uint32_t pins{0};
  // Checkpoints released, in order.
  std::vector<const void*> released;
  // The layout of checkpoint images (unsupported while the block is zero) and
  // the pages rows and new checkpoints share.
  std::uint32_t image_block{0};
  std::uint64_t image_fixed{0}, image_page{0};
  std::uint32_t pool_pages{0};
  // Image checkpoints not released yet, and the most image bytes one call
  // moved.
  std::set<const void*> images;
  std::size_t largest_image_copy{0};
};

State& state();
void reset();
// The argmax token of a scripted row (what the device selects).
int Argmax(const float* row);

}  // namespace fake

#endif
