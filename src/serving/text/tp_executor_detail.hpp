#ifndef GUFO_SERVING_TEXT_TP_EXECUTOR_DETAIL_HPP_
#define GUFO_SERVING_TEXT_TP_EXECUTOR_DETAIL_HPP_

#include <bit>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/cache/disk.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/lora/lora_leases.hpp"
#include "src/serving/text/response_format.hpp"
#include "src/serving/text/tp_executor.hpp"

namespace gufo::server::tp_detail {

inline void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

[[nodiscard]] inline std::string_view OpName(TpInstructionOp op) {
  switch (op) {
    case TpInstructionOp::kInvalidate:
      return "reset";
    case TpInstructionOp::kPrefill:
      return "prefill";
    case TpInstructionOp::kAdvance:
      return "advance";
    case TpInstructionOp::kDecode:
      return "decode";
    case TpInstructionOp::kReuse:
      return "reuse";
    case TpInstructionOp::kCancelPrepare:
      return "cancel-prepare";
    case TpInstructionOp::kAdvanceBatch:
      return "batched advance";
    case TpInstructionOp::kPromptContext:
      return "prompt context";
    case TpInstructionOp::kBeginRestore:
      return "begin-restore";
    case TpInstructionOp::kValidate:
      return "validate";
    case TpInstructionOp::kReconcile:
      return "reconcile";
    case TpInstructionOp::kStash:
      return "stash";
    case TpInstructionOp::kLoadStashed:
      return "load-stashed";
    case TpInstructionOp::kDecodeBatch:
      return "batched decode";
    case TpInstructionOp::kInstallLora:
      return "lora";
    case TpInstructionOp::kEnd:
      return "end";
    case TpInstructionOp::kNone:
      break;
  }
  return "unknown";
}

[[nodiscard]] inline std::string Hex(std::uint64_t value) {
  char text[19];
  std::snprintf(text, sizeof(text), "%016llx",
                static_cast<unsigned long long>(value));
  return text;
}

/// A batch member is recorded in its request exactly like the advance or
/// decode it replaces, so both ranks agree on a request's calls however they
/// are batched.
[[nodiscard]] inline TpInstruction MemberCall(TpInstructionOp op,
                                              const TpBatchMember& member) {
  if (op == TpInstructionOp::kDecodeBatch) {
    return {.op = TpInstructionOp::kDecode,
            .state = member.state,
            .count = member.count,
            .rng = member.rng,
            .pending = member.pending};
  }
  return {.op = TpInstructionOp::kAdvance,
          .state = member.state,
          .token = member.token};
}

[[nodiscard]] inline sampling::SamplerState::DrawState DrawFromWire(
    std::uint64_t rng, std::int32_t pending) {
  return {.rng = rng,
          .pending = pending >= 0 ? std::optional<sampling::TokenId>(
                                        static_cast<sampling::TokenId>(pending))
                                  : std::nullopt};
}

/// Both ranks record which prompt context a state was bound to, so a request
/// whose images reached rank 1 differently fails the agreement check.
inline void DigestTpContext(
    TpExecutionDigest& digest,
    const std::shared_ptr<const TextPromptContext>& context) {
  const std::span<const std::uint8_t> identity =
      context != nullptr
          ? std::span<const std::uint8_t>(context->cache_identity)
          : std::span<const std::uint8_t>{};
  digest.Add(identity.size());
  for (const auto byte : identity) {
    digest.Add(byte);
  }
}

/// Both ranks record which LoRA selection a state was bound to, so a request
/// whose adapter terms reached rank 1 differently fails the agreement check.
inline void DigestTpLora(
    TpExecutionDigest& digest,
    const std::shared_ptr<const ext::TextLoraSelection>& selection) {
  if (selection == nullptr || selection->empty()) {
    digest.Add(0);
    return;
  }
  digest.Add(selection->size());
  const auto tag = hip::PlanTags(*selection).cache;
  digest.Add(tag.size());
  for (const char ch : tag) {
    digest.Add(static_cast<std::uint8_t>(ch));
  }
  for (const auto& term : *selection) {
    const float scale = term.scale == 0.0f ? 0.0f : term.scale;
    digest.Add(std::bit_cast<std::uint32_t>(scale));
    digest.Add(term.multipliers.size());
    for (const float multiplier : term.multipliers) {
      const float canonical = multiplier == 0.0f ? 0.0f : multiplier;
      digest.Add(std::bit_cast<std::uint32_t>(canonical));
    }
  }
}

/// A rank's component descriptors, as rank 1 reports them when the pair forms.
[[nodiscard]] inline std::vector<std::byte> EncodeDescriptors(
    std::span<const cache::ComponentDescriptor> components) {
  std::vector<std::byte> out;
  const auto put = [&](std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) {
      out.push_back(static_cast<std::byte>(value >> (8 * i)));
    }
  };
  put(components.size());
  for (const auto& d : components) {
    put(d.id.value);
    put(d.layout_version);
    put(static_cast<std::uint64_t>(d.kind));
    put(d.row_bytes);
    put(d.rows_per_chunk);
    put(d.state_bytes);
    put(d.window_rows);
  }
  return out;
}

/// Forward calls exchange partials, so they run inside a collective scope.
[[nodiscard]] inline bool RunsForward(TpInstructionOp op) {
  return op == TpInstructionOp::kPrefill || op == TpInstructionOp::kAdvance ||
         op == TpInstructionOp::kDecode ||
         op == TpInstructionOp::kAdvanceBatch ||
         op == TpInstructionOp::kDecodeBatch;
}

/// Why a batch member's failure breaks the pair, or empty when it does not:
/// a constraint's runtime failure under a constraint both ranks hold, or
/// nonfinite logits from an adapted forward both ranks ran, is met at the same
/// point on both. Any other may be this rank's alone, and the peer may wait in
/// an exchange this rank never makes.
[[nodiscard]] inline std::string UnsharedMemberFailure(
    std::size_t member, const std::exception_ptr& failure,
    bool constraint_shared, bool lora_shared = false) {
  if (!failure)
    return {};
  std::string what = "unknown error";
  try {
    std::rethrow_exception(failure);
  } catch (const sampling::ConstraintRuntimeError& error) {
    if (constraint_shared)
      return {};
    what = error.what();
  } catch (const sampling::NonfiniteLogits& error) {
    if (lora_shared)
      return {};
    what = error.what();
  } catch (const std::exception& error) {
    what = error.what();
  } catch (...) {
  }
  return "batch member " + std::to_string(member) + " failed: " + what;
}

/// The constraint rank 0 bound for a request, built again from its source by
/// the same code (ConstrainChatRequest) on this rank's runner. The request
/// it rebuilds holds only the source's fields, a stand-in call for a history
/// with tool calls, and no reasoning options: the runner's grammar hooks must
/// read nothing else (see `TpTextRunnerFactory`).
inline std::shared_ptr<const sampling::TokenConstraint> RebuildConstraint(
    const TpConstraintSource& source, const TextModelRunner& runner) {
  if (source.tool_choice >
      static_cast<std::uint8_t>(ChatRequest::ToolChoice::kRequired))
    throw std::invalid_argument("unknown tool choice");
  ChatRequest request;
  for (const auto& tool : source.tools)
    request.tools.push_back({.name = tool.name,
                             .description = tool.description,
                             .parameters_json = tool.parameters_json,
                             .definition_json = tool.definition_json});
  request.tool_choice =
      static_cast<ChatRequest::ToolChoice>(source.tool_choice);
  request.parallel_tool_calls = source.parallel_tool_calls;
  // ConstrainChatRequest only asks whether the history holds a call.
  if (source.history_tool_calls) {
    auto& call = request.messages.emplace_back();
    call.role = decltype(call.role)::kAssistant;
    call.tool_calls.emplace_back().name = "history";
  }
  if (!source.response_format_json.empty()) {
    const auto format = json::parse(source.response_format_json);
    request.response_format =
        ParseResponseFormat(&format, source.response_format_responses);
  }
  sampling::SamplingConfig config;
  // Rank 0's initial output state, unchanged: kAuto leaves room for an
  // opener, which kContent would not.
  (void)ConstrainChatRequest(request, runner, &config, nullptr, nullptr,
                             source.initial_output_state);
  if (config.constraint == nullptr)
    throw std::invalid_argument("the source describes no constraint");
  return config.constraint;
}

/// Which of rank 0's disk files rank 1 was told about. The caller serializes
/// calls (DiskMirror's mutex), so a notice's decision and its send keep one
/// order.
class TpDiskAnnouncements {
public:
  using File = cache::TpDiskFile;
  /// A publication starts or ends reading its files. While any reads, a
  /// removal of a file not yet announced leaves a tombstone.
  void BeginPublish() noexcept { ++publishing_; }
  void EndPublish() noexcept {
    if (--publishing_ == 0) {
      tombstones_.clear();
    }
  }
  [[nodiscard]] bool Announced(const File& file) const {
    return announced_.contains(file);
  }
  /// Whether to announce `file`: false once announced, or removed meanwhile.
  [[nodiscard]] bool Announce(const File& file) {
    return !tombstones_.contains(file) && announced_.insert(file).second;
  }
  /// Whether rank 1 must hear of the removal: only of an announced file.
  /// While a publication reads, the file is tombstoned even if announced: it
  /// may hold a chunk that publication shares, and must not announce again.
  [[nodiscard]] bool Remove(const File& file) {
    if (publishing_ != 0) {
      tombstones_.insert(file);
    }
    return announced_.erase(file) != 0;
  }

private:
  std::set<File> announced_;
  /// Files removed while a publication reads.
  std::set<File> tombstones_;
  std::size_t publishing_{0};
};

}  // namespace gufo::server::tp_detail

#endif  // GUFO_SERVING_TEXT_TP_EXECUTOR_DETAIL_HPP_
