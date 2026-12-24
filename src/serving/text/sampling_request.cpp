#include "src/serving/text/sampling_request.hpp"

#include <gufo/chat_request.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {
namespace {

GufoChatKind KindOf(const json::Value& value) {
  if (value.is_null())
    return GUFO_CHAT_KIND_NULL;
  if (value.is_bool())
    return GUFO_CHAT_KIND_BOOL;
  if (value.is_number())
    return GUFO_CHAT_KIND_NUMBER;
  if (value.is_string())
    return GUFO_CHAT_KIND_STRING;
  return value.is_array() ? GUFO_CHAT_KIND_ARRAY : GUFO_CHAT_KIND_OBJECT;
}

bool Flag(const json::Value& value) {
  if (value.is_array())
    return !value.empty() && std::ranges::all_of(value.items(), [](auto& item) {
      return item.is_string();
    });
  return value.is_object() ? value.empty() : value.as_bool();
}

std::vector<GufoChatMember> MembersOf(const json::Value& body) {
  std::vector<GufoChatMember> members;
  members.reserve(body.members().size());
  for (const auto& [name, value] : body.members())
    members.push_back(
        {.name = {reinterpret_cast<const std::uint8_t*>(name.data()),
                  name.size()},
         .kind = KindOf(value),
         .flag = Flag(value) ? 1 : 0,
         .number = value.as_double()});
  return members;
}

struct Reason {
  core::ffi::CallbackFailure failure;
  SamplingRequestError error;
};

void Keep(void* context, const GufoChatRejection* rejection) noexcept {
  core::ffi::Call<Reason>(context, [&](Reason& reason) {
    reason.error.message.assign(
        reinterpret_cast<const char*>(rejection->message),
        rejection->message_len);
    reason.error.code.assign(reinterpret_cast<const char*>(rejection->code),
                             rejection->code_len);
  });
}

/// The error of a check that ended with `status`, if it rejected the request.
std::optional<SamplingRequestError> Finish(GufoChatDecode status,
                                           Reason& reason) {
  reason.failure.Rethrow();
  switch (status) {
    case GUFO_CHAT_ACCEPTED:
      return std::nullopt;
    case GUFO_CHAT_REJECTED:
      return std::move(reason.error);
    case GUFO_CHAT_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_CHAT_STOPPED:
    case GUFO_CHAT_INTERNAL:
      break;
  }
  throw std::logic_error("request option check failed");
}

}  // namespace

std::optional<SamplingRequestError> ApplySampling(
    const GufoChatSampling& options, sampling::SamplingConfig* output) {
  const auto set = [&](std::uint32_t bit, const auto& value, auto* field) {
    if ((options.set & bit) != 0)
      *field = value;
  };
  set(GUFO_CHAT_SET_TEMPERATURE, options.temperature, &output->temperature);
  set(GUFO_CHAT_SET_TOP_K, options.top_k, &output->top_k);
  set(GUFO_CHAT_SET_TOP_P, options.top_p, &output->top_p);
  set(GUFO_CHAT_SET_MIN_P, options.min_p, &output->min_p);
  set(GUFO_CHAT_SET_MIN_KEEP, options.min_keep, &output->min_keep);
  set(GUFO_CHAT_SET_SEED, options.seed, &output->seed);
  set(GUFO_CHAT_SET_REPEAT_PENALTY, options.repeat_penalty,
      &output->repeat_penalty);
  set(GUFO_CHAT_SET_REPEAT_LAST_N, options.repeat_last_n,
      &output->repeat_last_n);
  set(GUFO_CHAT_SET_FREQUENCY_PENALTY, options.frequency_penalty,
      &output->frequency_penalty);
  set(GUFO_CHAT_SET_PRESENCE_PENALTY, options.presence_penalty,
      &output->presence_penalty);

  try {
    output->Validate();
  } catch (const std::invalid_argument& exception) {
    return SamplingRequestError{
        .message = exception.what(),
        .code = "invalid_sampling",
    };
  }
  // The request's own values are in range; the server's defaults may not be.
  if (output->temperature > 2.0F) {
    return SamplingRequestError{
        .message = "'temperature' must be between 0 and 2",
        .code = "invalid_temperature",
    };
  }
  for (const auto& [field, value] :
       {std::pair{"frequency_penalty", output->frequency_penalty},
        std::pair{"presence_penalty", output->presence_penalty}}) {
    if (value < -2.0F || value > 2.0F) {
      return SamplingRequestError{
          .message = "'" + std::string(field) + "' must be between -2 and 2",
          .code = detail::SamplingErrorCode(field),
      };
    }
  }
  return std::nullopt;
}

std::optional<SamplingRequestError> ParseSamplingConfig(
    const json::Value& body, const sampling::SamplingConfig& defaults,
    sampling::SamplingConfig* output) {
  if (output == nullptr) {
    return SamplingRequestError{
        .message = "sampling output must not be null",
        .code = "invalid_sampling",
    };
  }
  const auto members = MembersOf(body);
  GufoChatSampling options{};
  Reason reason;
  if (auto error =
          Finish(gufo_chat_read_sampling(members.data(), members.size(),
                                         &options, &reason, Keep),
                 reason))
    return error;
  *output = defaults;
  return ApplySampling(options, output);
}

}  // namespace gufo::server
