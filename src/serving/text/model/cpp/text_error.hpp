#ifndef GUFO_SERVER_TEXT_ERROR_HPP_
#define GUFO_SERVER_TEXT_ERROR_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace gufo::server {

enum class TextGenerationErrorCode : std::uint8_t {
  kQueueFull,
  kClientQueueFull,
  kDeadlineExceeded,
  kOutputLimit,
  kOutputBackpressure,
  kSchedulerStopping,
  kToolChoiceUnsatisfied,
  kInsufficientMemory,
  kDeviceLost,
  /// The request can never fit in the shared session state (#715).
  kInsufficientMemoryPermanent,
  /// A running request was stopped to let others continue when the shared
  /// session state ran out (#715).
  kMemoryPressure,
};

/// Client-facing message for a GPU context that can no longer execute work.
inline constexpr const char* kDeviceLostMessage =
    "GPU context lost; restart required";

class TextGenerationError final : public std::runtime_error {
public:
  TextGenerationError(TextGenerationErrorCode code, const std::string& message,
                      std::optional<std::size_t> required_bytes = std::nullopt,
                      std::optional<std::size_t> remaining_bytes = std::nullopt)
      : std::runtime_error(message),
        code_(code),
        required_bytes_(required_bytes),
        remaining_bytes_(remaining_bytes) {}

  [[nodiscard]] TextGenerationErrorCode code() const noexcept { return code_; }
  [[nodiscard]] std::optional<std::size_t> required_bytes() const noexcept {
    return required_bytes_;
  }
  [[nodiscard]] std::optional<std::size_t> remaining_bytes() const noexcept {
    return remaining_bytes_;
  }
  [[nodiscard]] int http_status() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
      case TextGenerationErrorCode::kClientQueueFull:
        return 429;
      case TextGenerationErrorCode::kDeadlineExceeded:
        return 408;
      case TextGenerationErrorCode::kOutputLimit:
      case TextGenerationErrorCode::kOutputBackpressure:
      case TextGenerationErrorCode::kSchedulerStopping:
      case TextGenerationErrorCode::kInsufficientMemory:
      case TextGenerationErrorCode::kDeviceLost:
      case TextGenerationErrorCode::kMemoryPressure:
        return 503;
      case TextGenerationErrorCode::kInsufficientMemoryPermanent:
        return 507;
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return 502;
    }
    return 500;
  }
  [[nodiscard]] const char* stable_code() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
        return "queue_full";
      case TextGenerationErrorCode::kClientQueueFull:
        return "client_queue_full";
      case TextGenerationErrorCode::kDeadlineExceeded:
        return "deadline_exceeded";
      case TextGenerationErrorCode::kOutputLimit:
        return "output_limit";
      case TextGenerationErrorCode::kOutputBackpressure:
        return "output_backpressure";
      case TextGenerationErrorCode::kSchedulerStopping:
        return "scheduler_stopping";
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return "tool_choice_unsatisfied";
      case TextGenerationErrorCode::kInsufficientMemory:
        return "insufficient_memory";
      case TextGenerationErrorCode::kDeviceLost:
        return "device_lost";
      case TextGenerationErrorCode::kInsufficientMemoryPermanent:
        return "insufficient_memory_permanent";
      case TextGenerationErrorCode::kMemoryPressure:
        return "memory_pressure";
    }
    return "generation_error";
  }
  [[nodiscard]] bool retryable() const noexcept {
    return code_ != TextGenerationErrorCode::kOutputLimit &&
           code_ != TextGenerationErrorCode::kToolChoiceUnsatisfied &&
           code_ != TextGenerationErrorCode::kDeviceLost &&
           code_ != TextGenerationErrorCode::kInsufficientMemoryPermanent;
  }

private:
  TextGenerationErrorCode code_;
  std::optional<std::size_t> required_bytes_;
  std::optional<std::size_t> remaining_bytes_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_ERROR_HPP_
