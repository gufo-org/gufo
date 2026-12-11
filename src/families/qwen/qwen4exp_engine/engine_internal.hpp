#ifndef GUFO_MODELS_QWEN4EXP_ENGINE_INTERNAL_HPP_
#define GUFO_MODELS_QWEN4EXP_ENGINE_INTERNAL_HPP_

#include <string>
#include <string_view>

namespace gufo::models::qwen4exp {

/// Sets `*error_msg` when the caller gave one.
inline void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_ENGINE_INTERNAL_HPP_
