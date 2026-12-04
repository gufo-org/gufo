#include "src/models/qwen4_35b_a3b/traits.hpp"

#include <string_view>

namespace gufo::models::qwen4_35b_a3b {
namespace {

class Qwen4Traits final : public qwen4exp::ModelTraits {
public:
  [[nodiscard]] const qwen4exp::Geometry& geometry() const noexcept override {
    return qwen4exp::kQwen4_35B_A3BGeometry;
  }
  [[nodiscard]] std::string_view display_name() const noexcept override {
    return "Qwen4-35B-A3B";
  }
  /// Its own tag rather than Flash-Next's, which this engine shipped with.
  [[nodiscard]] std::string_view state_abi() const noexcept override {
    return "qwen4-35b-a3b-rocm-session-v1";
  }
  [[nodiscard]] tokenization::QwenChatDialect chat_dialect()
      const noexcept override {
    return tokenization::QwenChatDialect::kQwen4;
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const Qwen4Traits traits;
  return traits;
}

}  // namespace gufo::models::qwen4_35b_a3b
