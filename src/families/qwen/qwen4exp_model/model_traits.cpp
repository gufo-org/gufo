#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4exp {

bool ModelTraits::AcceptsConfig(const Config& config,
                                std::string* error) const {
  if (config.MatchGeometry() == geometry()) {
    return true;
  }
  if (error != nullptr) {
    *error = "unsupported " + std::string(display_name()) + " kernel geometry";
  }
  return false;
}

bool ModelTraits::AcceptsWeights(const ModelWeights&, const MtpWeights*,
                                 std::string*) const {
  return true;
}

}  // namespace gufo::models::qwen4exp
