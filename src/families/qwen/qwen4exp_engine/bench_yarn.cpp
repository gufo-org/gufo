#include "src/families/qwen/qwen4exp_engine/bench_yarn.hpp"

#include <algorithm>
#include <limits>

namespace gufo::models::qwen4exp {

std::size_t Qwen4expBenchContext(const ext::TextBenchOptions& options) {
  const auto max_or_zero = [](const std::vector<std::size_t>& values) {
    return values.empty() ? std::size_t{0}
                          : *std::max_element(values.begin(), values.end());
  };
  const std::size_t max_depth = max_or_zero(options.n_depths);
  return std::max(
      {std::size_t{4096}, max_depth + max_or_zero(options.n_prompts) + 1,
       std::max<std::size_t>(max_depth, 16) + max_or_zero(options.n_gens) + 1,
       options.validate_prefill_tokens + 1});
}

bool ResolveQwen4expBenchYarn(const ext::TextBenchOptions& options,
                              std::uint32_t native,
                              std::optional<RopeScaling>* scaling,
                              std::string* error) {
  const std::size_t context = Qwen4expBenchContext(options);
  if (context > std::numeric_limits<std::uint32_t>::max()) {
    *scaling = std::nullopt;
    if (error != nullptr)
      *error = "benchmark workload exceeds the context range";
    return false;
  }
  return ResolveRopeScaling(static_cast<std::uint32_t>(context), native,
                            options.enable_yarn, scaling, error);
}

}  // namespace gufo::models::qwen4exp
