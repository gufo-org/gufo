#ifdef ENGINE_ENABLE_HIP
#include <gufo/ext/families/qwen/models/flash_next/model.hpp>
#endif
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>

int main() {
  const auto& traits = gufo::models::qwen4_35b_a3b::Traits();
#ifdef ENGINE_ENABLE_HIP
  gufo::models::qwen4exp::ModelOptions options;
  options.traits = &traits;
  options.ops = &gufo::models::qwen4_35b_a3b::rocm::Ops();
  if (options.ops == nullptr)
    return 1;
#endif
  return traits.display_name().empty();
}
