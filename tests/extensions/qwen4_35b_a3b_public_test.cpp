// Include traits first to check that it is self-contained.
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>

#include <gufo/ext/families/qwen/models/flash_next/model.hpp>

int main() {
  gufo::models::qwen4exp::ModelOptions options;
  options.traits = &gufo::models::qwen4_35b_a3b::Traits();
  options.ops = &gufo::models::qwen4_35b_a3b::rocm::Ops();
  return options.traits == nullptr || options.ops == nullptr;
}
