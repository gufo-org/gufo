#include "tests/families/qwen/qwen4exp/memory_need_error.hpp"

#include <cstdlib>

#include "src/models/qwen4_35b_a3b/traits.hpp"

int main() {
  namespace need = gufo::testing::memory_need;
  need::Check(gufo::models::qwen4_35b_a3b::Traits(),
              gufo::core::GgmlType::kQ4_K);
  need::Check(gufo::models::qwen4_35b_a3b::Traits(),
              gufo::core::GgmlType::kQ8_0);
  return need::failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
