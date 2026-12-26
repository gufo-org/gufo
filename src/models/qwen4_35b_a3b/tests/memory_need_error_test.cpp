#include "tests/families/qwen/qwen4exp/memory_need_error.hpp"

#include <cstdint>
#include <cstdlib>

#include "src/models/qwen4_35b_a3b/traits.hpp"

int main() {
  namespace need = gufo::testing::memory_need;
  for (const std::uint64_t weights : {24'517'099'648ULL, 26'011'998'156ULL,
                                      40'971'956'608ULL, 42'312'045'516ULL})
    need::Check(gufo::models::qwen4_35b_a3b::Traits(), weights);
  return need::failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
