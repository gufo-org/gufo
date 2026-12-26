#include "tests/families/qwen/qwen4exp/memory_need_error.hpp"

#include <cstdint>
#include <cstdlib>

#include "src/models/qwen38_flash_next/traits.hpp"

int main() {
  namespace need = gufo::testing::memory_need;
  for (const std::uint64_t weights : {82'562'937'472ULL, 85'549'030'056ULL})
    need::Check(gufo::models::qwen38_flash_next::Traits(), weights);
  return need::failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
