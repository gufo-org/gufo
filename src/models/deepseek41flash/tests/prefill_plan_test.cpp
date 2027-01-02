// Where prompt passes end (ds41_prefill_pass_end). A pass of fewer than 16 rows
// in any layer rounds otherwise than a longer one, so a prompt read in such a
// pass only beside other requests got another reply there
// (gufo-org/gufo#2723). Whatever ends the passes, each one must have at least
// 16 rows, in the encoder layers and among the replayed rows of the decoder
// layers.

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "runtime/model.h"

namespace {

int failures = 0;

// Reads [0, prompt) with a cache boundary at `boundary`, each pass of at most
// `width` rows after a first one of at most `first`.
void Check(std::uint64_t prompt, std::uint64_t boundary, std::uint64_t first,
           std::uint64_t width) {
  const std::uint64_t replay =
      prompt > DS41_DECODER_REPLAY_ROWS ? prompt - DS41_DECODER_REPLAY_ROWS : 0;
  std::uint64_t at = 0, passes = 0;
  const auto fail = [&](const char* what) {
    std::fprintf(stderr,
                 "%s: prompt %llu, boundary %llu, first %llu, width %llu, "
                 "position %llu\n",
                 what, (unsigned long long)prompt, (unsigned long long)boundary,
                 (unsigned long long)first, (unsigned long long)width,
                 (unsigned long long)at);
    ++failures;
  };
  while (at < boundary) {
    const std::uint64_t reach = at + (at == 0 ? first : width);
    const std::uint64_t end =
        ds41_prefill_pass_end(at, reach, boundary, prompt);
    if (end <= at || end > std::min(reach, boundary))
      return fail("the pass is empty or too long");
    if (end != boundary || at != 0) {
      if (end - at < DS41_MIN_PASS_ROWS)
        return fail("the pass is short");
      if (end != boundary && end > replay)
        return fail("the pass divides the replayed rows");
      if (end != boundary && end != reach && end % 2 != 0)
        return fail("the cache cannot capture the pass's end inside a pass");
    }
    at = end;
    ++passes;
  }
  const std::uint64_t least =
      boundary <= first ? 1 : 1 + (boundary - first + width - 1) / width;
  if (passes > least)
    fail("the prompt takes more passes");
}

}  // namespace

int main() {
  // The server stops three tokens before a prompt's end, at the boundary it
  // caches, or reads the prompt whole. Other requests end passes at 512 rows.
  for (const std::uint64_t width : {512u, 2048u, 4096u})
    for (const std::uint64_t first : {512u, 2048u, 4096u})
      for (std::uint64_t prompt = 4; prompt < 9000; ++prompt)
        for (const std::uint64_t boundary : {prompt - 3, prompt})
          Check(prompt, boundary, first, width);

  // The lengths of the report: 4,096 + 15 rows before the boundary, and 2,048 +
  // 3.
  if (ds41_prefill_pass_end(2048, 4096, 4111, 4114) != 3974 ||
      ds41_prefill_pass_end(0, 2048, 2051, 2054) != 1914 ||
      ds41_prefill_pass_end(3974, 6022, 4111, 4114) != 4111 ||
      // A grid point of the cache among the replayed rows: the pass ends before
      // them, and the adapter plans the same end (PlanPrefill).
      ds41_prefill_pass_end(6144, 8192, 8325, 8328) != 8188 ||
      ds41_prefill_pass_end(6144, 8192, 8326, 8329) != 8188) {
    std::fprintf(stderr, "a reported length has another split\n");
    ++failures;
  }
  // Nothing moves a pass that leaves enough rows, or a boundary far from the
  // prompt's end by more than the rows it lacks.
  if (ds41_prefill_pass_end(0, 2048, 4000, 4003) != 2048 ||
      ds41_prefill_pass_end(0, 2048, 2053, 9000) != 2036 ||
      ds41_prefill_pass_end(0, 2048, 2064, 0) != 2048 ||
      ds41_prefill_pass_end(0, 2048, 2063, 0) != 2046) {
    std::fprintf(stderr, "a pass moved too far\n");
    ++failures;
  }
  // A budget too small for the rule still moves on.
  if (ds41_prefill_pass_end(0, 8, 100, 100) != 8 ||
      ds41_prefill_pass_end(20, 60, 100, 100) != 60) {
    std::fprintf(stderr, "a small budget does not advance\n");
    ++failures;
  }
  if (failures == 0)
    std::puts("prefill plan: ok");
  return failures == 0 ? 0 : 1;
}
