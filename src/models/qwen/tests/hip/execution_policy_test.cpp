// Graph identity must separate production execution from operator references.
#include "src/families/qwen/hip_common/execution_policy.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>

#include "src/models/qwen/runner.hpp"

namespace {

void Require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

gufo::mem::SessionFit::Kind MainFitKind(std::size_t sessions,
                                        std::size_t session_bytes,
                                        std::size_t demand_bytes,
                                        std::size_t capacity) {
  using Kind = gufo::mem::SessionFit::Kind;
  if (session_bytes == 0 || sessions == 0)
    return Kind::kFits;
  const std::size_t full = capacity / session_bytes;
  if (sessions <= full)
    return Kind::kFits;
  demand_bytes = std::min(demand_bytes, session_bytes);
  const std::size_t fixed = session_bytes - demand_bytes;
  if (demand_bytes == 0 || full == 0 ||
      (fixed != 0 && sessions > capacity / fixed))
    return Kind::kRefused;
  const std::size_t held = full * session_bytes;
  const std::size_t fixed_all = sessions * fixed;
  if (held < fixed_all || held - fixed_all < demand_bytes)
    return Kind::kRefused;
  return Kind::kShared;
}

void TestSelectVerifierRows() {
  using gufo::mem::FitSessions;
  using gufo::mem::SessionFit;
  using gufo::models::qwen::FitVerifierRowWidth;
  using gufo::models::qwen::SelectVerifierRows;
  using gufo::models::qwen::VerifierRowFit;

  constexpr std::size_t kMiB = 1024ULL * 1024ULL;
  constexpr std::size_t kGiB = 1024ULL * kMiB;
  constexpr std::uint32_t kWidest = 64;
  constexpr std::uint32_t kMinRows = 16;
  constexpr std::size_t kBaseState = 10 * kGiB;
  constexpr std::size_t kDemand = 8 * kGiB;
  // Representative per-session replay ring overhead above 16 rows
  // (~30 MiB at 32 rows, ~90 MiB at 64 rows for Qwen 27B).
  const auto extra_replay = [](std::uint32_t rows) -> std::size_t {
    return rows > kMinRows ? std::size_t{rows - kMinRows} * 2 * kMiB : 0;
  };
  const auto fit_at = [&](std::size_t sessions, std::size_t capacity) {
    return SelectVerifierRows(kWidest, kMinRows, [&](std::uint32_t rows) {
      return FitVerifierRowWidth(sessions, kBaseState + extra_replay(rows),
                                 kDemand, capacity);
    });
  };

  // Full fit prefers widest fitting width.
  Require(fit_at(2, 2 * (kBaseState + extra_replay(64))) == 64,
          "full fit at 64 rows should keep 64");
  Require(fit_at(2, 2 * (kBaseState + extra_replay(32))) == 32,
          "full fit at 32 rows should narrow to 32");

  // Shared-pool cliff regression: at 4 sessions, capacity fits 2 full sessions
  // at 32 rows (from_held == true, cap_bytes ~= 12 GiB) but only 1 full session
  // at 64 rows (from_held == false, cap_bytes == 8 GiB). SelectVerifierRows
  // must narrow to 32 rather than keeping 64, and must not over-narrow to 16.
  Require(fit_at(4, 2 * (kBaseState + extra_replay(32)) + kMiB) == 32,
          "SelectVerifierRows must narrow to 32 to preserve from_held pool");

  // When only 16 rows preserves from_held sharing, narrow all the way to 16.
  Require(fit_at(4, 2 * kBaseState + kMiB) == kMinRows,
          "SelectVerifierRows must narrow to 16 when only 16 shares from_held");

  // Preserve main's width whenever 64 rows already shares from_held: 4 sessions
  // (8 GiB demand, 0.5 GiB base fixed) at 25.5 GiB + 1 MiB. At 64 rows
  // full_sessions == 2 already shares ~14.8 GiB from_held; narrowing to 16
  // reaches full_sessions == 3 (23.5 GiB), but main keeps 64.
  const auto preserve_main_shared =
      SelectVerifierRows(kWidest, kMinRows, [&](std::uint32_t rows) {
        const std::size_t base = 8 * kGiB + 512 * kMiB;
        const std::size_t cap = 25 * kGiB + 512 * kMiB + kMiB;
        return FitVerifierRowWidth(4, base + extra_replay(rows), kDemand, cap);
      });
  Require(preserve_main_shared == 64,
          "when widest width already shares from_held, must keep 64 like main");

  // Two sessions with one full-context shared pool across all widths keep 64.
  Require(fit_at(2, 14 * kGiB) == 64,
          "2-session newly admitted shared fit keeps widest 64");

  // Capacity below fixed_all + demand_bytes refuses all widths.
  Require(!fit_at(2, 11 * kGiB).has_value(),
          "insufficient capacity must refuse all widths");

  // Guard edge cases: kRefused -> kShared -> kFits, and termination for
  // min_rows == 0, widest == 0, and widest < min_rows.
  Require(SelectVerifierRows(
              kWidest, kMinRows,
              [](std::uint32_t rows) -> VerifierRowFit {
                if (rows == 64)
                  return {.fit = {.kind = SessionFit::Kind::kRefused}};
                if (rows == 32)
                  return {.fit = {.kind = SessionFit::Kind::kShared,
                                  .full_sessions = 1,
                                  .cap_bytes = kDemand},
                          .from_held = false};
                return {.fit = {.kind = SessionFit::Kind::kFits}};
              }) == 16,
          "kRefused -> kShared -> kFits must return 16");
  Require(
      SelectVerifierRows(
          8, 0,
          [](std::uint32_t rows) -> VerifierRowFit {
            return rows == 1
                       ? VerifierRowFit{.fit = {.kind =
                                                    SessionFit::Kind::kFits}}
                       : VerifierRowFit{
                             .fit = {.kind = SessionFit::Kind::kRefused}};
          }) == 1,
      "min_rows == 0 must reach 1");
  Require(!SelectVerifierRows(
               8, 0,
               [](std::uint32_t) -> VerifierRowFit {
                 return {.fit = {.kind = SessionFit::Kind::kRefused}};
               })
               .has_value(),
          "min_rows == 0 all-refused must terminate cleanly");
  Require(
      !SelectVerifierRows(0, 16,
                          [](std::uint32_t) -> VerifierRowFit {
                            return {.fit = {.kind = SessionFit::Kind::kFits}};
                          })
           .has_value(),
      "widest == 0 must return nullopt");
  Require(
      !SelectVerifierRows(8, 16,
                          [](std::uint32_t) -> VerifierRowFit {
                            return {.fit = {.kind = SessionFit::Kind::kFits}};
                          })
           .has_value(),
      "widest < min_rows must return nullopt");

  // Exhaustive equivalence against main across small-integer geometries.
  for (std::size_t sessions : {1U, 2U, 3U, 4U, 6U}) {
    for (std::size_t demand : {0U, 4U, 8U, 12U}) {
      for (std::size_t fixed : {0U, 1U, 2U, 4U}) {
        const std::size_t base = demand + fixed;
        if (base == 0)
          continue;
        for (std::size_t cap = 0; cap <= sessions * (base + 3) + 4; ++cap) {
          const auto extra = [](std::uint32_t rows) -> std::size_t {
            return rows == 64 ? 3U : rows == 32 ? 1U : 0U;
          };
          std::optional<std::uint32_t> main_fits;
          std::optional<std::uint32_t> main_shared;
          std::optional<std::uint32_t> new_shared;
          for (std::uint32_t rows = 64; rows >= 16; rows /= 2) {
            const std::size_t s = base + extra(rows);
            const auto mk = MainFitKind(sessions, s, demand, cap);
            if (mk == SessionFit::Kind::kFits && !main_fits)
              main_fits = rows;
            if (mk == SessionFit::Kind::kShared && !main_shared)
              main_shared = rows;
            const auto nf = FitSessions(sessions, s, demand, cap);
            if (nf.kind == SessionFit::Kind::kShared && !new_shared)
              new_shared = rows;
          }
          const auto actual = SelectVerifierRows(64, 16, [&](std::uint32_t r) {
            return FitVerifierRowWidth(sessions, base + extra(r), demand, cap);
          });
          if (main_fits) {
            Require(actual == main_fits, "exhaustive: must match main kFits");
          } else if (main_shared) {
            Require(actual == main_shared,
                    "exhaustive: must match main kShared");
          } else if (new_shared) {
            Require(actual == new_shared,
                    "exhaustive: must pick widest newly admitted width");
          } else {
            Require(!actual.has_value(),
                    "exhaustive: all-refused must return nullopt");
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  using namespace gufo::hip;
  const auto production = QwenExecutionPolicy::Production();
  assert(production.UsesFp16AttentionKv());
  assert(!production.UsesBf16RecurrentState());
  assert(QwenRecurrentStateElementBytes(QwenRecurrentStateStorage::kFp32) ==
         sizeof(float));
  assert(QwenRecurrentStateElementBytes(QwenRecurrentStateStorage::kBf16) ==
         sizeof(std::uint16_t));

  auto fp32_kv = production;
  fp32_kv.kv_cache_storage = QwenKvCacheStorage::kFp32;
  auto bf16_recurrent = production;
  bf16_recurrent.recurrent_state_storage = QwenRecurrentStateStorage::kBf16;
  auto separate_qk_norm = production;
  separate_qk_norm.fuse_qk_norm_rope_kv = false;
  assert(fp32_kv.Fingerprint() != production.Fingerprint());
  assert(bf16_recurrent.Fingerprint() != production.Fingerprint());
  assert(separate_qk_norm.Fingerprint() != production.Fingerprint());

  const auto decode = ResolveQwenLayerRouteWithReasons(
      production, QwenExecutionMode::kDecode, true);
  const auto prefill = ResolveQwenLayerRouteWithReasons(
      production, QwenExecutionMode::kPrefill, true);
  const auto ssm = ResolveQwenLayerRouteWithReasons(
      production, QwenExecutionMode::kDecode, false);
  assert(decode.plan.fuse_qk_norm_rope_kv);
  assert(prefill.plan.fuse_qk_norm_rope_kv);
  assert(!ssm.plan.fuse_qk_norm_rope_kv);
  assert(decode.rejected == QwenRouteRejection::kNone);
  assert(HasQwenRouteRejection(
      ssm.rejected, QwenRouteRejection::kQkNormRopeKvRequiresAttention));
  assert(decode.plan.Fingerprint() != prefill.plan.Fingerprint());
  assert(decode.plan.Fingerprint() != ssm.plan.Fingerprint());

  const auto rejections = ResolveQwenGraphRejections(false, true, false);
  assert(HasQwenGraphRejection(rejections,
                               QwenGraphRejection::kLogitsNotRequested));
  assert(HasQwenGraphRejection(rejections,
                               QwenGraphRejection::kSplitKAttentionRequired));
  assert(HasQwenGraphRejection(rejections, QwenGraphRejection::kGraphDisabled));
  assert(ResolveQwenGraphRejections(true, false, true) ==
         QwenGraphRejection::kNone);

  const auto seed = BeginQwenGraphWorkloadIdentity();
  const auto first =
      ExtendQwenGraphWorkloadIdentity(seed, decode.plan.Fingerprint());
  assert(first ==
         ExtendQwenGraphWorkloadIdentity(seed, decode.plan.Fingerprint()));
  assert(first !=
         ExtendQwenGraphWorkloadIdentity(seed, prefill.plan.Fingerprint()));
  TestSelectVerifierRows();
  std::cout << "Qwen graph identity and reference policy checks passed.\n";
}
