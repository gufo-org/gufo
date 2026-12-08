#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"

namespace qfn = gufo::models::qwen4exp;

static_assert(qfn::DecodeConcurrencyForSessions(0) == 1);
static_assert(qfn::DecodeConcurrencyForSessions(1) == 1);
static_assert(qfn::DecodeConcurrencyForSessions(2) == 2);
static_assert(qfn::DecodeConcurrencyForSessions(4) == 4);
static_assert(qfn::DecodeConcurrencyForSessions(8) == 8);
static_assert(qfn::DecodeConcurrencyForSessions(9) == 8);
static_assert(qfn::DecodeConcurrencyForSessions(
                  std::numeric_limits<std::size_t>::max()) == 8);

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::optional<qfn::ModelOptions> Parse(
    gufo::ext::ParsedOptions options,
    const qfn::ModelOptionDefaults& defaults = {}) {
  std::string error;
  auto parsed = qfn::ParseModelOptions(options, defaults, &error);
  (void)error;
  return parsed;
}

void CheckRejected(const char* name, gufo::ext::OptionValue value) {
  gufo::ext::ParsedOptions options;
  options.emplace(name, std::move(value));
  Require(!Parse(std::move(options)).has_value(),
          "parser accepted an invalid option");
}

void CheckTypedValidation() {
  std::string error;
  qfn::ModelOptions options;
  Require(qfn::ValidateModelOptions(options, &error),
          "default typed options were rejected");
  options.mtp_model_path = "mtp.gguf";
  options.dflash_model_path = "dflash.gguf";
  Require(!qfn::ValidateModelOptions(options, &error),
          "typed MTP + DFlash2 options were accepted");
  options = {};
  options.reserved_sessions = 0;
  Require(!qfn::ValidateModelOptions(options, &error),
          "zero reserved sessions were accepted");
}

void CheckAccepted() {
  gufo::ext::ParsedOptions options;
  options.emplace("--memory-budget-gb", 36.0);
  options.emplace("--cache-router-bonus", 0.75);
  options.emplace("--cache-router-bonus-core", std::int64_t{2});
  options.emplace("--cache-router-bonus-skip-layers", std::int64_t{1});
  options.emplace("--shadow-prefetch-streak", std::int64_t{3});
  options.emplace("--shadow-prefetch-max-rank", std::int64_t{2});
  options.emplace("--prefetch-layers-ahead", std::int64_t{4});
  options.emplace("--ple-shelf-mib", std::int64_t{0});
  options.emplace("--mtp-verify-acceptance-floor", 0.5);
  const auto parsed = Parse(std::move(options));
  Require(parsed.has_value(), "parser rejected valid options");
  Require(parsed->memory_budget_gb == 36.0, "memory budget did not survive");
  Require(parsed->cache_router_bonus == 0.75F,
          "cache router bonus did not survive");
  Require(parsed->cache_router_bonus_core == 2 &&
              parsed->cache_router_bonus_skip_layers == 1,
          "router bonus partition did not survive");
  Require(parsed->shadow_prefetch_streak == 3 &&
              parsed->shadow_prefetch_max_rank == 2,
          "shadow prefetch settings did not survive");
  Require(parsed->prefetch_layers_ahead == 4,
          "prefetch horizon did not survive");
  Require(parsed->ple_shelf_bytes == 0, "zero PLE shelf was not preserved");
  Require(parsed->mtp_verify_acceptance_floor == 0.5F,
          "acceptance floor did not survive");
}

}  // namespace

int main() {
  try {
    CheckTypedValidation();
    CheckAccepted();
    CheckRejected("--memory-budget-gb", -1.0);
    CheckRejected("--memory-budget-gb",
                  std::numeric_limits<double>::infinity());
    CheckRejected("--memory-budget-gb",
                  std::numeric_limits<double>::quiet_NaN());
    CheckRejected("--cache-router-bonus",
                  std::numeric_limits<double>::infinity());
    CheckRejected("--cache-router-bonus",
                  std::numeric_limits<double>::quiet_NaN());
    CheckRejected("--cache-router-bonus-core", std::int64_t{-1});
    CheckRejected("--cache-router-bonus-core",
                  std::int64_t{std::numeric_limits<std::int64_t>::max()});
    CheckRejected("--cache-router-bonus-skip-layers", std::int64_t{-1});
    CheckRejected("--shadow-prefetch-streak", std::int64_t{33});
    CheckRejected("--shadow-prefetch-max-rank", std::int64_t{32});
    CheckRejected("--prefetch-layers-ahead", std::int64_t{0});
    CheckRejected("--prefetch-layers-ahead", std::int64_t{65});
    CheckRejected("--ple-shelf-mib", std::int64_t{-1});
    CheckRejected("--ple-shelf-mib",
                  std::int64_t{std::numeric_limits<std::int64_t>::max()});
    CheckRejected("--mtp-verify-acceptance-floor", 2.0);
    CheckRejected("--cache-policy", std::string{"random"});
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "qwen4exp_runner_options_test: %s\n", error.what());
    return 1;
  }
}
