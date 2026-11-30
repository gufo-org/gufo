#include "src/cli/bench/bench.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/bench_yarn.hpp"
#include "tests/support/cli_command_line.hpp"

namespace {

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::abort();
  }
}

void TestDefaultOptions() {
  const std::array<const char*, 0> args{};
  const auto options = gufo::test::ParseBenchOptions(args);
  Expect(options.has_value(), "default options parse");
  Expect(options->model_path.empty(), "no implicit model path");
  Expect(options->n_prompts == std::vector<std::size_t>{2048},
         "default prefill is 2048 tokens");
  Expect(options->n_depths == std::vector<std::size_t>{0},
         "default depth is zero");
  Expect(options->repetitions == 1, "default is one repetition");
  Expect(options->draft_tokens == 7, "default draft ceiling is seven");
  Expect(options->min_draft_tokens == 1, "default minimum draft is one");
  Expect(options->sampling.temperature == 0.0F && options->sampling.seed == 0,
         "benchmark sampling defaults remain greedy");
}

void TestDs4SamplingOptions() {
  const std::array<const char*, 4> args = {"--temperature", "0.6", "--seed",
                                           "7"};
  const auto options = gufo::test::ParseBenchOptions(args);
  Expect(options && options->sampling.temperature == 0.6F &&
             options->sampling.seed == 7,
         "DS4 benchmark retains temperature and seed");
  for (const char* value : {"-1", "nan", "inf"}) {
    const std::array<const char*, 2> invalid = {"--temperature", value};
    Expect(!gufo::test::ParseBenchOptions(invalid),
           "invalid benchmark temperature is rejected");
  }
  const std::array<const char*, 2> invalid_seed = {"--seed", "-1"};
  Expect(!gufo::test::ParseBenchOptions(invalid_seed),
         "negative benchmark seed is rejected");
}

void TestFlashMtpSamplingOptions() {
  const char* args[] = {"--speculative",
                        "mtp",
                        "--mtp-model",
                        "mtp.gguf",
                        "--draft-tokens",
                        "3",
                        "--temperature",
                        "0.8",
                        "--seed",
                        "73",
                        "--top-k",
                        "40",
                        "--top-p",
                        "0.9",
                        "--min-p",
                        "0.01",
                        "--min-keep",
                        "2",
                        "--repeat-penalty",
                        "1.1",
                        "--repeat-last-n",
                        "16",
                        "--frequency-penalty",
                        "0.2",
                        "--presence-penalty",
                        "0.1"};
  const auto options = gufo::test::ParseBenchOptions(args);
  Expect(options.has_value(), "Flash MTP sampling options parse");
  const auto& s = options->sampling;
  Expect(options->draft_tokens == 3 && s.temperature == 0.8F && s.seed == 73 &&
             s.top_k == 40 && s.top_p == 0.9F && s.min_p == 0.01F &&
             s.min_keep == 2 && s.repeat_penalty == 1.1F &&
             s.repeat_last_n == 16 && s.frequency_penalty == 0.2F &&
             s.presence_penalty == 0.1F,
         "Flash MTP benchmark retains every sampling control");
}

// The selected provider decides whether a backend needs its draft model, as
// for prompt and chat; an unknown backend is rejected.
void TestMissingDraftModel() {
  for (const auto* backend : {"mtp", "dflash2", "dspark", "off"}) {
    std::string error;
    const std::array<const char*, 2> args = {"--speculative", backend};
    Expect(gufo::test::ParseBenchOptions(args, &error).has_value(),
           "a speculative backend parses without its draft model");
  }
  std::string error;
  const std::array<const char*, 2> unknown = {"--speculative", "eagle"};
  Expect(!gufo::test::ParseBenchOptions(unknown, &error).has_value(),
         "an unknown speculative backend is rejected");
}

void TestDepthOptions() {
  const std::array<const char*, 8> args = {
      "--n-prompt",    "2048",      "--n-gen",
      "128",           "--n-depth", "4096,8192,12288,16384",
      "--repetitions", "1"};
  const auto options = gufo::test::ParseBenchOptions(args);
  Expect(options.has_value(), "depth options parse");
  Expect(options->n_prompts == std::vector<std::size_t>{2048},
         "prompt length parsed");
  Expect(options->n_gens == std::vector<std::size_t>{128},
         "generation length parsed");
  Expect(
      options->n_depths == std::vector<std::size_t>{4096, 8192, 12288, 16384},
      "depth list parsed");
  Expect(options->repetitions == 1, "repetition count parsed");
}

void TestInvalidDepth() {
  std::string error;
  const std::array<const char*, 2> args = {"--n-depth", "invalid"};
  Expect(!gufo::test::ParseBenchOptions(args, &error).has_value(),
         "invalid depth rejected");
  Expect(!error.empty(), "invalid depth reports an error");

  const std::array<const char*, 6> ignored = {
      "--draft-tokens", "3", "--min-draft-tokens", "4", "--draft-policy", "x"};
  Expect(gufo::test::ParseBenchOptions(ignored, &error).has_value(),
         "deprecated draft flags are accepted and ignored");
}

void TestInvalidWorkload() {
  for (const char* option : {"-p", "-n", "-d"}) {
    for (const char* count : {"32x", "32,bad", "32,", ",32", "-1"}) {
      const char* args[] = {option, count};
      Expect(!gufo::test::ParseBenchOptions(args),
             "malformed workload is rejected");
    }
  }
  const char* no_runs[] = {"-r", "0"};
  Expect(!gufo::test::ParseBenchOptions(no_runs),
         "zero repetitions are rejected");
  const char* empty[] = {"-p", "0", "-n", "0"};
  Expect(!gufo::test::ParseBenchOptions(empty), "empty benchmark is rejected");
  const char* decode[] = {"-p", "0", "-n", "64"};
  const auto options = gufo::test::ParseBenchOptions(decode);
  Expect(options && options->n_prompts.empty() && options->n_gens.size() == 1,
         "zero still disables an individual workload");
}

// Flash-Next bench follows serve's --enable-yarn rule on the context it
// reserves (depth + prompt or generation + 1) instead of enabling YaRN
// silently.
void TestFlashNextYarnRule() {
  using gufo::models::qwen4exp::Qwen4expBenchContext;
  using gufo::models::qwen4exp::ResolveQwen4expBenchYarn;

  const std::array<const char*, 0> none{};
  auto defaults = gufo::test::ParseBenchOptions(none);
  Expect(defaults && !defaults->enable_yarn, "YaRN is off by default");
  Expect(Qwen4expBenchContext(*defaults) == 4096,
         "default workload reserves the 4096-token floor");

  const std::array<const char*, 7> within = {
      "--n-depth", "260000", "--n-prompt",   "2047",
      "--n-gen",   "128",    "--enable-yarn"};
  auto options = gufo::test::ParseBenchOptions(within);
  Expect(options && options->enable_yarn, "--enable-yarn parses");
  Expect(Qwen4expBenchContext(*options) == 262048,
         "depth + prompt + 1 sizes the benchmark context");
  std::optional<gufo::models::qwen4exp::RopeScaling> scaling;
  std::string error;
  Expect(!ResolveQwen4expBenchYarn(*options, 262144, &scaling, &error) &&
             error ==
                 "--enable-yarn has no effect: context 262048 is within "
                 "the native 262144 tokens",
         "--enable-yarn is rejected when the benchmark fits natively");
  options->enable_yarn = false;
  error.clear();
  Expect(ResolveQwen4expBenchYarn(*options, 262144, &scaling, &error) &&
             !scaling.has_value(),
         "a benchmark within the native context leaves YaRN off");

  const std::array<const char*, 6> beyond = {
      "--n-depth", "260000", "--n-prompt", "4096", "--n-gen", "0"};
  options = gufo::test::ParseBenchOptions(beyond);
  Expect(options && Qwen4expBenchContext(*options) == 264097,
         "a deep benchmark reserves past the native context");
  Expect(!ResolveQwen4expBenchYarn(*options, 262144, &scaling, &error) &&
             error ==
                 "context above the native 262144 tokens needs YaRN, which "
                 "scales each session that grows past it; pass --enable-yarn "
                 "(requested 264097)",
         "a benchmark past the native context requires --enable-yarn");
  options->enable_yarn = true;
  Expect(ResolveQwen4expBenchYarn(*options, 262144, &scaling, &error) &&
             scaling && scaling->original_context == 262144 &&
             gufo::models::qwen4exp::ScaledContextLength(*scaling, 262144) >=
                 264097,
         "--enable-yarn derives a factor covering the benchmark context");

  const std::array<const char*, 6> generation = {
      "--n-depth", "262000", "--n-prompt", "0", "--n-gen", "512"};
  options = gufo::test::ParseBenchOptions(generation);
  Expect(options && Qwen4expBenchContext(*options) == 262513,
         "depth + generation + 1 sizes the benchmark context too");
  Expect(!ResolveQwen4expBenchYarn(*options, 262144, &scaling, &error),
         "depth + generation past the native context requires the flag");
}

}  // namespace

int main() {
  TestDefaultOptions();
  TestDs4SamplingOptions();
  TestFlashMtpSamplingOptions();
  TestMissingDraftModel();
  TestDepthOptions();
  for (const auto* flag : {"--n-depth", "--validate-prefill"}) {
    std::string error;
    Expect(!gufo::test::ParseBenchOptions(
               std::array{"-m", "base", "--lora", "a", flag, "1"}, &error) &&
               error.find(flag) != error.npos,
           "unsupported adapter benchmark names the requested option");
  }
  TestInvalidDepth();
  TestInvalidWorkload();
  TestFlashNextYarnRule();
  std::cout << "All benchmark CLI tests passed.\n";
  return 0;
}
