// Compares one shared prefill pass (Session::PrefillBatch) against prefilling
// the same chunks one at a time through Session::Sync.
//
// prefill_batch_probe --model FIRST_SHARD.gguf [--chunks K] [--tokens N]
//                     [--context C]
//
// Every chunk starts from its own session. The serial reference fills the
// chunk with Sync; the batched side fills each chunk's prefix with Sync, then
// runs one PrefillBatch over all chunks, as the scheduler would.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include QWEN4EXP_PROBE_MODEL_OPS
#include QWEN4EXP_PROBE_MODEL_TRAITS

namespace q = gufo::models::qwen4exp;

namespace {

struct Args {
  std::string model;
  std::string prompt;
  int chunks = 4;
  int tokens = 256;
  std::uint32_t context = 4096;
};

bool Parse(int argc, char** argv, Args* args) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", argv[i]);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      args->model = next();
    } else if (arg == "--prompt") {
      args->prompt = next();
    } else if (arg == "--chunks") {
      args->chunks = std::atoi(std::string(next()).c_str());
    } else if (arg == "--tokens") {
      args->tokens = std::atoi(std::string(next()).c_str());
    } else if (arg == "--context") {
      args->context =
          static_cast<std::uint32_t>(std::atoi(std::string(next()).c_str()));
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return false;
    }
  }
  if (args->model.empty() || args->chunks < 1 || args->chunks > 8 ||
      args->tokens < 16 * args->chunks) {
    std::fprintf(stderr,
                 "--model, --chunks 1..8 and 16 tokens per chunk are needed\n");
    return false;
  }
  return true;
}

std::string DefaultPrompt() {
  std::string text;
  for (int i = 0; i < 40; ++i)
    text += "The quick brown fox jumps over the lazy dog near the river bank. ";
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!Parse(argc, argv, &args))
    return 2;
  std::string error;
  q::ModelOptions options;
  options.max_context = args.context;
  options.traits = &QWEN4EXP_PROBE_MODEL_NS::Traits();
  options.ops = &QWEN4EXP_PROBE_MODEL_NS::rocm::Ops();
  auto model = q::Model::Load(args.model, options, &error);
  if (!model) {
    std::fprintf(stderr, "model load failed: %s\n", error.c_str());
    return 1;
  }
  auto ids =
      model->Tokenize(args.prompt.empty() ? DefaultPrompt() : args.prompt);
  if (static_cast<int>(ids.size()) > args.tokens)
    ids.resize(static_cast<std::size_t>(args.tokens));
  if (static_cast<int>(ids.size()) < 16 * args.chunks) {
    std::fprintf(stderr, "--tokens must cover every chunk\n");
    return 2;
  }
  std::vector<std::size_t> bounds{0};
  for (int k = 1; k <= args.chunks; ++k)
    bounds.push_back(ids.size() * static_cast<std::size_t>(k) / args.chunks);
  const auto vocab = static_cast<std::size_t>(model->VocabSize());
  const auto make_session = [&]() {
    return model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                args.context, &error);
  };

  // Serial reference: each chunk fills its own session in one Sync.
  std::vector<std::vector<float>> want(static_cast<std::size_t>(args.chunks),
                                       std::vector<float>(vocab));
  for (int k = 0; k < args.chunks; ++k) {
    auto session = make_session();
    if (!session) {
      std::fprintf(stderr, "session failed: %s\n", error.c_str());
      return 1;
    }
    if (!session->Sync(std::span<const std::int32_t>(ids.data(), bounds[k + 1]),
                       &error)) {
      std::fprintf(stderr, "serial prefill failed: %s\n", error.c_str());
      return 1;
    }
    const auto logits = session->Logits();
    if (logits.size() != vocab) {
      std::fprintf(stderr, "serial session has no logits\n");
      return 1;
    }
    std::copy(logits.begin(), logits.end(), want[k].begin());
  }

  // Batched: prefix each session through Sync, then one shared pass.
  std::vector<std::unique_ptr<q::Session>> sessions;
  std::vector<std::vector<float>> got(static_cast<std::size_t>(args.chunks),
                                      std::vector<float>(vocab));
  std::vector<q::Session::PrefillShare> shares;
  for (int k = 0; k < args.chunks; ++k) {
    auto session = make_session();
    if (!session) {
      std::fprintf(stderr, "session failed: %s\n", error.c_str());
      return 1;
    }
    if (bounds[k] != 0 &&
        !session->Sync(std::span<const std::int32_t>(ids.data(), bounds[k]),
                       &error)) {
      std::fprintf(stderr, "prefix prefill failed: %s\n", error.c_str());
      return 1;
    }
    sessions.push_back(std::move(session));
    shares.push_back({.session = sessions.back().get(),
                      .pending = std::span<const std::int32_t>(
                          ids.data() + bounds[k], bounds[k + 1] - bounds[k]),
                      .after = {},
                      .logits = got[k].data()});
  }
  if (!q::Session::PrefillBatch(shares, &error)) {
    std::fprintf(stderr, "shared prefill failed: %s\n", error.c_str());
    return 1;
  }

  int failures = 0;
  for (int k = 0; k < args.chunks; ++k) {
    const std::size_t rows = bounds[k + 1] - bounds[k];
    if (shares[k].consumed != rows) {
      std::fprintf(stderr, "chunk %d took %zu of %zu rows\n", k,
                   shares[k].consumed, rows);
      ++failures;
    }
    double sum = 0.0;
    double worst = 0.0;
    double norm = 0.0;
    double dot = 0.0;
    std::size_t amax_want = 0;
    std::size_t amax_got = 0;
    for (std::size_t v = 0; v < vocab; ++v) {
      const double a = want[k][v];
      const double b = got[k][v];
      const double d = a - b;
      sum += d * d;
      worst = std::max(worst, std::fabs(d));
      norm += a * a;
      dot += a * b;
      if (want[k][v] > want[k][amax_want])
        amax_want = v;
      if (got[k][v] > got[k][amax_got])
        amax_got = v;
    }
    const auto rmse = std::sqrt(sum / static_cast<double>(vocab));
    const auto cosine = dot / std::sqrt(norm * (norm + sum));
    std::printf(
        "chunk %d tokens=%zu rmse=%.6f max=%.4f cosine=%.6f argmax=%zu/%zu "
        "%s\n",
        k, rows, rmse, worst, cosine, amax_want, amax_got,
        amax_want == amax_got && rmse <= 1e-3 ? "ok" : "MISMATCH");
    if (amax_want != amax_got || rmse > 1e-3)
      ++failures;
  }
  return failures == 0 ? 0 : 1;
}
