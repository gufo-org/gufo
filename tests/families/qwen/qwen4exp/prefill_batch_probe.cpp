// Compares one shared prefill pass (Session::PrefillBatch) against prefilling
// the same chunks one at a time through Session::Sync.
//
// prefill_batch_probe --model FIRST_SHARD.gguf [--chunks K] [--tokens N]
//                     [--context C] [--mtp MTP.gguf]
//
// Every chunk starts from its own session. The serial reference fills the
// chunk with Sync; the batched side fills each chunk's prefix with Sync, then
// runs one PrefillBatch over all chunks, as the scheduler would.
//
// With --mtp, sessions are speculative and three sides decode the same steps
// greedily after their prefill: one Sync of the whole chunk, the same chunk
// fed as a Sync extension after its prefix, and the shared pass. The draft
// block's rows depend on the row count its own forward ran with, so the
// extension and the shared pass are the pair that must match: same prefix,
// same pass boundaries.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include QWEN4EXP_PROBE_MODEL_OPS
#include QWEN4EXP_PROBE_MODEL_TRAITS

namespace q = gufo::models::qwen4exp;

namespace {

struct Args {
  std::string model;
  std::string mtp;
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
    } else if (arg == "--mtp") {
      args->mtp = next();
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

struct DraftDelta {
  std::uint64_t cycles{0};
  std::uint64_t drafted{0};
  std::uint64_t accepted{0};
};

// Greedy decoding after the prefill: identical text and identical draft cycle
// counts mean the draft block ended the pass where the serial pass left it.
bool RunDecode(q::Session* session, std::span<const std::int32_t> history,
               std::vector<std::int32_t>* out, DraftDelta* delta,
               std::string* error) {
  std::vector<gufo::sampling::TokenId> prompt(history.begin(), history.end());
  gufo::sampling::SamplerState sampler(gufo::sampling::SamplingConfig{},
                                       prompt);
  const auto before = session->Statistics();
  q::Session::DecodeResult decoded;
  for (int step = 0; step < 2; ++step) {
    if (!session->DecodeStep(8, sampler, &decoded, error))
      return false;
    out->insert(out->end(), decoded.tokens.begin(), decoded.tokens.end());
    if (decoded.stop)
      break;
  }
  const auto after = session->Statistics();
  *delta = {after.cycles - before.cycles, after.drafted - before.drafted,
            after.accepted - before.accepted};
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!Parse(argc, argv, &args))
    return 2;
  std::string error;
  q::ModelOptions options;
  options.max_context = args.context;
  options.mtp_model_path = args.mtp;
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
  const auto mode = args.mtp.empty() ? gufo::core::SessionMode::kAutoregressive
                                     : gufo::core::SessionMode::kSpeculative;
  const auto make_session = [&]() {
    return model->CreateSession(mode, args.context, &error);
  };

  // Serial reference: each chunk fills its own session in one Sync.
  std::vector<std::unique_ptr<q::Session>> reference;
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
    reference.push_back(std::move(session));
  }

  // The same chunks fed as an extension after their prefix, one at a time.
  std::vector<std::unique_ptr<q::Session>> with_prefix;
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
    if (!session->Sync(std::span<const std::int32_t>(ids.data(), bounds[k + 1]),
                       &error)) {
      std::fprintf(stderr, "extension prefill failed: %s\n", error.c_str());
      return 1;
    }
    with_prefix.push_back(std::move(session));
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

  if (!args.mtp.empty()) {
    for (int k = 0; k < args.chunks; ++k) {
      const auto history =
          std::span<const std::int32_t>(ids.data(), bounds[k + 1]);
      std::vector<std::int32_t> whole_tokens;
      std::vector<std::int32_t> split_tokens;
      std::vector<std::int32_t> got_tokens;
      DraftDelta whole_delta;
      DraftDelta split_delta;
      DraftDelta got_delta;
      if (!RunDecode(reference[k].get(), history, &whole_tokens, &whole_delta,
                     &error) ||
          !RunDecode(with_prefix[k].get(), history, &split_tokens, &split_delta,
                     &error) ||
          !RunDecode(sessions[k].get(), history, &got_tokens, &got_delta,
                     &error)) {
        std::fprintf(stderr, "decode failed: %s\n", error.c_str());
        return 1;
      }
      // The extension and the shared pass differ only in who ran the rows:
      // their draft cycles must be identical. The one-shot pass may differ
      // by a draft or two, because its draft rows ran at another width.
      const bool same = split_tokens == got_tokens &&
                        split_delta.cycles == got_delta.cycles &&
                        split_delta.drafted == got_delta.drafted &&
                        split_delta.accepted == got_delta.accepted;
      std::printf(
          "chunk %d decode=%zu/%zu/%zu cycles=%llu/%llu/%llu "
          "drafted=%llu/%llu/%llu accepted=%llu/%llu/%llu %s\n",
          k, whole_tokens.size(), split_tokens.size(), got_tokens.size(),
          static_cast<unsigned long long>(whole_delta.cycles),
          static_cast<unsigned long long>(split_delta.cycles),
          static_cast<unsigned long long>(got_delta.cycles),
          static_cast<unsigned long long>(whole_delta.drafted),
          static_cast<unsigned long long>(split_delta.drafted),
          static_cast<unsigned long long>(got_delta.drafted),
          static_cast<unsigned long long>(whole_delta.accepted),
          static_cast<unsigned long long>(split_delta.accepted),
          static_cast<unsigned long long>(got_delta.accepted),
          same ? "ok" : "MISMATCH");
      if (!same)
        ++failures;
    }
  }
  return failures == 0 ? 0 : 1;
}
