// TP=2 probe: runs one prompt through the engine on two ranks, or on one host
// for the reference, and compares what a model call returns.
//
//   probe --model M [--mtp-model P] --world 1 --out ref.bin
//   probe --model M [--mtp-model P] --rank 0 --bind ADDR:29621 --token-file T
//         --rdma DEV --compare ref.bin
//   probe --model M [--mtp-model P] --rank 1 --peer ADDR:29621 --token-file T
//         --rdma DEV --compare ref.bin
//
// Each run prefills the prompt, records its logits, then decodes --tokens
// greedy tokens one session at a time and as a batch of --batch sessions
// sharing the draft count --batch-drafts. --compare prints the largest logit
// difference, whether the next tokens agree, and each record's first decoded
// token that differs from the reference; it fails when the next token
// differs. With --exact it also fails on any decoded token or logit byte that
// differs. Both ranks of a TP=2 run must agree exactly; compare their
// records (--out) without a model:
//
//   probe --record rank1.bin --compare rank0.bin --exact
//
// Prefills of 1,024 tokens or more take other kernel shapes than short ones;
// qualify TP=2 with the default prompt and with --prompt-tokens 2048 (raise
// --context above the prompt and the decoded tokens for longer ones).
//
// A TP=2 rank runs one prompt pass as two overlapped batches. --prefill-step
// feeds the prompt in calls of that many tokens instead, so a step of one batch
// keeps them apart. The two must leave the same state:
//
//   probe ... --prompt-tokens 2048 --prefill-step 1024 --out steps.bin
//   probe ... --prompt-tokens 2048 --compare steps.bin --exact
//
// The bootstrap runs over the authenticated TP=2 link of the serving layer
// (TCP, tagged frames, not encrypted); --token-file and, for rank 0, --bind
// are required. T holds the pair's token, at least 32 random bytes, for
// example from `head -c 32 /dev/urandom > T`.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/runtime/distributed/ipc_communicator.hpp"
#include "src/runtime/distributed/rdma_communicator.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"
#include "tests/runtime/distributed/tp_link_bootstrap.hpp"
#include QWEN4EXP_TEST_MODEL_OPS
#include QWEN4EXP_TEST_MODEL_TRAITS

namespace {

namespace q = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;

struct Options {
  std::string model;
  std::string mtp;
  std::string prompt{
      "Explain in three sentences why the sky is blue, then list the colors "
      "of a rainbow."};
  std::uint32_t context{4096};
  std::uint32_t tokens{64};
  /// When nonzero, the prompt is --prompt repeated and cut to this many
  /// tokens: long prefills take other kernel shapes than short ones.
  std::uint32_t prompt_tokens{0};
  /// When nonzero, the prompt is fed in calls of this many tokens.
  std::uint32_t prefill_step{0};
  std::uint32_t batch{2};
  std::uint32_t batch_drafts{2};
  std::uint32_t world{2};
  std::uint32_t rank{0};
  /// Rank 0's listening address; required, there is no every-interface
  /// default.
  std::string bind;
  std::string peer;
  std::string token_file;
  bool use_ipc{false};
  bool warmup{false};
  gufo::distributed::RdmaCommunicatorConfig config;
  std::string out;
  std::string compare;
  /// Fails on any token or logit byte that differs from --compare.
  bool exact{false};
  /// A saved record to compare with --compare instead of running the model.
  std::string record;
};

/// What one run records: the prompt's next-token logits, the tokens decoded
/// alone and in the batch, and the logits after decoding alone.
struct Record {
  std::vector<float> prefill;
  std::vector<std::int32_t> alone;
  std::vector<float> decoded;
  std::vector<std::vector<std::int32_t>> batch;
};

/// One model call's TP scope, numbered the same on both ranks.
class Scope {
public:
  Scope(const std::shared_ptr<gufo::distributed::TpCommunicator>& communicator,
        std::uint64_t* index)
      : communicator_(communicator.get()), index_(++*index) {
    std::string error;
    if (communicator_ != nullptr &&
        !communicator_->BeginOperation(index_, &error)) {
      std::fprintf(stderr, "begin operation %llu: %s\n",
                   static_cast<unsigned long long>(index_), error.c_str());
      std::exit(1);
    }
  }
  ~Scope() {
    std::string error;
    if (communicator_ != nullptr &&
        !communicator_->EndOperation(index_, &error)) {
      std::fprintf(stderr, "end operation %llu: %s\n",
                   static_cast<unsigned long long>(index_), error.c_str());
      std::exit(1);
    }
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

private:
  gufo::distributed::TpCommunicator* communicator_;
  std::uint64_t index_;
};

[[noreturn]] void Die(const std::string& what, const std::string& error) {
  std::fprintf(stderr, "%s: %s\n", what.c_str(), error.c_str());
  std::exit(1);
}

sampling::SamplerState Greedy() {
  sampling::SamplingConfig config;
  config.temperature = 0;
  config.seed = 31;
  return sampling::SamplerState(config);
}

std::int32_t Argmax(std::span<const float> logits) {
  return static_cast<std::int32_t>(
      std::distance(logits.begin(), std::ranges::max_element(logits)));
}

template<class T>
void Write(std::ofstream& out, const std::vector<T>& values) {
  const auto size = static_cast<std::uint64_t>(values.size() * sizeof(T));
  out.write(reinterpret_cast<const char*>(&size), sizeof(size));
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(size));
}

template<class T>
bool Read(std::ifstream& in, std::vector<T>* values) {
  std::uint64_t size = 0;
  if (!in.read(reinterpret_cast<char*>(&size), sizeof(size)) ||
      size % sizeof(T) != 0)
    return false;
  values->resize(size / sizeof(T));
  return static_cast<bool>(in.read(reinterpret_cast<char*>(values->data()),
                                   static_cast<std::streamsize>(size)));
}

void Save(const std::string& path, const Record& record) {
  std::ofstream out(path, std::ios::binary);
  Write(out, record.prefill);
  Write(out, record.alone);
  Write(out, record.decoded);
  const auto count = static_cast<std::uint64_t>(record.batch.size());
  out.write(reinterpret_cast<const char*>(&count), sizeof(count));
  for (const auto& tokens : record.batch)
    Write(out, tokens);
  if (!out)
    Die("write", path);
}

Record Load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  Record record;
  std::uint64_t count = 0;
  if (!Read(in, &record.prefill) || !Read(in, &record.alone) ||
      !Read(in, &record.decoded) ||
      !in.read(reinterpret_cast<char*>(&count), sizeof(count)) || count > 8)
    Die("read", path);
  record.batch.resize(count);
  for (auto& tokens : record.batch)
    if (!Read(in, &tokens))
      Die("read", path);
  return record;
}

/// Prints the first token of `run` that differs from `reference`, if any;
/// false when they differ in any token or in length.
bool CompareTokens(const char* name, std::span<const std::int32_t> run,
                   std::span<const std::int32_t> reference) {
  const auto [at, unused] = std::ranges::mismatch(run, reference);
  (void)unused;
  const auto index = static_cast<std::size_t>(at - run.begin());
  std::printf("%s: %zu of %zu tokens agree before the first difference", name,
              index, reference.size());
  if (index < run.size() && index < reference.size())
    std::printf(" (token %zu: %d, reference %d)", index, run[index],
                reference[index]);
  else if (run.size() != reference.size())
    std::printf(" (%zu tokens, reference %zu)", run.size(), reference.size());
  std::printf("\n");
  return run.size() == reference.size() && index == run.size();
}

/// Whether two logit vectors are byte-identical.
bool SameBytes(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

/// Prints how `run` compares with `reference`; false when the prompt's next
/// token differs, or with `exact` when any token or logit byte differs.
bool Compare(const Record& run, const Record& reference, bool exact) {
  float max_diff = 0;
  if (run.prefill.size() != reference.prefill.size())
    Die("compare", "vocabulary sizes differ");
  for (std::size_t i = 0; i < run.prefill.size(); ++i)
    max_diff =
        std::max(max_diff, std::fabs(run.prefill[i] - reference.prefill[i]));
  const bool next = Argmax(run.prefill) == Argmax(reference.prefill);
  const bool same_logits = SameBytes(run.prefill, reference.prefill) &&
                           SameBytes(run.decoded, reference.decoded);
  std::printf("prefill: max |logit diff| %.4g, next token %s; logits %s\n",
              max_diff, next ? "agrees" : "DIFFERS",
              same_logits ? "byte-identical" : "differ");
  bool same_tokens = CompareTokens("alone", run.alone, reference.alone);
  if (run.batch.size() != reference.batch.size()) {
    std::printf("batch: %zu members, reference %zu\n", run.batch.size(),
                reference.batch.size());
    same_tokens = false;
  }
  for (std::size_t s = 0; s < run.batch.size() && s < reference.batch.size();
       ++s) {
    const std::string name = "batch member " + std::to_string(s);
    same_tokens =
        CompareTokens(name.c_str(), run.batch[s], reference.batch[s]) &&
        same_tokens;
  }
  if (exact)
    std::printf("exact: %s\n",
                next && same_logits && same_tokens ? "agrees" : "DIFFERS");
  return next && (!exact || (same_logits && same_tokens));
}

/// Feeds `prompt`, whole or in --prefill-step calls.
void Prefill(
    q::Session& session, const Options& options,
    const std::shared_ptr<gufo::distributed::TpCommunicator>& communicator,
    std::uint64_t* scope, std::span<const std::int32_t> prompt) {
  const std::size_t step =
      options.prefill_step == 0 ? prompt.size() : options.prefill_step;
  std::string error;
  for (std::size_t end = 0; end < prompt.size();) {
    end = std::min(prompt.size(), end + step);
    const Scope call(communicator, scope);
    if (!session.Sync(prompt.first(end), &error))
      Die("prefill", error);
  }
}

std::vector<std::int32_t> DecodeAlone(
    q::Session& session,
    const std::shared_ptr<gufo::distributed::TpCommunicator>& communicator,
    std::uint64_t* scope, std::uint32_t count, bool mtp) {
  auto sampler = Greedy();
  std::vector<std::int32_t> tokens;
  std::string error;
  while (tokens.size() < count) {
    const std::size_t budget = count - tokens.size();
    q::Session::DecodeResult step;
    // A planned step, as a TP=2 runner runs it (both ranks plan alike).
    const auto plan = mtp ? session.PlanDecode(budget, sampler) : std::nullopt;
    {
      const Scope call(communicator, scope);
      if (!session.DecodeStep(budget, sampler, &step, &error, true, 1, plan))
        Die("decode", error);
    }
    tokens.insert(tokens.end(), step.tokens.begin(), step.tokens.end());
    if (step.stop || step.tokens.empty())
      break;
  }
  return tokens;
}

std::vector<std::vector<std::int32_t>> DecodeBatch(
    q::Model& model, const Options& options,
    const std::shared_ptr<gufo::distributed::TpCommunicator>& communicator,
    std::uint64_t* scope, std::span<const std::int32_t> prompt) {
  if (options.batch < 2)
    return {};
  std::string error;
  std::vector<std::unique_ptr<q::Session>> sessions;
  std::vector<sampling::SamplerState> samplers;
  for (std::uint32_t s = 0; s < options.batch; ++s) {
    auto session = model.CreateSession(
        options.mtp.empty() ? gufo::core::SessionMode::kAutoregressive
                            : gufo::core::SessionMode::kSpeculative,
        options.context, &error);
    if (!session)
      Die("session", error);
    // Members differ in length, so their rows are not interchangeable.
    std::vector<std::int32_t> tokens(prompt.begin(),
                                     prompt.end() - static_cast<long>(s));
    Prefill(*session, options, communicator, scope, tokens);
    sessions.push_back(std::move(session));
    samplers.push_back(Greedy());
  }
  std::vector<std::vector<std::int32_t>> tokens(options.batch);
  std::vector<q::Session::DecodeResult> results(options.batch);
  std::vector<q::Session::BatchOutcome> outcomes(options.batch);
  std::vector<bool> stopped(options.batch, false);
  for (std::uint32_t round = 0; round < options.tokens; ++round) {
    std::vector<q::Session::DecodeRequest> requests;
    std::vector<std::uint32_t> members;
    for (std::uint32_t s = 0; s < options.batch; ++s) {
      if (stopped[s] || tokens[s].size() >= options.tokens)
        continue;
      requests.push_back({.session = sessions[s].get(),
                          .max_tokens = options.tokens - tokens[s].size(),
                          .sampler = &samplers[s],
                          .result = &results[s],
                          .outcome = &outcomes[s]});
      members.push_back(s);
    }
    if (requests.empty())
      break;
    {
      const Scope call(communicator, scope);
      const bool ok = options.mtp.empty()
                          ? q::Session::DecodeBatch(requests, &error)
                          : q::Session::DecodeBatchPlanned(
                                requests, options.batch_drafts, &error);
      if (!ok)
        Die("batch decode", error);
    }
    for (const auto s : members) {
      tokens[s].insert(tokens[s].end(), results[s].tokens.begin(),
                       results[s].tokens.end());
      stopped[s] = results[s].stop || results[s].tokens.empty();
    }
  }
  return tokens;
}

int Run(const Options& options) {
  if (hipSetDevice(options.config.hip_device) != hipSuccess)
    Die("hipSetDevice", "failed");
  std::unique_ptr<gufo::tests::qwen4exp::LinkBootstrap> bootstrap;
  std::shared_ptr<gufo::distributed::TpCommunicator> communicator;
  std::string error;
  if (options.world == 2) {
    bootstrap = gufo::tests::qwen4exp::Pair(options.rank, options.bind,
                                            options.peer, options.token_file);
    if (!bootstrap)
      return 1;
    auto config = options.config;
    config.rank = options.rank;
    if (options.use_ipc) {
      gufo::distributed::IpcCommunicatorConfig ipc_cfg;
      ipc_cfg.rank = options.rank;
      ipc_cfg.hip_device = options.config.hip_device;
      communicator =
          gufo::distributed::CreateIpcCommunicator(ipc_cfg, *bootstrap, &error);
    } else {
      communicator =
          gufo::distributed::CreateRdmaCommunicator(config, *bootstrap, &error);
    }
    if (!communicator)
      Die("communicator", error);
    std::printf("rank %u %s\n", options.rank, communicator->Describe().c_str());
  }
  auto model = q::Model::Load(options.model,
                              {.max_context = options.context,
                               .mtp_model_path = options.mtp,
                               .traits = &QWEN4EXP_TEST_MODEL_NS::Traits(),
                               .ops = &QWEN4EXP_TEST_MODEL_NS::rocm::Ops(),
                               .tp_communicator = communicator},
                              &error);
  if (!model)
    Die("load", error);
  // The ranks load at their own pace; the first exchange waits only
  // RdmaCommunicatorConfig::exchange_timeout for the peer.
  if (bootstrap && !bootstrap->Barrier())
    Die("barrier", "the peer closed the bootstrap connection");
  const auto loaded = std::chrono::steady_clock::now();
  auto prompt = model->Tokenize(options.prompt);
  if (options.prompt_tokens != 0) {
    if (prompt.empty())
      Die("prompt", "empty");
    const auto unit = prompt;
    while (prompt.size() < options.prompt_tokens)
      prompt.insert(prompt.end(), unit.begin(), unit.end());
    prompt.resize(options.prompt_tokens);
  }
  if (prompt.size() < options.batch + 1)
    Die("prompt", "too short");
  auto session = model->CreateSession(
      options.mtp.empty() ? gufo::core::SessionMode::kAutoregressive
                          : gufo::core::SessionMode::kSpeculative,
      options.context, &error);
  if (!session)
    Die("session", error);
  std::uint64_t scope = 0;
  Record record;
  Prefill(*session, options, communicator, &scope, prompt);
  const auto prefilled = std::chrono::steady_clock::now();
  const auto logits = session->Logits();
  record.prefill.assign(logits.begin(), logits.end());
  record.alone = DecodeAlone(*session, communicator, &scope, options.tokens,
                             !options.mtp.empty());
  const auto decoded = session->Logits();
  record.decoded.assign(decoded.begin(), decoded.end());
  const auto alone_done = std::chrono::steady_clock::now();
  record.batch = DecodeBatch(*model, options, communicator, &scope, prompt);
  const auto ms = [](auto from, auto to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
  };
  std::printf("prefill %.1f ms, %zu tokens alone %.1f ms, batch %.1f ms\n",
              ms(loaded, prefilled), record.alone.size(),
              ms(prefilled, alone_done),
              ms(alone_done, std::chrono::steady_clock::now()));

  std::printf("prompt %zu tokens; next token %d\nalone: %s\n", prompt.size(),
              Argmax(record.prefill), model->Decode(record.alone).c_str());
  for (std::size_t s = 0; s < record.batch.size(); ++s)
    std::printf("batch member %zu: %s\n", s,
                model->Decode(record.batch[s]).c_str());
  if (!options.out.empty())
    Save(options.out, record);
  if (!options.compare.empty() &&
      !Compare(record, Load(options.compare), options.exact))
    return 3;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  for (int at = 1; at < argc; ++at) {
    const std::string arg = argv[at];
    const bool has_value = at + 1 < argc;
    if (arg == "--model" && has_value) {
      options.model = argv[++at];
    } else if (arg == "--mtp-model" && has_value) {
      options.mtp = argv[++at];
    } else if (arg == "--prompt" && has_value) {
      options.prompt = argv[++at];
    } else if (arg == "--context" && has_value) {
      options.context = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--prompt-tokens" && has_value) {
      options.prompt_tokens =
          static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--prefill-step" && has_value) {
      options.prefill_step = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--tokens" && has_value) {
      options.tokens = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--batch" && has_value) {
      options.batch = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--batch-drafts" && has_value) {
      options.batch_drafts = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--world" && has_value) {
      options.world = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--rank" && has_value) {
      options.rank = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--bind" && has_value) {
      options.bind = argv[++at];
    } else if (arg == "--token-file" && has_value) {
      options.token_file = argv[++at];
    } else if (arg == "--peer" && has_value) {
      options.peer = argv[++at];
    } else if (arg == "--ipc") {
      options.use_ipc = true;
    } else if (arg == "--rdma" && has_value) {
      options.config.rdma_device = argv[++at];
    } else if (arg == "--rdma-port" && has_value) {
      options.config.rdma_port =
          static_cast<std::uint8_t>(std::stoul(argv[++at]));
    } else if (arg == "--gid" && has_value) {
      options.config.gid_index =
          static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--hip-device" && has_value) {
      options.config.hip_device = std::stoi(argv[++at]);
    } else if (arg == "--out" && has_value) {
      options.out = argv[++at];
    } else if (arg == "--compare" && has_value) {
      options.compare = argv[++at];
    } else if (arg == "--record" && has_value) {
      options.record = argv[++at];
    } else if (arg == "--exact") {
      options.exact = true;
    } else if (arg == "--warmup") {
      options.warmup = true;
    } else {
      std::fprintf(
          stderr,
          "usage: %s --model M [--mtp-model P] [--prompt TEXT] "
          "[--context N] [--prompt-tokens N] [--prefill-step N] [--tokens N] "
          "[--batch N] "
          "[--batch-drafts N] "
          "[--world 1|2] [--rank R (--bind ADDR:PORT | --peer HOST:PORT) "
          "--token-file T] "
          "[--ipc | --rdma DEVICE [--rdma-port N] [--gid N]] [--hip-device N] "
          "[--out FILE] [--compare FILE [--exact]]\n"
          "       %s --record FILE --compare FILE [--exact]\n",
          argv[0], argv[0]);
      return 2;
    }
  }
  if (!options.record.empty()) {
    if (options.compare.empty()) {
      std::fprintf(stderr, "%s: --record needs --compare\n", argv[0]);
      return 2;
    }
    return Compare(Load(options.record), Load(options.compare), options.exact)
               ? 0
               : 3;
  }
  if (options.model.empty() || (options.world != 1 && options.world != 2) ||
      options.batch > 8 || options.rank > 1 ||
      (options.world == 2 &&
       ((!options.use_ipc && options.config.rdma_device.empty()) ||
        options.token_file.empty() ||
        (options.rank == 0 ? options.bind.empty() : options.peer.empty())))) {
    std::fprintf(stderr, "%s: invalid options\n", argv[0]);
    return 2;
  }
  return Run(options);
}
