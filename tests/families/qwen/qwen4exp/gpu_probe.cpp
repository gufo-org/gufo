// Dumps trunk prefill logits and optionally compares them with the F32 oracle.
// Use the production CLI for generation and the session test for replay.
//
// gpu_probe --model FIRST_SHARD.gguf --prompt TEXT [--reference]
//           [--batch T] [--context N] [--yarn-factor F] [--dump logits.bin]
//           [--logit-rows N] [--nll nll.bin]
//           [--kld-base base.kld --kld-out rows.bin]
// The dump holds the last 64 rows of the final prefill pass, or with
// --logit-rows the last N rows of every pass in position order. --nll
// writes each position's negative log likelihood of the next prompt token
// (float32, tokens - 1 values) and prints the mean. --kld-base scores the
// windows of a llama-perplexity --kl-divergence-base file the way
// llama-perplexity --kl-divergence does (fresh context per window, rows
// n_ctx/2 .. n_ctx-2) and writes float32 [kl, nll, base nll, same top,
// p diff] per row to --kld-out; pass --context >= its n_ctx (windows longer
// than --batch prefill in several passes).
// Independent predictor oracle: --mtp-model MTP.gguf --mtp-audit
// MTP cost calibration: --mtp-model MTP.gguf --cost-audit C (0 = all)
//                      [--depth N] (default: 0, 4096, 32768)
// Matched-token decode: --prompt-file P --decode-file C --dump rows.bin
//                       [--decode-ids ids.bin] (prefill P, then feed C's
//                       tokens one at a time; row i predicts the token
//                       after ids[i], so score row i against ids[i + 1])
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/reference.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include QWEN4EXP_PROBE_MODEL_OPS
#include QWEN4EXP_PROBE_MODEL_TRAITS

namespace q = gufo::models::qwen4exp;

void AuditMtp(q::rocm::Executor& executor, const q::rocm::DeviceModel& device,
              const q::ModelWeights& weights, const q::MtpWeights& mtp,
              const gufo::tokenization::QwenTokenizer& tokenizer,
              const std::filesystem::path& path);
void AuditMtpCosts(q::rocm::Executor& executor,
                   const gufo::tokenization::QwenTokenizer& tokenizer,
                   std::span<const std::uint32_t> depths,
                   std::span<const std::uint32_t> concurrencies,
                   bool sampled_head);

namespace {

struct Stats {
  std::uint32_t argmax_a;
  std::uint32_t argmax_b;
  double kl;
  double max_abs;
};

Stats Compare(const float* a, const float* b, std::size_t n) {
  std::vector<double> pa(n);
  std::vector<double> pb(n);
  const float ma = *std::max_element(a, a + n);
  const float mb = *std::max_element(b, b + n);
  double sa = 0.0;
  double sb = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    pa[i] = std::exp(static_cast<double>(a[i] - ma));
    pb[i] = std::exp(static_cast<double>(b[i] - mb));
    sa += pa[i];
    sb += pb[i];
    max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i] - b[i])));
  }
  double kl = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    pa[i] /= sa;
    pb[i] /= sb;
    kl += pa[i] * (std::log(pa[i] + 1e-30) - std::log(pb[i] + 1e-30));
  }
  return {static_cast<std::uint32_t>(std::max_element(a, a + n) - a),
          static_cast<std::uint32_t>(std::max_element(b, b + n) - b), kl,
          max_abs};
}

}  // namespace

/// Compares one batched prefill pass against serial prefill of the same
/// chunks. Every chunk is prefixed serially into its session, as a served
/// request arrives, and the pass under test covers the chunks only.
int RunPrefillBatchProbe(q::rocm::Executor& executor,
                         const gufo::tokenization::QwenTokenizer& tokenizer,
                         std::uint32_t vocab, std::uint32_t context,
                         std::uint32_t batch, std::uint32_t ref_width,
                         const std::string& prompt, int chunks,
                         std::size_t limit, std::string* error) {
  std::vector<std::int32_t> tokens;
  for (auto id : tokenizer.Encode(prompt))
    tokens.push_back(static_cast<std::int32_t>(id));
  if (limit != 0 && tokens.size() > limit)
    tokens.resize(limit);
  if (chunks < 1 || chunks > 8 ||
      tokens.size() < static_cast<std::size_t>(chunks) * 8) {
    std::fprintf(stderr,
                 "--prefill-batch needs a prompt with 8 tokens per chunk\n");
    return 2;
  }
  std::vector<std::size_t> bounds{0};
  for (int k = 1; k <= chunks; ++k)
    bounds.push_back(tokens.size() * static_cast<std::size_t>(k) / chunks);
  const auto feed = [&](q::rocm::Session& session, std::size_t begin,
                        std::size_t end, float* logits) {
    for (std::size_t off = begin; off < end; off += ref_width) {
      const std::size_t n = std::min<std::size_t>(ref_width, end - off);
      const std::uint32_t rows = off + n == end ? 1 : 0;
      if (!executor.Forward(
              session, std::span<const std::int32_t>(tokens.data() + off, n),
              rows, rows != 0 ? logits : nullptr,
              q::rocm::Executor::ForwardMode::kPrefill, error))
        return false;
    }
    return true;
  };
  std::vector<std::vector<float>> want(chunks, std::vector<float>(vocab));
  for (int k = 0; k < chunks; ++k) {
    auto session = executor.CreateSession(
        gufo::core::SessionMode::kAutoregressive, context, error);
    if (!session)
      return 1;
    if (!feed(*session, 0, bounds[k], nullptr) ||
        !feed(*session, bounds[k], bounds[k + 1], want[k].data()))
      return 1;
  }
  std::vector<std::vector<float>> got(chunks, std::vector<float>(vocab));
  std::vector<std::unique_ptr<q::rocm::Session>> sessions;
  std::vector<q::rocm::Executor::PrefillItem> items;
  for (int k = 0; k < chunks; ++k) {
    sessions.push_back(executor.CreateSession(
        gufo::core::SessionMode::kAutoregressive, context, error));
    if (!sessions.back())
      return 1;
    if (!feed(*sessions.back(), 0, bounds[k], nullptr))
      return 1;
    items.push_back({sessions.back().get(),
                     std::span<const std::int32_t>(tokens.data() + bounds[k],
                                                   bounds[k + 1] - bounds[k]),
                     got[k].data()});
  }
  if (!executor.ForwardPrefillBatch(items, error)) {
    std::fprintf(stderr, "prefill batch failed: %s\n", error->c_str());
    return 1;
  }
  int failures = 0;
  for (int k = 0; k < chunks; ++k) {
    double sum = 0.0;
    double worst = 0.0;
    std::uint32_t amax_want = 0;
    std::uint32_t amax_got = 0;
    double norm = 0.0;
    double dot = 0.0;
    for (std::uint32_t v = 0; v < vocab; ++v) {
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
    const auto rmse = std::sqrt(sum / vocab);
    const auto cosine = dot / std::sqrt(norm * (norm + sum));
    std::printf(
        "chunk %d tokens=%zu positions=%zu..%zu rmse=%.6f max=%.4f "
        "cosine=%.6f argmax=%u/%u %s\n",
        k, bounds[k + 1] - bounds[k], bounds[k], bounds[k + 1], rmse, worst,
        cosine, amax_want, amax_got, amax_want == amax_got ? "ok" : "MISMATCH");
    if (amax_want != amax_got || rmse > 1e-3)
      ++failures;
  }
  return failures == 0 ? 0 : 1;
}

/// Times one batched prefill pass against the same chunks prefilled serially,
/// with session creation and the prefix outside both measurements.
int RunPrefillBatchTiming(q::rocm::Executor& executor,
                          const gufo::tokenization::QwenTokenizer& tokenizer,
                          std::uint32_t vocab, std::uint32_t context,
                          std::uint32_t batch, const std::string& prompt,
                          int chunks, std::size_t limit, int reps,
                          std::string* error) {
  std::vector<std::int32_t> tokens;
  for (auto id : tokenizer.Encode(prompt))
    tokens.push_back(static_cast<std::int32_t>(id));
  if (limit != 0 && tokens.size() > limit)
    tokens.resize(limit);
  if (chunks < 1 || chunks > 8 ||
      tokens.size() < static_cast<std::size_t>(chunks) * 8) {
    std::fprintf(stderr, "--prefill-time needs 8 tokens per chunk\n");
    return 2;
  }
  std::vector<std::size_t> bounds{0};
  for (int k = 1; k <= chunks; ++k)
    bounds.push_back(tokens.size() * static_cast<std::size_t>(k) / chunks);
  const auto feed = [&](q::rocm::Session& session, std::size_t begin,
                        std::size_t end, float* logits) {
    for (std::size_t off = begin; off < end; off += batch) {
      const std::size_t n = std::min<std::size_t>(batch, end - off);
      const std::uint32_t rows = off + n == end ? 1 : 0;
      if (!executor.Forward(
              session, std::span<const std::int32_t>(tokens.data() + off, n),
              rows, rows != 0 ? logits : nullptr,
              q::rocm::Executor::ForwardMode::kPrefill, error))
        return false;
    }
    return true;
  };
  std::vector<float> logits(vocab);
  double serial_ms = 0.0;
  double batch_ms = 0.0;
  for (int rep = 0; rep < reps; ++rep) {
    std::vector<std::unique_ptr<q::rocm::Session>> sessions;
    for (int k = 0; k < chunks; ++k) {
      sessions.push_back(executor.CreateSession(
          gufo::core::SessionMode::kAutoregressive, context, error));
      if (!sessions.back())
        return 1;
      if (!feed(*sessions.back(), 0, bounds[k], nullptr))
        return 1;
    }
    (void)hipDeviceSynchronize();
    const auto serial_start = std::chrono::steady_clock::now();
    for (int k = 0; k < chunks; ++k)
      if (!feed(*sessions[k], bounds[k], bounds[k + 1], logits.data()))
        return 1;
    (void)hipDeviceSynchronize();
    serial_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - serial_start)
                     .count();
    sessions.clear();
    std::vector<q::rocm::Executor::PrefillItem> items;
    for (int k = 0; k < chunks; ++k) {
      sessions.push_back(executor.CreateSession(
          gufo::core::SessionMode::kAutoregressive, context, error));
      if (!sessions.back())
        return 1;
      if (!feed(*sessions.back(), 0, bounds[k], nullptr))
        return 1;
      items.push_back({sessions.back().get(),
                       std::span<const std::int32_t>(tokens.data() + bounds[k],
                                                     bounds[k + 1] - bounds[k]),
                       logits.data()});
    }
    (void)hipDeviceSynchronize();
    const auto batch_start = std::chrono::steady_clock::now();
    if (!executor.ForwardPrefillBatch(items, error)) {
      std::fprintf(stderr, "prefill batch failed: %s\n", error->c_str());
      return 1;
    }
    (void)hipDeviceSynchronize();
    batch_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - batch_start)
                    .count();
  }
  const double rows = static_cast<double>(tokens.size());
  const double serial_avg = serial_ms / reps;
  const double batch_avg = batch_ms / reps;
  std::printf(
      "chunks %d rows %.0f serial %.1f ms (%.0f tok/s) batched %.1f ms "
      "(%.0f tok/s) speedup %.2fx\n",
      chunks, rows, serial_avg, rows / (serial_avg / 1000.0), batch_avg,
      rows / (batch_avg / 1000.0), serial_avg / batch_avg);
  return 0;
}

int main(int argc, char** argv) {
  std::string model_path;
  std::string prompt = "The capital of France is";
  std::string dump_path;
  std::uint32_t every_pass_rows = 0;  ///< --logit-rows: rows kept per pass
  std::string nll_path;
  std::string kld_base;  ///< llama-perplexity --kl-divergence-base file
  std::string kld_out;
  std::string mtp_path;
  std::string decode_text;
  std::string decode_ids_path;
  bool decode = false;
  bool mtp_audit = false;
  bool reference = false;
  bool cost_audit = false;
  bool sampled_head = false;
  std::vector<std::uint32_t> cost_concurrencies;
  std::optional<std::uint32_t> cost_depth;
  std::uint32_t batch = 512;
  int prefill_chunks = 0;
  int prefill_time = 0;
  std::uint32_t prefill_ref_width = 0;
  std::size_t prefill_limit = 0;
  std::uint32_t context = 4096;
  float yarn_factor = 1.0F;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      return i + 1 < argc ? argv[++i] : std::string();
    };
    if (arg == "--model") {
      model_path = next();
    } else if (arg == "--mtp-model") {
      mtp_path = next();
    } else if (arg == "--mtp-audit") {
      mtp_audit = true;
    } else if (arg == "--sampled-head") {
      sampled_head = true;
    } else if (arg == "--cost-audit") {
      cost_audit = true;
      const auto value = next();
      if (value != "0") {
        const char* begin = value.data();
        const char* finish = begin + value.size();
        do {
          std::uint32_t concurrency = 0;
          const auto [end, ec] = std::from_chars(begin, finish, concurrency);
          if (ec != std::errc{} || (end != finish && *end != ',') ||
              (concurrency != 1 && concurrency != 2 && concurrency != 4 &&
               concurrency != 6 && concurrency != 8) ||
              (end != finish && end + 1 == finish)) {
            std::fprintf(stderr,
                         "--cost-audit requires 0 (all) or a list of "
                         "1,2,4,6,8\n");
            return 2;
          }
          cost_concurrencies.push_back(concurrency);
          begin = end == finish ? finish : end + 1;
        } while (begin != finish);
      }
    } else if (arg == "--depth") {
      const auto value = next();
      std::uint32_t depth = 0;
      const auto [end, ec] =
          std::from_chars(value.data(), value.data() + value.size(), depth);
      if (ec != std::errc{} || end != value.data() + value.size()) {
        std::fprintf(stderr, "--depth requires a nonnegative integer\n");
        return 2;
      }
      cost_depth = depth;
    } else if (arg == "--prompt") {
      prompt = next();
    } else if (arg == "--prompt-file" || arg == "--decode-file") {
      const auto path = next();
      std::ifstream in(path, std::ios::binary);
      if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return 2;
      }
      std::string text((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
      if (in.bad()) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        return 2;
      }
      (arg == "--prompt-file" ? prompt : decode_text) = std::move(text);
      decode |= arg == "--decode-file";
    } else if (arg == "--decode-ids") {
      decode_ids_path = next();
    } else if (arg == "--prefill-tokens") {
      const auto value = next();
      const auto [end, ec] = std::from_chars(
          value.data(), value.data() + value.size(), prefill_limit);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          prefill_limit < 16) {
        std::fprintf(stderr, "--prefill-tokens requires 16 or more\n");
        return 2;
      }
    } else if (arg == "--prefill-time") {
      const auto value = next();
      const auto [end, ec] = std::from_chars(
          value.data(), value.data() + value.size(), prefill_time);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          prefill_time < 1 || prefill_time > 20) {
        std::fprintf(stderr, "--prefill-time requires 1..20 reps\n");
        return 2;
      }
    } else if (arg == "--prefill-ref-width") {
      const auto value = next();
      const auto [end, ec] = std::from_chars(
          value.data(), value.data() + value.size(), prefill_ref_width);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          prefill_ref_width < 1) {
        std::fprintf(stderr, "--prefill-ref-width needs a positive width\n");
        return 2;
      }
    } else if (arg == "--prefill-batch") {
      const auto value = next();
      const auto [end, ec] = std::from_chars(
          value.data(), value.data() + value.size(), prefill_chunks);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          prefill_chunks < 1 || prefill_chunks > 8) {
        std::fprintf(stderr, "--prefill-batch requires 2..8 chunks\n");
        return 2;
      }
    } else if (arg == "--reference") {
      reference = true;
    } else if (arg == "--batch" || arg == "--context") {
      const auto value = next();
      auto& count = arg == "--batch" ? batch : context;
      const auto [end, ec] =
          std::from_chars(value.data(), value.data() + value.size(), count);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          count == 0) {
        std::fprintf(stderr, "%s requires a positive integer\n", arg.c_str());
        return 2;
      }
    } else if (arg == "--yarn-factor") {
      const auto value = next();
      const auto [end, ec] = std::from_chars(
          value.data(), value.data() + value.size(), yarn_factor);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          !(yarn_factor >= 1.0F)) {
        std::fprintf(stderr, "--yarn-factor requires a number >= 1\n");
        return 2;
      }
    } else if (arg == "--dump") {
      dump_path = next();
    } else if (arg == "--logit-rows") {
      const auto value = next();
      std::uint32_t rows = 0;
      const auto [end, ec] =
          std::from_chars(value.data(), value.data() + value.size(), rows);
      if (ec != std::errc{} || end != value.data() + value.size() ||
          rows == 0) {
        std::fprintf(stderr, "--logit-rows requires a positive integer\n");
        return 2;
      }
      every_pass_rows = rows;
    } else if (arg == "--nll") {
      nll_path = next();
    } else if (arg == "--kld-base") {
      kld_base = next();
    } else if (arg == "--kld-out") {
      kld_out = next();
    } else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (model_path.empty()) {
    std::fprintf(stderr, "--model is required\n");
    return 2;
  }
  if ((decode &&
       (decode_text.empty() || reference || mtp_audit || cost_audit)) ||
      (!decode && !decode_ids_path.empty())) {
    std::fprintf(stderr,
                 "--decode-file requires a nonempty continuation and cannot "
                 "be combined with other probes; --decode-ids requires it\n");
    return 2;
  }
  if ((mtp_audit || cost_audit) && mtp_path.empty()) {
    std::fprintf(stderr, "MTP audits require --mtp-model\n");
    return 2;
  }
  if (kld_base.empty() != kld_out.empty() ||
      (!kld_base.empty() &&
       (!nll_path.empty() || every_pass_rows != 0 || !dump_path.empty() ||
        reference || decode || cost_audit || mtp_audit))) {
    std::fprintf(stderr,
                 "--kld-base needs --kld-out and no other probe options\n");
    return 2;
  }
  if (!nll_path.empty() && (every_pass_rows != 0 || !dump_path.empty())) {
    std::fprintf(stderr, "--nll cannot be combined with logit dumps\n");
    return 2;
  }
  if ((every_pass_rows != 0 || !nll_path.empty()) &&
      (reference || decode || cost_audit || mtp_audit)) {
    std::fprintf(stderr,
                 "--logit-rows and --nll apply to plain prefill runs only\n");
    return 2;
  }
  if (cost_audit && (mtp_audit || reference || !dump_path.empty())) {
    std::fprintf(stderr, "--cost-audit cannot be combined with other probes\n");
    return 2;
  }
  if ((cost_depth || sampled_head) && !cost_audit) {
    std::fprintf(stderr, "--depth and --sampled-head require --cost-audit\n");
    return 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  auto weights = q::ModelWeights::Bind(*reader, &error);
  if (!weights) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  auto tokenizer =
      gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tokenizer) {
    std::fprintf(stderr, "tokenizer failed: %s\n", error.c_str());
    return 1;
  }
  if (yarn_factor != 1.0F) {
    const q::RopeScaling scaling{
        .factor = yarn_factor,
        .original_context = weights->config.context_length};
    if (!q::ValidateRopeScaling(scaling, weights->config.context_length,
                                &error)) {
      std::fprintf(stderr, "invalid YaRN factor: %s\n", error.c_str());
      return 2;
    }
    weights->config.rope_scaling = scaling;
  }
  const auto& c = weights->config;
  if (cost_depth &&
      (c.context_length < 96 || *cost_depth > c.context_length - 96)) {
    std::fprintf(stderr, "--depth leaves no room for the cost-audit suffix\n");
    return 2;
  }
  std::unique_ptr<q::NgramTable> ngram;
  if (c.ple_layer >= 0) {
    const auto& t = weights->ple_table;
    ngram = q::NgramTable::Open(
        reader->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, &error);
    if (!ngram) {
      std::fprintf(stderr, "n-gram table failed: %s\n", error.c_str());
      return 1;
    }
  }

  std::shared_ptr<gufo::core::GgufReader> mtp_reader;
  std::optional<q::MtpWeights> mtp_weights;
  if (!mtp_path.empty()) {
    mtp_reader = gufo::core::GgufReader::OpenFile(mtp_path, &error);
    if (mtp_reader)
      mtp_weights = q::MtpWeights::Bind(*mtp_reader, c, &error);
    if (!mtp_weights) {
      std::fprintf(stderr, "MTP bind failed: %s\n", error.c_str());
      return 1;
    }
  }
  auto device = q::rocm::DeviceModel::Upload(
      *weights, *reader, mtp_weights ? &*mtp_weights : nullptr,
      mtp_reader.get(), &error);
  if (!device) {
    std::fprintf(stderr, "upload failed: %s\n", error.c_str());
    return 1;
  }
  if (sampled_head) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = gufo::speculative::kDraftVocabPrefix;
         id < c.vocab_size; ++id)
      if (tokenizer->IsSpecialToken(id))
        specials.push_back(id);
    if (!device->SetDraftVocab(gufo::speculative::kDraftVocabPrefix,
                               std::move(specials), {}, &error)) {
      std::fprintf(stderr, "draft vocabulary failed: %s\n", error.c_str());
      return 1;
    }
  }
  q::rocm::Executor::Options options;
  options.max_batch = batch;
  options.max_context = context;
  options.max_logit_rows =
      !nll_path.empty() || !kld_base.empty()
          ? batch
          : std::min<std::uint32_t>(
                batch, every_pass_rows != 0 ? every_pass_rows : 64);
  if (mtp_audit || cost_audit)
    options.max_speculative = 8;

  if (cost_audit) {
    options.max_batch = 2048;
    options.max_logit_rows = 8;
  }
  // The model this probe is built for (QWEN4EXP_PROBE_MODEL_NS, set by
  // tests/families/qwen/qwen4exp/CMakeLists.txt) launches through its own
  // operator table.
  options.ops = &QWEN4EXP_PROBE_MODEL_NS::rocm::Ops();
  options.bf16_prefill_residual =
      QWEN4EXP_PROBE_MODEL_NS::Traits().bf16_prefill_residual();
  auto executor =
      q::rocm::Executor::Create(*device, ngram.get(), options, &error);
  if (!executor) {
    std::fprintf(stderr, "executor failed: %s\n", error.c_str());
    return 1;
  }
  if (prefill_time > 0) {
    return RunPrefillBatchTiming(*executor, *tokenizer, c.vocab_size, context,
                                 batch, prompt, prefill_chunks, prefill_limit,
                                 prefill_time, &error);
  }
  if (prefill_chunks > 0) {
    return RunPrefillBatchProbe(
        *executor, *tokenizer, c.vocab_size, context, batch,
        prefill_ref_width == 0 ? batch : prefill_ref_width, prompt,
        prefill_chunks, prefill_limit, &error);
  }
  if (cost_audit) {
    try {
      const std::array<std::uint32_t, 3> depths{0, 4096, 32768};
      std::span<const std::uint32_t> selected_depths = depths;
      if (cost_depth)
        selected_depths = std::span(&*cost_depth, 1);
      AuditMtpCosts(*executor, *tokenizer, selected_depths, cost_concurrencies,
                    sampled_head);
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "cost audit failed: %s\n", e.what());
      return 1;
    }
  }
  if (mtp_audit) {
    try {
      AuditMtp(*executor, *device, *weights, *mtp_weights, *tokenizer,
               model_path);
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "MTP oracle failed: %s\n", e.what());
      return 1;
    }
  }
  if (!kld_base.empty()) {
    // Mirrors llama.cpp tools/perplexity/perplexity.cpp: base log-probs
    // are 16-bit codes over the top 16 nats of each row.
    std::ifstream in(kld_base, std::ios::binary);
    char magic[8] = {};
    std::int32_t n_ctx = 0, n_vocab = 0, n_chunk = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&n_ctx), 4);
    in.read(reinterpret_cast<char*>(&n_vocab), 4);
    in.read(reinterpret_cast<char*>(&n_chunk), 4);
    if (!in || std::memcmp(magic, "_logits_", 8) != 0 ||
        n_vocab != static_cast<std::int32_t>(c.vocab_size) ||
        n_ctx > static_cast<std::int32_t>(context)) {
      std::fprintf(stderr, "bad kld base (n_ctx %d n_vocab %d vs %u)\n", n_ctx,
                   n_vocab, c.vocab_size);
      return 2;
    }
    std::vector<std::int32_t> all(static_cast<std::size_t>(n_ctx) * n_chunk);
    in.read(reinterpret_cast<char*>(all.data()),
            static_cast<std::streamsize>(all.size() * 4));
    const int first = n_ctx / 2;
    const int scored = n_ctx - 1 - first;
    const std::size_t nv = 2 * ((n_vocab + 1) / 2) + 4;
    std::vector<std::uint16_t> base(static_cast<std::size_t>(scored) * nv);
    std::vector<float> out(static_cast<std::size_t>(n_ctx - first) * n_vocab);
    std::vector<float> rec(static_cast<std::size_t>(scored) * 5);
    std::ofstream res(kld_out, std::ios::binary);
    double skl = 0, snll = 0, snllb = 0;
    std::size_t same = 0, count = 0;
    for (int k = 0; k < n_chunk; ++k) {
      in.read(reinterpret_cast<char*>(base.data()),
              static_cast<std::streamsize>(base.size() * 2));
      if (!in) {
        std::fprintf(stderr, "short kld base at chunk %d\n", k);
        return 1;
      }
      auto s = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                       context, &error);
      const std::int32_t* toks =
          all.data() + static_cast<std::size_t>(k) * n_ctx;
      if (!s) {
        std::fprintf(stderr, "chunk %d failed: %s\n", k, error.c_str());
        return 1;
      }
      // Windows longer than --batch prefill in passes of at most --batch
      // tokens; each pass returns its rows at or past `first`, in order. A
      // window that fits one pass makes exactly the single call it did.
      std::vector<float> discard(n_vocab);
      for (int p0 = 0; p0 < n_ctx; p0 += static_cast<int>(batch)) {
        const int len = std::min(static_cast<int>(batch), n_ctx - p0);
        const int from = std::max(first, p0);
        const int rows = std::max(1, p0 + len - from);
        float* dst =
            p0 + len > first
                ? out.data() + static_cast<std::size_t>(from - first) * n_vocab
                : discard.data();
        if (!executor->Forward(
                *s, std::span<const std::int32_t>(toks + p0, len),
                static_cast<std::uint32_t>(rows), dst,
                q::rocm::Executor::ForwardMode::kPrefill, &error, {}, {})) {
          std::fprintf(stderr, "chunk %d failed at %d: %s\n", k, p0,
                       error.c_str());
          return 1;
        }
      }
      const unsigned workers =
          std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
      std::vector<std::thread> pool;
      for (unsigned w = 0; w < workers; ++w) {
        pool.emplace_back([&, w] {
          for (int i = static_cast<int>(w); i < scored; i += workers) {
            const float* row =
                out.data() + static_cast<std::size_t>(i) * n_vocab;
            const std::uint16_t* b =
                base.data() + static_cast<std::size_t>(i) * nv;
            float scale, minlp;
            std::memcpy(&scale, b, 4);
            std::memcpy(&minlp, b + 2, 4);
            b += 4;
            int imax = 0;
            for (int v = 1; v < n_vocab; ++v)
              if (row[v] > row[imax])
                imax = v;
            double sum = 0;
            for (int v = 0; v < n_vocab; ++v)
              sum += std::exp(static_cast<double>(row[v]) - row[imax]);
            const double lse = row[imax] + std::log(sum);
            const int tok = toks[first + i + 1];
            const double nll = lse - row[tok];
            const double nllb = -(scale * b[tok] + minlp);
            double kl = 0;
            int imaxb = 0;
            float pmax = 0;
            for (int v = 0; v < n_vocab; ++v) {
              const float lpb = scale * b[v] + minlp;
              if (v == 0 || lpb > pmax) {
                pmax = lpb;
                imaxb = v;
              }
              if (lpb > -16.F)
                kl +=
                    std::exp(static_cast<double>(lpb)) * (lpb - (row[v] - lse));
            }
            float* r = rec.data() + static_cast<std::size_t>(i) * 5;
            r[0] = static_cast<float>(kl);
            r[1] = static_cast<float>(nll);
            r[2] = static_cast<float>(nllb);
            r[3] = imax == imaxb ? 1.F : 0.F;
            r[4] = static_cast<float>(std::exp(-nll) - std::exp(-nllb));
          }
        });
      }
      for (auto& t : pool)
        t.join();
      res.write(reinterpret_cast<const char*>(rec.data()),
                static_cast<std::streamsize>(rec.size() * 4));
      for (int i = 0; i < scored; ++i) {
        skl += rec[i * 5];
        snll += rec[i * 5 + 1];
        snllb += rec[i * 5 + 2];
        same += rec[i * 5 + 3] != 0;
        ++count;
      }
      std::printf("chunk %d/%d mean kl %.6f top1 %.4f\n", k + 1, n_chunk,
                  skl / count, static_cast<double>(same) / count);
      std::fflush(stdout);
    }
    std::printf(
        "kld %zu positions mean kl %.6f nll %.6f base nll %.6f "
        "same top %.4f\n",
        count, skl / count, snll / count, snllb / count,
        static_cast<double>(same) / count);
    return res ? 0 : 1;
  }
  auto session = executor->CreateSession(
      gufo::core::SessionMode::kAutoregressive, context, &error);
  if (!session) {
    std::fprintf(stderr, "session failed: %s\n", error.c_str());
    return 1;
  }

  std::vector<std::int32_t> tokens;
  for (auto id : tokenizer->Encode(prompt)) {
    tokens.push_back(static_cast<std::int32_t>(id));
  }
  if (tokens.empty() || tokens.size() > context) {
    std::fprintf(stderr, "prompt must contain 1..%u tokens\n", context);
    return 2;
  }
  std::vector<std::int32_t> continuation;
  if (decode) {
    const auto ids = tokenizer->Encode(decode_text);
    continuation.assign(ids.begin(), ids.end());
    if (continuation.empty() || continuation.size() > context - tokens.size()) {
      std::fprintf(stderr, "complete continuation must fit in the context\n");
      return 2;
    }
  }
  std::printf("prompt tokens (%zu)\n", tokens.size());
  std::ofstream dump;
  if (!dump_path.empty()) {
    dump.open(dump_path, std::ios::binary);
    if (!dump) {
      std::fprintf(stderr, "cannot open logit dump %s\n", dump_path.c_str());
      return 1;
    }
  }

  std::vector<float> gpu_logits;
  std::vector<float> nll;  ///< --nll: per-position next-token NLL
  std::size_t logit_rows = 0;
  for (std::size_t off = 0; off < tokens.size(); off += batch) {
    const std::size_t n = std::min<std::size_t>(batch, tokens.size() - off);
    const auto rows = static_cast<std::uint32_t>(
        std::min<std::size_t>(n, options.max_logit_rows));
    std::vector<float> out(static_cast<std::size_t>(rows) * c.vocab_size);
    // Name the following chunk as Session::Feed does, so its n-gram read
    // overlaps this one.
    const std::size_t next =
        std::min<std::size_t>(batch, tokens.size() - off - n);
    if (!executor->Forward(
            *session, std::span<const std::int32_t>(tokens.data() + off, n),
            rows, out.data(), q::rocm::Executor::ForwardMode::kPrefill, &error,
            {}, std::span<const std::int32_t>(tokens.data() + off + n, next))) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    const bool last = off + n == tokens.size();
    if (!nll_path.empty()) {
      // Row i predicts token off + i + 1; rows split across threads.
      const std::size_t scored = last ? n - 1 : n;
      nll.resize(off + scored);
      const unsigned workers =
          std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
      std::vector<std::thread> pool;
      for (unsigned w = 0; w < workers; ++w) {
        pool.emplace_back([&, w] {
          for (std::size_t i = w; i < scored; i += workers) {
            const float* row = out.data() + i * c.vocab_size;
            const float peak = *std::max_element(row, row + c.vocab_size);
            double sum = 0.0;
            for (std::size_t v = 0; v < c.vocab_size; ++v)
              sum += std::exp(static_cast<double>(row[v]) - peak);
            const auto target = static_cast<std::size_t>(tokens[off + i + 1]);
            nll[off + i] = static_cast<float>(
                std::log(sum) - (static_cast<double>(row[target]) - peak));
          }
        });
      }
      for (auto& t : pool)
        t.join();
    } else if (every_pass_rows != 0) {
      gpu_logits.insert(gpu_logits.end(), out.begin(), out.end());
      logit_rows += rows;
    } else if (last) {
      gpu_logits = std::move(out);
      logit_rows = rows;
    }
  }
  if (!nll_path.empty()) {
    std::ofstream file(nll_path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(nll.data()),
               static_cast<std::streamsize>(nll.size() * sizeof(float)));
    if (!file) {
      std::fprintf(stderr, "cannot write %s\n", nll_path.c_str());
      return 1;
    }
    const double total = std::accumulate(nll.begin(), nll.end(), 0.0);
    std::printf("nll %zu positions mean %.6f ppl %.4f\n", nll.size(),
                total / static_cast<double>(nll.size()),
                std::exp(total / static_cast<double>(nll.size())));
    return 0;
  }
  if (decode) {
    // Matched-token decode: feed a fixed continuation one token at a time
    // through the decode path and dump each step's logits.
    std::vector<float> row(c.vocab_size);
    std::size_t steps = 0;
    for (const auto t : continuation) {
      if (!executor->Forward(*session, std::span<const std::int32_t>(&t, 1), 1,
                             row.data(),
                             q::rocm::Executor::ForwardMode::kDecode, &error)) {
        std::fprintf(stderr, "decode failed: %s\n", error.c_str());
        return 1;
      }
      if (dump.is_open())
        dump.write(reinterpret_cast<const char*>(row.data()),
                   static_cast<std::streamsize>(row.size() * sizeof(float)));
      ++steps;
    }
    if (dump.is_open()) {
      dump.close();
      if (!dump) {
        std::fprintf(stderr, "cannot write logit dump %s\n", dump_path.c_str());
        return 1;
      }
    }
    if (!decode_ids_path.empty()) {
      std::ofstream ids(decode_ids_path, std::ios::binary);
      ids.write(reinterpret_cast<const char*>(continuation.data()),
                static_cast<std::streamsize>(continuation.size() *
                                             sizeof(continuation[0])));
      ids.close();
      if (!ids) {
        std::fprintf(stderr, "cannot write token IDs %s\n",
                     decode_ids_path.c_str());
        return 1;
      }
    }
    std::printf("decode steps %zu after %zu prompt tokens\n", steps,
                tokens.size());
    return 0;
  }
  if (dump.is_open()) {
    dump.write(reinterpret_cast<const char*>(gpu_logits.data()),
               static_cast<std::streamsize>(gpu_logits.size() * sizeof(float)));
    dump.flush();
    if (!dump) {
      std::fprintf(stderr, "cannot write logit dump %s\n", dump_path.c_str());
      return 1;
    }
    if (every_pass_rows != 0) {
      // Which rows the dump holds: f32_reference.py checks it against the
      // fixture, since another batch can give the same row count.
      // FNV-1a over the token ids' little-endian bytes: the fixture's
      // tokens.json must hold the same ids, not only the same count.
      std::uint64_t ids_hash = 0xCBF29CE484222325ULL;
      for (const std::int32_t id : tokens) {
        const auto bits = static_cast<std::uint32_t>(id);
        for (int byte = 0; byte < 4; ++byte) {
          ids_hash ^= (bits >> (8 * byte)) & 0xFFU;
          ids_hash *= 0x100000001B3ULL;
        }
      }
      std::ofstream meta(dump_path + ".json");
      meta << "{\"tokens\": " << tokens.size() << ", \"ids_fnv1a\": \""
           << std::hex << ids_hash << std::dec << "\", \"batch\": " << batch
           << ", \"rows_per_pass\": " << every_pass_rows
           << ", \"rows\": " << logit_rows << "}\n";
      if (!meta) {
        std::fprintf(stderr, "cannot write %s.json\n", dump_path.c_str());
        return 1;
      }
    }
  }

  if (reference) {
    q::ReferenceModel ref(*weights, ngram.get(),
                          static_cast<std::uint32_t>(tokens.size()));
    std::vector<float> ref_logits(c.vocab_size);
    const std::size_t first = tokens.size() - logit_rows;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (!ref.Step(tokens[i], ref_logits, {}, &error)) {
        std::fprintf(stderr, "reference failed: %s\n", error.c_str());
        return 1;
      }
      if (i < first) {
        continue;
      }
      const Stats st =
          Compare(ref_logits.data(),
                  gpu_logits.data() + (i - first) * c.vocab_size, c.vocab_size);
      std::printf("pos %3zu ref %6u gpu %6u %s  KL %.5f  max|d| %.3f\n", i,
                  st.argmax_a, st.argmax_b,
                  st.argmax_a == st.argmax_b ? "OK  " : "DIFF", st.kl,
                  st.max_abs);
    }
  }

  return 0;
}
