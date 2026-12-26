#include "src/models/qwen3_asr/npu/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "gufo/ext/experimental/npu.hpp"
#include "gufo/ext/families/qwen/npu/qwen3_decoder.hpp"
#include "gufo/ext/families/qwen/npu/qwen3_prefill.hpp"
#include "gufo/ext/memory_need.hpp"
#include "src/models/qwen3_asr/config.hpp"
#include "src/models/qwen3_asr/loader.hpp"
#include "src/models/qwen3_asr/npu/audio_encoder.hpp"
#include "src/models/qwen3_asr/npu/audio_front.hpp"
#include "src/models/qwen3_asr/npu/drafts.hpp"
#include "src/models/qwen3_asr/tensor.hpp"

namespace gufo::models::qwen3_asr::npu {
namespace host = gufo::npu::host;

namespace {

constexpr std::size_t kMelBins = AudioFront::kMels,
                      kConvTime = AudioFront::kTimes;
constexpr std::size_t kHidden = AudioEncoderLayers::kHidden,
                      kOutput = AudioEncoderLayers::kOutput;
constexpr std::uint32_t kEndOfText = 151643, kImEnd = 151645;
// KV cache positions that the slots share: 0.9 GiB.
constexpr std::size_t kPositions = 8192;
// Drafting stops once the drafted tokens are this unlikely to all hold (-log
// p).
constexpr float kDoubt = 0.15f;
// With drafts on the CPU a pass starts once a slot has this many.
constexpr std::size_t kLeastDrafts = 1;

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

}  // namespace

struct Runtime::Impl {
  LoadResult model;
  gufo::npu::Device device;
  bool profile{std::getenv("GUFO_NPU_PROFILE") != nullptr};

  // Audio encoder.
  std::unique_ptr<AudioFront> front;
  std::mutex front_mutex;
  std::vector<std::uint16_t> positions;  // of a second's times, sinusoidal
  AudioEncoderLayers layers;

  // Text decoder.
  using Decoder = gufo::npu::Qwen3Decoder;
  const std::uint16_t* embed{};
  int vocabulary{};
  gufo::npu::Qwen3Prefill prefill;
  Decoder decoder;
  std::size_t capacity{};            // positions of a slot
  std::vector<std::size_t> lengths;  // of the slots
  std::unique_ptr<Drafts> drafts;    // made on the CPU, if it can

  const Tensor& Find(const std::string& name) const {
    const Tensor* t = model.store->Find(name);
    if (!t || t->dtype != DType::kBF16)
      throw std::runtime_error("Qwen3-ASR NPU: missing BF16 tensor " + name);
    return *t;
  }
  std::vector<float> Vector(const std::string& name) const {
    const Tensor& t = Find(name);
    std::vector<float> out(std::size_t(*t.NumElements()));
    host::Bf16ToFloat(reinterpret_cast<const std::uint16_t*>(t.data),
                      out.data(), out.size());
    return out;
  }
  // Everything the load takes on the NPU. The weights are packed into it after.
  void OpenPrograms(gufo::npu::Device& on) {
    layers = AudioEncoderLayers::Open(on, gufo::npu::FindDesign("qwen3aud"));
    decoder = Decoder::Open(on, gufo::npu::FindDesign("qwen3dec"),
                            {.head_rows = vocabulary,
                             .draft = true,
                             .capacity = int(capacity),
                             .sequences = int(lengths.size())});
    prefill =
        gufo::npu::Qwen3Prefill::Open(on, gufo::npu::FindDesign("qwen3pre"));
  }
  void Load(const std::string& root, std::size_t capacity_tokens) {
    model = LoadModelDirectory(root);
    if (!model.ok)
      throw std::runtime_error(model.error);
    const TextConfig& text = model.config.text;
    if (text.num_hidden_layers != std::uint32_t(Decoder::kLayers) ||
        text.hidden_size != std::uint32_t(Decoder::kHidden) ||
        text.num_attention_heads != std::uint32_t(Decoder::kHeads) ||
        text.num_key_value_heads != std::uint32_t(Decoder::kKvHeads) ||
        text.head_dim != std::uint32_t(Decoder::kHeadDim) ||
        text.intermediate_size != std::uint32_t(Decoder::kFfn) ||
        text.vocab_size > std::uint32_t(Decoder::kMaxHeadRows))
      throw std::runtime_error("Qwen3-ASR NPU: unsupported text decoder");
    vocabulary = int(text.vocab_size);
    capacity = std::min(capacity_tokens, std::size_t(Decoder::kMaxCapacity));
    lengths.assign(std::clamp<std::size_t>(kPositions / capacity, 1,
                                           std::size_t(Decoder::kSequences)),
                   0);
    auto counting = gufo::npu::Device::Counting();
    OpenPrograms(counting);
    gufo::ext::AnnounceNeed(
        {.npu_bytes = counting.counted_bytes() + gufo::npu::kDriverBytes,
         .error_bytes = gufo::ext::kCountedNeedErrorBytes});
    device = gufo::npu::Device::Open();
    OpenPrograms(device);
    const std::string a = "thinker.audio_tower.";
    for (std::size_t i = 0; i < kConvTime * kHidden; ++i) {
      const std::size_t half = kHidden / 2, f = i % half;
      const float phase = float(i / kHidden) *
                          std::exp(-9.210340371976184f / 511.0f * float(f));
      positions.push_back(host::FloatToBf16(
          i % kHidden < half ? std::sin(phase) : std::cos(phase)));
    }
    const auto bf = [&](const std::string& name) {
      return reinterpret_cast<const std::uint16_t*>(Find(name).data);
    };
    const auto pair = [&]<typename Part>(Part*, const std::string& name) {
      return Part{bf(a + name + ".weight"), bf(a + name + ".bias")};
    };
    using Layers = AudioEncoderLayers;
    constexpr auto kNorm = static_cast<Layers::Norm*>(nullptr);
    constexpr auto kLinear = static_cast<Layers::Linear*>(nullptr);
    constexpr auto kConvolution = static_cast<AudioFront::Part*>(nullptr);
    front = std::make_unique<AudioFront>(
        pair(kConvolution, "conv2d1"), pair(kConvolution, "conv2d2"),
        pair(kConvolution, "conv2d3"), bf(a + "conv_out.weight"));
    for (int l = 0; l < Layers::kLayers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      layers.SetLayer(l, {pair(kNorm, p + "self_attn_layer_norm"),
                          pair(kNorm, p + "final_layer_norm"),
                          pair(kLinear, p + "self_attn.q_proj"),
                          pair(kLinear, p + "self_attn.k_proj"),
                          pair(kLinear, p + "self_attn.v_proj"),
                          pair(kLinear, p + "self_attn.out_proj"),
                          pair(kLinear, p + "fc1"), pair(kLinear, p + "fc2")});
    }
    layers.SetProjections(pair(kNorm, "ln_post"), pair(kLinear, "proj1"),
                          pair(kLinear, "proj2"));

    embed = bf("thinker.model.embed_tokens.weight");
    for (int l = 0; l < Decoder::kLayers; ++l) {
      const std::string p = "thinker.model.layers." + std::to_string(l) + ".";
      const auto n1 = Vector(p + "input_layernorm.weight"),
                 n2 = Vector(p + "post_attention_layernorm.weight"),
                 qn = Vector(p + "self_attn.q_norm.weight"),
                 kn = Vector(p + "self_attn.k_norm.weight");
      const auto set = [&]<typename Layer>(Layer*) {
        return Layer{bf(p + "self_attn.q_proj.weight"),
                     bf(p + "self_attn.k_proj.weight"),
                     bf(p + "self_attn.v_proj.weight"),
                     bf(p + "self_attn.o_proj.weight"),
                     bf(p + "mlp.gate_proj.weight"),
                     bf(p + "mlp.up_proj.weight"),
                     bf(p + "mlp.down_proj.weight"),
                     n1.data(),
                     n2.data(),
                     qn.data(),
                     kn.data()};
      };
      decoder.SetLayer(l, set(static_cast<Decoder::Layer*>(nullptr)));
      prefill.SetLayer(
          l, set(static_cast<gufo::npu::Qwen3Prefill::Layer*>(nullptr)));
    }
    decoder.SetHead(bf("thinker.lm_head.weight"),
                    Vector("thinker.model.norm.weight").data());
    decoder.SetRopeTheta(text.rope_theta);
    prefill.SetRopeTheta(text.rope_theta);
    if (gufo::npu::Qwen3CpuDraft::Supported())
      drafts = std::make_unique<Drafts>(
          decoder, lengths.size(), capacity,
          [this](std::uint32_t token, float* out) { Embed(token, out); },
          &Stops);
    model.ReleaseHostPages();
  }

  // ---- Audio encoder ----------------------------------------------------

  // The CPU's part: the convolutions, [tokens][kHidden].
  std::vector<std::uint16_t> Front(std::span<const float> mel,
                                   std::size_t frames) {
    if (frames == 0 || mel.size() != kMelBins * frames)
      throw std::invalid_argument(
          "Qwen3-ASR log-mel tensor must have shape [128, frames]");
    std::vector<std::uint16_t> rows(AudioFront::Tokens(frames) * kHidden);
    const std::lock_guard lock(front_mutex);
    front->Run(mel, frames, [&](std::size_t token, int) {
      return rows.data() + token * kHidden;
    });
    return rows;
  }

  // The NPU's; returns the embeddings of `front`.
  std::vector<float> Encode(std::span<const std::uint16_t> front) {
    const auto t0 = Clock::now();
    const std::size_t tokens = front.size() / kHidden;
    if (tokens > std::size_t(layers.max_rows()))
      throw std::invalid_argument("Qwen3-ASR audio exceeds the NPU's encoder");
    for (std::size_t token = 0; token < tokens; ++token) {
      std::memcpy(layers.Addend(int(token), 0), front.data() + token * kHidden,
                  kHidden * sizeof(std::uint16_t));
      std::memcpy(layers.Addend(int(token), 1),
                  positions.data() + token % AudioFront::kTimes * kHidden,
                  kHidden * sizeof(std::uint16_t));
    }
    std::vector<float> embeddings(tokens * kOutput);
    layers.Run(int(tokens), embeddings.data());
    if (profile)
      std::fprintf(stderr, "qwen3-asr npu: encoder of %zu tokens %.1f ms\n",
                   tokens, Ms(t0));
    return embeddings;
  }

  // ---- Text decoder -----------------------------------------------------

  static constexpr std::size_t kRows = Decoder::kRows,
                               kWidth = Decoder::kHidden;

  void Embed(std::uint32_t token, float* out) const {
    if (token >= std::uint32_t(vocabulary))
      throw std::out_of_range("Qwen3-ASR token is out of range");
    host::Bf16ToFloat(embed + std::size_t(token) * kWidth, out, kWidth);
  }

  static bool Stops(std::uint32_t token) {
    return token == kEndOfText || token == kImEnd;
  }
  static void Check(const CancellationCheck& cancelled) {
    if (cancelled && cancelled())
      throw std::runtime_error("Qwen3-ASR transcription cancelled");
  }

  void Pass(const float* rows, std::span<const Decoder::Rows> parts,
            bool draft) {
    decoder.Start(rows, parts, {.draft = draft, .head_rows = vocabulary});
    decoder.Wait();
  }

  // The choice after a row, and its lead over the runner-up.
  static std::uint32_t Choice(const Decoder::Top& t, float* lead = nullptr) {
    if (t.id < 0)
      throw std::runtime_error("Qwen3-ASR decoder produced non-finite logits");
    if (lead)
      *lead = std::min(*lead, t.logit - t.second_logit);
    return std::uint32_t(t.id);
  }

  // One PrefillRequest as rows for the prefill or the decoder.
  struct Prompt {
    PrefillRequest* request;
    std::vector<float> rows;  // of the prompt and the tokens given after it
    std::size_t n{};          // of the prompt
    [[nodiscard]] std::span<const std::uint32_t> given() const {
      return request->draft_ids;
    }
  };

  Prompt Read(PrefillRequest& request) const {
    const auto prompt = request.prompt_ids, given = request.draft_ids;
    const std::size_t n = prompt.size();
    if (n == 0 || request.slot >= lengths.size() || n + given.size() > capacity)
      throw std::invalid_argument("Qwen3-ASR text prompt shape is invalid");
    Prompt p{&request, std::vector<float>((n + given.size()) * kWidth), n};
    std::size_t found = 0;
    for (std::size_t i = 0; i < n; ++i) {
      float* row = p.rows.data() + i * kWidth;
      if (prompt[i] != model.config.audio_token_id)
        Embed(prompt[i], row);
      else if (found++ < request.audio_tokens)
        std::memcpy(row, request.audio_embeddings_device + (found - 1) * kWidth,
                    kWidth * 4);
    }
    if (found != request.audio_tokens)
      throw std::invalid_argument(
          "Qwen3-ASR prompt/audio embedding count differs");
    for (std::size_t i = 0; i < given.size(); ++i)
      Embed(given[i], p.rows.data() + (n + i) * kWidth);
    return p;
  }

  // The choices after each prompt and after what is given of its text, while
  // that agrees with them, by the last states of a prefill of them all.
  void Choose(std::span<const Prompt> prompts) {
    constexpr std::size_t kMost = Drafts::kRows;
    std::vector<float> states(kMost * kWidth);
    std::array<Decoder::Top, kMost> tops;
    // How many choices of each prompt are asked for, and whether it needs more.
    std::vector<std::size_t> asked(prompts.size());
    std::vector<bool> open(prompts.size(), true);
    for (;;) {
      std::vector<std::pair<std::size_t, std::size_t>> batch;
      for (std::size_t s = 0; s < prompts.size(); ++s)
        while (open[s] && batch.size() < kMost &&
               asked[s] <= prompts[s].given().size()) {
          prefill.Hidden(s, int(prompts[s].n - 1 + asked[s]),
                         states.data() + batch.size() * kWidth);
          batch.emplace_back(s, asked[s]++);
        }
      if (batch.empty())
        return;
      drafts->Rank(states.data(), batch.size(), tops.data());
      for (std::size_t i = 0; i < batch.size(); ++i) {
        const auto [s, at] = batch[i];
        if (!open[s])
          continue;
        PrefixVerifyResult& result = prompts[s].request->result;
        const auto given = prompts[s].given();
        result.next_token = Choice(tops[i], &result.lead);
        open[s] = at < given.size() && result.next_token == given[at];
        result.accepted += open[s];
      }
    }
  }

  // Puts the first `at` positions of a prompt from the prefill into its slot.
  void HandOver(std::size_t s, const Prompt& p, std::size_t at) {
    decoder.WriteKv(int(p.request->slot), 0, int(at),
                    [&](int layer, int head, std::uint16_t* entries) {
                      prefill.Kv(s, layer, head, int(at), entries);
                    });
    lengths[p.request->slot] = at;
  }

  // Whether one dispatch takes all of a prompt and what is given after it: the
  // decoder is for the rest.
  [[nodiscard]] bool Whole(std::size_t tokens) const {
    return drafts && tokens <= std::size_t(prefill.max_rows());
  }

  void PrefillWhole(std::span<const Prompt> prompts) {
    std::vector<gufo::npu::Qwen3Prefill::Sequence> sequences;
    for (const Prompt& p : prompts)
      sequences.push_back({p.rows.data(), int(p.rows.size() / kWidth)});
    prefill.Run(sequences);
    Choose(prompts);
    for (std::size_t s = 0; s < prompts.size(); ++s) {
      const PrefillRequest& request = *prompts[s].request;
      HandOver(s, prompts[s], prompts[s].n + request.result.accepted);
      Follow(request.slot, lengths[request.slot], request.result.next_token);
    }
  }

  // All but the last row of the prompt on the prefill, as far as it goes, and
  // the rest on the decoder.
  void PrefillLong(const Prompt& p, const CancellationCheck& cancelled) {
    PrefixVerifyResult& result = p.request->result;
    const auto given = p.given();
    const std::size_t slot = p.request->slot;
    std::size_t at = std::min(p.n - 1, std::size_t(prefill.max_rows()));
    if (at > 0) {
      const gufo::npu::Qwen3Prefill::Sequence sequence{p.rows.data(), int(at)};
      prefill.Run({&sequence, 1});
      HandOver(0, p, at);
    }
    for (bool open = true; open;) {
      Check(cancelled);
      const std::size_t count = std::min(kRows, p.n + given.size() - at);
      const Decoder::Rows part{int(slot), int(at), int(count)};
      Pass(p.rows.data() + at * kWidth, {&part, 1}, false);
      for (std::size_t i = 0; i < count && open; ++i)
        if (++at >= p.n) {
          result.next_token = Choice(decoder.top(int(i)), &result.lead);
          open =
              at - p.n < given.size() && result.next_token == given[at - p.n];
          result.accepted += open;
        }
    }
    lengths[slot] = at;
    if (drafts)
      Follow(slot, at, result.next_token);
  }

  void Prefill(std::span<PrefillRequest* const> requests,
               const CancellationCheck& cancelled) {
    const auto t0 = Clock::now();
    std::vector<Prompt> prompts;
    std::size_t tokens = 0;
    for (PrefillRequest* request : requests) {
      request->result = {.lead = std::numeric_limits<float>::infinity(),
                         .settled = true};
      prompts.push_back(Read(*request));
      tokens += prompts.back().rows.size() / kWidth;
    }
    Check(cancelled);
    if (prompts.size() > 1 || Whole(tokens))
      PrefillWhole(prompts);
    else
      PrefillLong(prompts.front(), cancelled);
    if (profile)
      std::fprintf(
          stderr, "qwen3-asr npu: prefill of %zu prompts, %zu tokens %.1f ms\n",
          prompts.size(), tokens, Ms(t0));
  }

  // Consecutive rows of a slot as one part, from the slot's length on.
  std::vector<Decoder::Rows> Parts(std::span<const std::size_t> slots) const {
    std::vector<Decoder::Rows> parts;
    for (const std::size_t slot : slots) {
      if (!parts.empty() && parts.back().sequence == int(slot))
        ++parts.back().count;
      else
        parts.push_back({int(slot), int(lengths.at(slot)), 1});
    }
    return parts;
  }

  void Decode(std::span<const std::size_t> slots,
              std::span<const std::uint32_t> inputs,
              std::span<std::uint32_t> next) {
    std::vector<float> rows(slots.size() * kWidth);
    for (std::size_t i = 0; i < slots.size(); ++i)
      Embed(inputs[i], rows.data() + i * kWidth);
    const auto parts = Parts(slots);
    // With a row for each slot there are none for drafts.
    const bool ahead = drafts && parts.size() <= kRows / 2;
    const auto each = [&](auto body) {
      std::size_t first = 0;
      for (const Decoder::Rows& p : parts) {
        body(std::size_t(p.sequence), std::size_t(p.pos), first,
             std::size_t(p.count));
        first += std::size_t(p.count);
      }
    };
    if (ahead)
      each([&](std::size_t slot, std::size_t at, std::size_t first,
               std::size_t count) {
        drafts->Expect(slot, at, inputs.subspan(first, count));
        drafts->Follow(slot, at + count + kRows / parts.size() - 1);
      });
    Pass(rows.data(), parts, false);
    for (std::size_t i = 0; i < slots.size(); ++i) {
      next[i] = Choice(decoder.top(int(i)));
      ++lengths[slots[i]];
    }
    // Drafts go on from the first choice that the inputs lack.
    if (ahead)
      each([&](std::size_t slot, std::size_t at, std::size_t first,
               std::size_t count) {
        std::size_t held = 0;
        while (held + 1 < count &&
               next[first + held] == inputs[first + held + 1])
          ++held;
        Follow(slot, at + held + 1, next[first + held]);
      });
  }

  // The slot's next input token: the drafts for after it can go on, or begin.
  void Follow(std::size_t slot, std::size_t position, std::uint32_t token) {
    if (Stops(token)) {
      drafts->Leave(slot);
    } else {
      drafts->Expect(slot, position, {&token, 1});
      drafts->Follow(slot, position + kLeastDrafts);
    }
  }

  // A pass takes as long for eight rows as for one, so passes with the
  // decoder's draft weights, in half the time, propose tokens until one is in
  // doubt, for a pass over all of them to check.
  void DraftTokens(std::span<const std::size_t> slots,
                   std::span<const std::uint32_t> inputs, std::size_t count,
                   std::span<std::uint32_t> drafts,
                   std::span<std::size_t> drafted) {
    struct Row {
      std::size_t of;
      std::uint32_t token;
      float doubt;
    };
    std::vector<Row> active;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      active.push_back({i, inputs[i], 0});
      drafted[i] = 0;
    }
    std::vector<float> rows(slots.size() * kWidth);
    std::vector<Decoder::Rows> parts;
    for (std::size_t step = 0; step < count && !active.empty(); ++step) {
      parts.clear();
      for (std::size_t r = 0; r < active.size(); ++r) {
        const std::size_t slot = slots[active[r].of];
        parts.push_back({int(slot), int(lengths[slot] + step), 1});
        Embed(active[r].token, rows.data() + r * kWidth);
      }
      Pass(rows.data(), parts, true);
      std::size_t kept = 0;
      for (std::size_t r = 0; r < active.size(); ++r) {
        Row row = active[r];
        const Decoder::Top t = decoder.top(int(r));
        if (t.id < 0 || Stops(std::uint32_t(t.id)))
          continue;
        row.token = drafts[row.of * count + step] = std::uint32_t(t.id);
        ++drafted[row.of];
        // -log p of the best of two.
        row.doubt += std::log1p(std::exp(t.second_logit - t.logit));
        if (row.doubt < kDoubt)
          active[kept++] = row;
      }
      active.resize(kept);
    }
  }
};

namespace {

// Runs `body`; whether it threw nothing.
template<typename Body>
bool Guard(std::string* error, Body body) {
  try {
    body();
    return true;
  } catch (const std::exception& exception) {
    if (error)
      *error = exception.what();
    return false;
  }
}

}  // namespace

Runtime::Runtime() : impl_(std::make_unique<Impl>()) {}
Runtime::~Runtime() = default;

std::unique_ptr<Runtime> Runtime::Create(const std::string& model_root,
                                         std::size_t maximum_context_tokens) {
  std::unique_ptr<Runtime> r(new Runtime());
  r->impl_->Load(model_root, maximum_context_tokens);
  return r;
}

void Runtime::Expect() {
  impl_->device.Wake();
}

void Runtime::Prepare(LogMelFeatures* features, bool ahead) {
  const auto t0 = Clock::now();
  // A CPU at full load slows the NPU down.
  std::optional<host::SharePool> share;
  if (ahead)
    share.emplace(0, 4);
  features->prepared = impl_->Front(features->values, features->frames);
  features->values = {};
  if (impl_->profile)
    std::fprintf(stderr, "qwen3-asr npu: front of %zu frames %.1f ms\n",
                 features->frames, Ms(t0));
}

bool Runtime::EncodeDevice(const LogMelFeatures& features,
                           AudioEncoderDeviceOutput* output, std::string* error,
                           const CancellationCheck& is_cancelled) {
  return Guard(error, [&] {
    Impl::Check(is_cancelled);
    output->host =
        impl_->Encode(features.prepared.empty()
                          ? impl_->Front(features.values, features.frames)
                          : features.prepared);
    output->tokens = output->host.size() / Impl::kWidth;
    output->values = output->host.data();
  });
}

std::size_t Runtime::SlotCount() const noexcept {
  return impl_->lengths.size();
}

std::size_t Runtime::RowsPerStep() const noexcept {
  return Impl::kRows;
}

bool Runtime::PrefillAndVerifyPrefixDevice(
    std::size_t slot, std::span<const std::uint32_t> prompt_ids,
    const float* audio_embeddings, std::size_t audio_tokens,
    std::span<const std::uint32_t> draft_ids, PrefixVerifyResult* result,
    std::string* error, const CancellationCheck& is_cancelled) {
  PrefillRequest request{.slot = slot,
                         .prompt_ids = prompt_ids,
                         .audio_embeddings_device = audio_embeddings,
                         .audio_tokens = audio_tokens,
                         .draft_ids = draft_ids};
  PrefillTogether({&request, 1}, is_cancelled);
  *result = request.result;
  if (error != nullptr && !request.ok)
    *error = request.error;
  return request.ok;
}

std::size_t Runtime::PrefillsTogether(
    std::span<const std::size_t> tokens) const noexcept {
  std::array<int, kMaxBatchSlots> rows{};
  std::size_t n = 0;
  while (n < std::min(tokens.size(), rows.size()) && impl_->Whole(tokens[n])) {
    rows[n] = int(tokens[n]);
    ++n;
  }
  return std::max<std::size_t>(
      1, gufo::npu::Qwen3Prefill::Together(std::span(rows).first(n)));
}

void Runtime::PrefillTogether(std::span<PrefillRequest> requests,
                              const CancellationCheck& is_cancelled) {
  std::vector<PrefillRequest*> all;
  for (PrefillRequest& request : requests)
    all.push_back(&request);
  std::string error;
  const bool ok = Guard(&error, [&] { impl_->Prefill(all, is_cancelled); });
  for (PrefillRequest& request : requests) {
    request.ok = ok;
    request.error = error;
  }
}

bool Runtime::DecodeStepBatch(std::span<const std::size_t> slots,
                              std::span<const std::uint32_t> input_tokens,
                              std::span<std::uint32_t> next_tokens,
                              std::string* error,
                              const CancellationCheck& is_cancelled) {
  return Guard(error, [&] {
    Impl::Check(is_cancelled);
    impl_->Decode(slots, input_tokens, next_tokens);
  });
}

bool Runtime::ReserveDecodeSlot(std::size_t slot, std::size_t tokens,
                                std::string* error) {
  return Guard(error, [&] {
    if (impl_->lengths.at(slot) + tokens > impl_->capacity)
      throw std::length_error("Qwen3-ASR NPU context capacity exceeded");
  });
}

bool Runtime::Draft(std::span<const std::size_t> slots,
                    std::span<const std::uint32_t> input_tokens,
                    std::size_t count, std::span<std::uint32_t> drafts,
                    std::span<std::size_t> lengths, std::string* error) {
  return Guard(error, [&] {
    if (!impl_->drafts)
      return impl_->DraftTokens(slots, input_tokens, count, drafts, lengths);
    for (std::size_t i = 0; i < slots.size(); ++i) {
      impl_->drafts->Expect(slots[i], impl_->lengths.at(slots[i]),
                            input_tokens.subspan(i, 1));
      lengths[i] = impl_->drafts->Take(slots[i], kLeastDrafts, count,
                                       drafts.data() + i * count);
    }
  });
}

void Runtime::RewindSlot(std::size_t slot, std::size_t tokens) {
  impl_->lengths.at(slot) -= tokens;
}

std::size_t Runtime::VocabSize() const noexcept {
  return std::size_t(impl_->vocabulary);
}

std::size_t Runtime::PromptRows() const noexcept {
  return std::size_t(impl_->prefill.max_rows()) + 1;
}

}  // namespace gufo::models::qwen3_asr::npu
