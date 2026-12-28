// Request LoRA on a real model (GUFO_DS41_MODEL or the first argument):
// every accepted projection takes its update, a removed adapter leaves stock
// logits, speculative and joint rows match single-token evaluation, and
// nonfinite logits fail only their own session.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/experimental/device_lora.hpp>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../engine.hpp"
#include "../runtime/model.h"
#include "../runtime/model_data_internal.h"
#include "../runtime/native_internal.h"
#include "tests/support/model_path.hpp"

namespace gufo::models::deepseek_v41_flash {
struct LoraTestAccess {
  static hip::DeviceLoraPlan& Plan(const Session& session) {
    auto* plan = ds41_decoder_lora(ds41_session_decoder(session.session_));
    if (plan == nullptr)
      throw std::runtime_error("the session has no adapter");
    return *plan;
  }
  static std::uint32_t Experts(const Model& model) {
    return model.engine_->weights->n_expert;
  }
};
}  // namespace gufo::models::deepseek_v41_flash

namespace {

using namespace gufo;
using namespace gufo::models::deepseek_v41_flash;
using Selection = std::shared_ptr<const ext::TextLoraSelection>;

void Check(bool ok, const std::string& why) {
  if (!ok)
    throw std::runtime_error(why);
}

struct Factor {
  std::string name;
  std::vector<std::uint64_t> dims;
};

// A projection's rank-r pair; experts > 1 makes an expert stack.
void AddPair(std::vector<Factor>& factors, const std::string& weight,
             std::uint64_t in, std::uint64_t out, std::uint64_t experts = 1,
             std::uint64_t rank = 1) {
  std::vector<std::uint64_t> a{in, rank}, b{rank, out};
  if (experts > 1) {
    a.push_back(experts);
    b.push_back(experts);
  }
  factors.push_back({weight + ".lora_a", a});
  factors.push_back({weight + ".lora_b", b});
}

// Writes a float32 adapter whose factors are small seeded normal values.
void WriteAdapter(const std::filesystem::path& path,
                  const std::vector<Factor>& factors) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  const auto put = [&](const auto value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    put(std::uint64_t{value.size()});
    file.write(value.data(), static_cast<std::streamsize>(value.size()));
  };
  const auto pad = [&] {
    while (file.tellp() % 32 != 0)
      file.put('\0');
  };
  file.write("GGUF", 4);
  put(std::uint32_t{3});
  put(std::uint64_t{factors.size()});
  put(std::uint64_t{3});
  for (const auto& [key, value] :
       {std::pair<std::string, std::string>{"general.type", "adapter"},
        {"general.architecture", "deepseek41"},
        {"adapter.type", "lora"}}) {
    text(key);
    put(std::uint32_t{8});  // string
    text(value);
  }
  std::uint64_t offset = 0;
  std::vector<std::uint64_t> counts;
  for (const auto& factor : factors) {
    text(factor.name);
    put(static_cast<std::uint32_t>(factor.dims.size()));
    std::uint64_t count = 1;
    for (const auto dim : factor.dims) {
      put(dim);
      count *= dim;
    }
    put(std::uint32_t{0});  // F32
    put(offset);
    counts.push_back(count);
    offset += (count * sizeof(float) + 31) / 32 * 32;
  }
  pad();
  std::mt19937 random(41);
  std::normal_distribution<float> normal(0.0F, 0.02F);
  for (const auto count : counts) {
    std::vector<float> values(count);
    std::ranges::generate(values, [&] { return normal(random); });
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(count * sizeof(float)));
    pad();
  }
}

Selection Select(const ext::TextLoraRegistration& file, float scale) {
  auto selection = std::make_shared<ext::TextLoraSelection>();
  ext::TextLoraTerm term{file.handle, scale, {}};
  term.multipliers.assign(file.ranks.size(), scale);
  selection->push_back(std::move(term));
  return selection;
}

void Install(Session& session, const Selection& selection) {
  if (session.InstallLora(selection))
    session.Invalidate();
}

std::vector<float> Logits(const Session& session) {
  std::string error;
  auto logits = session.CopyLogits(&error);
  Check(!logits.empty(), error);
  return logits;
}

std::vector<float> Prompt(Session& session, const std::vector<int>& prompt) {
  std::string error;
  session.BeginRequest();
  Check(session.Sync(prompt, &error), error);
  return Logits(session);
}

std::vector<int> Decode(Session& session, std::size_t count) {
  std::vector<int> tokens;
  std::string error;
  while (tokens.size() < count) {
    tokens.push_back(session.SelectNext(0.0F, nullptr));
    Check(session.Evaluate(tokens.back(), &error), error);
  }
  return tokens;
}

// One cycle of every session through the batch API, which verifies their rows
// jointly; returns which sessions failed on nonfinite logits.
std::vector<bool> Cycle(const Model& model, std::span<Session* const> sessions,
                        std::span<std::vector<int>> replies,
                        std::size_t count) {
  std::vector<SessionDsparkBatchItem> items;
  std::vector<std::vector<int>> emitted(sessions.size());
  const auto nonfinite = std::make_unique<bool[]>(sessions.size());
  // Pre-fill true to verify DsparkStepBatch clears it on finite cycles.
  std::fill_n(nonfinite.get(), sessions.size(), true);
  std::vector<std::size_t> at;
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    if (replies[i].size() >= count) {
      nonfinite[i] = false;
      continue;
    }
    at.push_back(i);
    items.push_back({.session = sessions[i],
                     .max_tokens = count - replies[i].size(),
                     .emitted = &emitted[i],
                     .nonfinite = &nonfinite[i]});
  }
  std::string error;
  Check(model.DsparkStepBatch(items, &error), error);
  for (const auto i : at)
    replies[i].insert(replies[i].end(), emitted[i].begin(), emitted[i].end());
  return std::vector<bool>(nonfinite.get(), nonfinite.get() + sessions.size());
}

// Corrupts the first checked row's first logit before the production check.
void Poison(const float* logits, std::uint32_t* flags, std::size_t rows,
            std::size_t vocab, hipStream_t stream) {
  Check(hipMemsetAsync(const_cast<float*>(logits), 0xff, sizeof(float),
                       stream) == hipSuccess,
        "poisoning the logits failed");
  hip::CheckLoraLogits(logits, flags, rows, vocab, stream);
}

void Run(const std::string& path, const std::filesystem::path& directory) {
  std::string error;
  const auto model = Model::Load(path, {.max_context = 1024}, &error);
  Check(model != nullptr, error);

  const auto bad = directory / "undeclared.gguf";
  std::vector<Factor> undeclared;
  AddPair(undeclared, "blk.0.attn_q_a.weight", 8, 8);
  WriteAdapter(bad, undeclared);
  try {
    (void)model->RegisterLora(bad.string());
    throw std::runtime_error("registered an undeclared projection");
  } catch (const std::invalid_argument& e) {
    Check(
        std::string(e.what()).find("has no declared site") != std::string::npos,
        e.what());
  }

  // Layer 1 has an Engram projection.
  const std::uint64_t experts = LoraTestAccess::Experts(*model);
  const std::vector<std::function<void(std::vector<Factor>&, std::uint64_t)>>
      projections{
          [](auto& f, std::uint64_t r) {
            AddPair(f, "blk.1.attn_output_b.weight", 8192, 5120, 1, r);
          },
          [](auto& f, std::uint64_t r) {
            AddPair(f, "blk.1.ffn_down_shexp.weight", 2304, 5120, 1, r);
          },
          [experts](auto& f, std::uint64_t r) {
            AddPair(f, "blk.1.ffn_down_exps.weight", 2304, 5120, experts, r);
          },
          [](auto& f, std::uint64_t r) {
            AddPair(f, "blk.1.engram_kv.weight", 6144, 25600, 1, r);
          },
      };
  std::vector<ext::TextLoraRegistration> files;
  std::vector<Factor> all, all_r8;
  for (std::size_t i = 0; i < projections.size(); ++i) {
    std::vector<Factor> factors;
    projections[i](factors, 1);
    projections[i](all, 1);
    projections[i](all_r8, 8);
    const auto file = directory / ("site" + std::to_string(i) + ".gguf");
    WriteAdapter(file, factors);
    files.push_back(model->RegisterLora(file.string()));
  }
  const auto file = directory / "all.gguf";
  WriteAdapter(file, all);
  files.push_back(model->RegisterLora(file.string()));
  // Rank 8 exercises SplitShrink/SplitExpand (lora_scratch) in decode and
  // TiledLowRankAdd (including F16 input on attn_output_b) in prefill.
  const auto file_r8 = directory / "all_r8.gguf";
  WriteAdapter(file_r8, all_r8);
  const auto r8 = model->RegisterLora(file_r8.string());

  std::vector<std::unique_ptr<Session>> sessions;
  for (int i = 0; i < 2; ++i) {
    sessions.push_back(
        model->CreateSession(core::SessionMode::kAutoregressive, 1024, &error));
    Check(sessions.back() != nullptr, error);
  }
  Check(model->FitExpertCache(), "the expert cache does not fit");
  Session& first = *sessions[0];
  Session& second = *sessions[1];

  // Repetitive, so that prompt lookup proposes blocks without a drafter.
  std::string text;
  for (int i = 0; i < 12; ++i)
    text += "def add(a, b):\n    return a + b\n\n";
  const auto prompt = model->Tokenize(text);
  const auto stock = Prompt(first, prompt);
  const auto stock_reply = Decode(first, 24);
  // One decode row after a stock prompt, taking `selection` alone: the
  // single-row paths must apply each update, not only prefill.
  const auto decode_step = [&](const Selection& selection) {
    first.Invalidate();
    (void)Prompt(first, prompt);
    (void)first.InstallLora(selection);
    Check(first.Evaluate(stock_reply.front(), &error), error);
    auto logits = Logits(first);
    first.Invalidate();
    return logits;
  };
  Install(first, nullptr);
  const auto stock_step = decode_step(nullptr);

  for (std::size_t i = 0; i < projections.size(); ++i) {
    const auto selection = Select(files[i], 1.0F);
    Check(first.InstallLora(selection), "a new selection reported no change");
    first.Invalidate();
    const auto adapted = Prompt(first, prompt);
    Check(adapted != stock,
          "projection " + std::to_string(i) + " took no update in prefill");
    Check(!first.InstallLora(Select(files[i], 1.0F)),
          "an equal selection reported a change");
    Check(Prompt(first, prompt) == adapted, "an equal selection lost state");
    Install(first, nullptr);
    Check(decode_step(selection) != stock_step,
          "projection " + std::to_string(i) + " took no update in decode");
    Install(first, nullptr);
  }

  const auto selection = Select(files.back(), 1.0F);
  Install(first, selection);
  (void)Prompt(first, prompt);
  const auto reply = Decode(first, 24);
  Install(second, selection);
  (void)Prompt(second, prompt);
  // The same two states decode together, in speculative cycles.
  first.Invalidate();
  (void)Prompt(first, prompt);
  Session* const pair[] = {&first, &second};
  std::vector<std::vector<int>> replies(2);
  while (replies[0].size() < 24 || replies[1].size() < 24)
    for (const bool failed : Cycle(*model, pair, replies, 24))
      Check(!failed, "finite logits reported as nonfinite");
  Check(replies[0] == reply && replies[1] == reply,
        "joint speculative rows differ from single-token evaluation");
  Check(first.DsparkStatistics().lookup_cycles > 0, "no speculative cycle ran");

  // Rank > 4: SplitShrink/SplitExpand in decode/joint and matrix tile in
  // prefill match single-token evaluation.
  const auto selection_r8 = Select(r8, 1.0F);
  Install(first, selection_r8);
  const auto adapted_r8 = Prompt(first, prompt);
  Check(adapted_r8 != stock, "rank-8 adapter took no update in prefill");
  const auto reply_r8 = Decode(first, 24);
  Install(second, selection_r8);
  (void)Prompt(second, prompt);
  first.Invalidate();
  (void)Prompt(first, prompt);
  replies.assign(2, {});
  while (replies[0].size() < 24 || replies[1].size() < 24)
    for (const bool failed : Cycle(*model, pair, replies, 24))
      Check(!failed, "rank-8 finite logits reported as nonfinite");
  Check(replies[0] == reply_r8 && replies[1] == reply_r8,
        "rank-8 joint speculative rows differ from single-token evaluation");

  // Different selections step in one batch call, each with its own weights.
  Install(first, selection);
  Install(second, nullptr);
  first.Invalidate();
  (void)Prompt(first, prompt);
  Check(Prompt(second, prompt) == stock, "a removed adapter changed stock");
  replies.assign(2, {});
  while (replies[0].size() < 24 || replies[1].size() < 24)
    (void)Cycle(*model, pair, replies, 24);
  Check(replies[0] == reply && replies[1] == stock_reply,
        "mixed selections changed a reply");

  // Nonfinite logits fail their own session; its neighbour goes on with its
  // full KV/compressor state preserved, including at an odd position where
  // ratio-2 compressor frontiers hold the previous token. Advance both
  // sessions through the plain warm-up steps until the next cycle runs a
  // speculative prompt-lookup block (m >= 2) at an odd position, then poison
  // the joint speculative cycle and compare the neighbour's full snapshot.
  std::vector<int> base_prompt = prompt;
  Install(first, selection);
  Install(second, selection);
  std::size_t pre_cycles = 0;
  std::size_t lookup_target = 0;
  std::vector<std::vector<int>> ref_replies(1);
  std::unique_ptr<SessionSnapshot> ref_snap;
  for (int parity = 0; parity < 2 && !ref_snap; ++parity) {
    if (parity == 1)
      base_prompt.push_back(reply[0]);
    second.Invalidate();
    (void)Prompt(second, base_prompt);
    ref_replies.assign(1, {});
    pre_cycles = 0;
    while (ref_replies[0].size() < 24) {
      const int pos_before = second.Position();
      const auto before_lookup = second.DsparkStatistics().lookup_cycles;
      // Cap each step to 4 new tokens (anchor + up to 3 copies) so single and
      // 2-session joint batches propose identical widths.
      const std::size_t step_target =
          std::min<std::size_t>(24, ref_replies[0].size() + 4);
      Check(!Cycle(*model, {&pair[1], 1}, ref_replies, step_target)[0],
            "reference cycle failed");
      if (second.DsparkStatistics().lookup_cycles > before_lookup) {
        if (pos_before % 2 == 1) {
          lookup_target = step_target;
          ref_snap = second.SaveSnapshot(&error);
          Check(ref_snap != nullptr, error);
        }
        break;
      }
      ++pre_cycles;
    }
  }
  Check(ref_snap != nullptr,
        "odd-position check did not find a speculative block at an odd pos");

  for (Session* session : pair) {
    session->Invalidate();
    (void)Prompt(*session, base_prompt);
  }
  replies.assign(2, {});
  for (std::size_t step = 0; step < pre_cycles; ++step) {
    const std::size_t step_target =
        std::min<std::size_t>(24, replies[1].size() + 4);
    for (const bool failed : Cycle(*model, pair, replies, step_target))
      Check(!failed, "warm-up cycle reported nonfinite");
  }
  Check(second.Position() % 2 == 1,
        "joint warm-up did not land on an odd position");
  LoraTestAccess::Plan(first).check_logits = Poison;
  const auto poisoned_cycle = Cycle(*model, pair, replies, lookup_target);
  Check(poisoned_cycle[0] && !poisoned_cycle[1] && first.NonfiniteLogits(),
        "nonfinite logits went unreported on the joint speculative cycle");
  const auto after_fallback = second.SaveSnapshot(&error);
  Check(after_fallback != nullptr, error);
  Check(std::ranges::equal(after_fallback->bytes(), ref_snap->bytes()),
        "joint nonfinite fallback corrupted the neighbour's decoder state");
  Check(replies[1] == ref_replies[0],
        "joint nonfinite fallback changed the neighbour's cycle");

  // Stale lora_nonfinite clears on early errors and on Invalidate().
  Check(!first.Evaluate(-1, &error) && !first.NonfiniteLogits(),
        "an early error kept a stale nonfinite flag");
  first.Invalidate();
  first.BeginRequest();
  Check(!first.Sync(prompt, &error) && first.NonfiniteLogits(),
        "a nonfinite prompt evaluation succeeded");
  first.Invalidate();
  Check(!first.NonfiniteLogits(),
        "Invalidate did not clear the nonfinite flag");
  LoraTestAccess::Plan(first).check_logits = hip::CheckLoraLogits;
  (void)Prompt(first, prompt);
  Check(!first.NonfiniteLogits() && Decode(first, 24) == reply,
        "the failed session did not recover");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model =
      argc > 1 ? std::string(argv[1])
               : gufo::testing::ModelPath(
                     "deepseek41/UD-IQ2_XXS/"
                     "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
                     "GUFO_DS41_MODEL")
                     .string();
  if (model.empty()) {
    std::cerr << "Set GUFO_MODELS_DIR, or GUFO_DS41_MODEL to the first shard, "
                 "to run this test.\n";
    return 77;
  }
  const auto directory =
      std::filesystem::temp_directory_path() /
      ("gufo-ds41-text-lora-" + std::to_string(std::random_device{}()));
  int status = 0;
  try {
    std::filesystem::create_directories(directory);
    Run(model, directory);
    std::cout << "DeepSeek V4.1 Flash text LoRA: ok\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    status = 1;
  }
  std::error_code ignored;
  std::filesystem::remove_all(directory, ignored);
  return status;
}
