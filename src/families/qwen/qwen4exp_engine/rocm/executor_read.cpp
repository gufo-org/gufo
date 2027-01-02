// Copied tokens verified as a prompt pass (Executor::ReadCopies).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {
constexpr std::size_t kKept = QWEN4EXP_MMQ_SCREEN_KEPT;
constexpr std::uint32_t kNoRow = 0xFFFFFFFFU;
}  // namespace

struct Executor::CopyRead {
  ~CopyRead() {
    (void)hipFree(inputs);
    (void)hipHostFree(kept_host);
    (void)hipHostFree(selections_host);
    (void)hipFree(state);
    (void)hipFree(rows);
  }
  /// Every recurrent layer's state and history, then the PLE history.
  float* state{nullptr};
  /// The pass's head inputs: any row's full logits can still be computed.
  std::uint8_t* inputs{nullptr};
  qwen4exp_mmq_screen_entry* kept_host{nullptr};
  qwen4exp_mmq_screen_entry* kept{nullptr};
  qwen4exp_mmq_screen_selection* selections_host{nullptr};
  qwen4exp_mmq_screen_selection* selections{nullptr};
  std::array<std::size_t, kReadRows> used{};
  /// The pass's input rows of every recurrent layer, then its normed PLE rows:
  /// what KeepCopies replays. Attention layers need nothing, since their keys
  /// and values stay where the pass wrote them.
  float* rows{nullptr};
  /// Where the session stood before the pass, and what the pass read.
  std::uint32_t position{0};
  std::uint32_t blocks{0};
  NgramHistory ngram;
  std::vector<std::int32_t> tokens;
};

std::uint32_t Executor::max_read_rows() const noexcept {
  return screen_scratch_ == nullptr || !dflash2() || has_mtp() ||
                 pair_.scratch.res != nullptr
             ? 0
             : std::min({kReadRows, narrow_batch_, read_rows_cap_});
}

bool Executor::MayReadCopies(const Session& session) const {
  return !between_layers_ && !session.mtp_enabled_ && !session.lora_ &&
         !prompt_layer_hook_ && !reduce_output_hook_ &&
         session.position_ >= session.VisionLayout().PrefixLength();
}

std::uint32_t Executor::max_read_rows(const Session& session) const {
  return MayReadCopies(session) ? max_read_rows() : 0;
}

std::size_t Executor::CopyReadBytes() const {
  const auto& c = config();
  const auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  const auto ple = c.ple_layer >= 0 ? c.HcDim() : 0;
  return max_read_rows() == 0
             ? 0
             : MutableBytes() + ScreenInputBytes(kReadRows) +
                   kReadRows * ((linear * c.hidden_size + ple) * sizeof(float) +
                                kKept * sizeof(qwen4exp_mmq_screen_entry) +
                                sizeof(qwen4exp_mmq_screen_selection));
}

bool Executor::ReserveCopyRead(Session& session) const {
  const auto allocate = [&] {
    if (session.screen_inputs_ == nullptr &&
        hip::AllocateDevice(&session.screen_inputs_,
                            ScreenInputBytes(kScreenRows)) != hipSuccess) {
      session.screen_inputs_ = nullptr;
      return false;
    }
    if (copy_read_)
      return true;
    auto read = std::make_shared<CopyRead>();
    constexpr unsigned kShared = hipHostMallocMapped | hipHostMallocCoherent;
    const auto pinned = [&](auto** host, auto** device, std::size_t count) {
      return hipHostMalloc(reinterpret_cast<void**>(host),
                           count * sizeof(**host), kShared) == hipSuccess &&
             hipHostGetDevicePointer(reinterpret_cast<void**>(device), *host,
                                     0) == hipSuccess;
    };
    if (!pinned(&read->kept_host, &read->kept, kReadRows * kKept) ||
        !pinned(&read->selections_host, &read->selections, kReadRows) ||
        hip::AllocateDevice(&read->state, MutableBytes()) != hipSuccess ||
        hip::AllocateDevice(&read->inputs, ScreenInputBytes(kReadRows)) !=
            hipSuccess ||
        hip::AllocateDevice(&read->rows, ReadRowBytes(session) * kReadRows) !=
            hipSuccess)
      return false;
    read->used.fill(kKept);
    copy_read_ = std::move(read);
    return true;
  };
  if (allocate())
    return true;
  std::fprintf(stderr,
               "qwen4exp: no memory to read copied text as a prompt; copies "
               "are verified %u rows at a time\n",
               std::max(max_copy_rows(), max_verify()));
  read_rows_cap_ = 0;
  return false;
}

std::size_t Executor::RecurrentFloats(const Session& session) const {
  const auto& c = config();
  const MixerHeads& heads = trunk_heads();
  std::size_t floats = 0;
  for (const auto& l : session.linear_)
    if (l.state != nullptr)
      floats += std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels() +
                std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  return floats;
}

std::size_t Executor::ReadRowBytes(const Session& session) const {
  const auto& c = config();
  const auto recurrent = static_cast<std::size_t>(std::ranges::count_if(
      session.linear_, [](const auto& l) { return l.state != nullptr; }));
  return (recurrent * c.hidden_size +
          (session.ple_history_ != nullptr ? c.HcDim() : 0)) *
         sizeof(float);
}

float* Executor::ReadInputRows(const Session& session, std::size_t il) const {
  const auto before = static_cast<std::size_t>(
      std::count_if(session.linear_.begin(),
                    session.linear_.begin() + static_cast<std::ptrdiff_t>(il),
                    [](const auto& l) { return l.state != nullptr; }));
  return copy_read_->rows + before * kReadRows * config().hidden_size;
}

bool Executor::KeepReadRows(const Session& session, std::size_t il,
                            const float* rows, std::uint32_t n,
                            std::string* error) const {
  const std::size_t cols =
      il < session.linear_.size() ? config().hidden_size : config().HcDim();
  if (n != copy_read_->tokens.size()) {
    AssignError(error, "a copy read has to be one pass");
    return false;
  }
  return Check(
      hipMemcpyAsync(ReadInputRows(session, il), rows, n * cols * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
      "input rows of copied tokens", error);
}

bool Executor::MoveReadState(Session& session, bool save,
                             std::string* error) const {
  const auto& c = config();
  const MixerHeads& heads = trunk_heads();
  const auto conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const auto recurrent =
      std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  float* kept = copy_read_->state;
  const auto move = [&](float* live, std::size_t floats) {
    const bool ok = Check(hipMemcpyAsync(save ? kept : live, save ? live : kept,
                                         floats * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream_),
                          "state before copied tokens", error);
    kept += floats;
    return ok;
  };
  for (auto& l : session.linear_)
    if (l.state != nullptr &&
        (!move(l.conv_state, conv) || !move(l.state, recurrent)))
      return false;
  return session.ple_history_ == nullptr ||
         move(session.ple_history_,
              std::size_t{c.PleConvHistory()} * c.HcDim());
}

bool Executor::ScreenCopies(const HiddenRows& rows, std::string* error) const {
  const auto& head = model_->output();
  const bool bf16 = !model_->output_bf16().empty();
  const int k = static_cast<int>(head.cols);
  std::uint8_t* const inputs = copy_read_->inputs;
  if (bf16 ? !Check(
                 hipMemcpyAsync(inputs, rows.data, ScreenInputBytes(rows.rows),
                                hipMemcpyDeviceToDevice, stream_),
                 "copied rows", error)
           : qwen4exp_mmq_quantize_q8_1(rows.data, inputs,
                                        static_cast<int>(rows.rows), k,
                                        stream_) != 0) {
    AssignError(error, "copied rows were not quantized");
    return false;
  }
  // s_.logits holds a launch's bounds.
  const auto step = std::min(kScreenRows, HeadRowCapacity());
  for (std::uint32_t first = 0; first < rows.rows; first += step) {
    const int n = static_cast<int>(std::min(step, rows.rows - first));
    const auto launch = [&](auto screen, const auto* x) {
      return screen(model_->target_head().data, model_->head_sketch(), x,
                    s_.logits, screen_scratch_, static_cast<int>(head.rows), n,
                    k, copy_read_->selections + first, screen_masks_,
                    copy_read_->kept + first * kKept, stream_, nullptr);
    };
    const void* input = inputs + first * ScreenInputBytes(1);
    if ((bf16 ? launch(qwen4exp_mmq_bf16_screen_head,
                       static_cast<const float*>(input))
              : launch(model_->output_q6k().empty()
                           ? qwen4exp_mmq_q8_0p_screen_head_preq
                           : qwen4exp_mmq_q6_Kp_screen_head_preq,
                       input)) != 0) {
      AssignError(error, "screened head failed on copied rows");
      return false;
    }
  }
  return true;
}

bool Executor::StartCopyRead(Session& session,
                             std::span<const std::int32_t> tokens,
                             std::string* error) const {
  if (!MaterializeGdn(session, error) || !MoveReadState(session, true, error))
    return false;
  auto& read = *copy_read_;
  read.position = session.position_;
  read.blocks = session.blocks_;
  read.ngram = session.ngram_;
  read.tokens.assign(tokens.begin(), tokens.end());
  return true;
}

bool Executor::ReadCopies(Session& session,
                          std::span<const std::int32_t> tokens,
                          const ScreenPlan& plan, std::string* error) const {
  const auto n = tokens.size();
  if (n == 0 || n > max_read_rows(session) || plan.rows.size() != n ||
      !copy_read_ || session.screen_inputs_ == nullptr) {
    AssignError(error, "invalid copy read");
    return false;
  }
  auto& read = *copy_read_;
  session.read_pass_ = 0;
  if (!StartCopyRead(session, tokens, error))
    return false;
  // The penalized tokens are this pass's only mask, in the first slot.
  ++screen_plans_;
  if (!plan.quiet.empty()) {
    const std::size_t vocab = config().vocab_size;
    std::fill_n(screen_masks_host_, (vocab + 31) / 32, 0U);
    for (const auto token : plan.quiet) {
      if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
        AssignError(error, "token out of range");
        return false;
      }
      screen_masks_host_[token / 32] |= 1U << (token % 32);
    }
    if (!UploadScreenMask(0, error))
      return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto& row = plan.rows[i];
    read.selections_host[i] = {row.top, plan.quiet.empty() ? -1 : 0, -1,
                               row.span, plan.penalty};
    std::fill_n(read.kept_host + i * kKept, read.used[i],
                qwen4exp_mmq_screen_entry{kNoRow, 0});
    read.used[i] = kKept;
  }
  struct Reading {
    bool& on;
    ~Reading() { on = false; }
  } reading{reading_copies_};
  reading_copies_ = true;
  const HiddenSink screen = [&](const HiddenRows& rows, std::string* message) {
    return ScreenCopies(rows, message);
  };
  if (!Forward(session, tokens, 0, nullptr, ForwardMode::kPrefill, error, {},
               {}, nullptr, &screen))
    return false;
  session.screen_pass_ = session.read_pass_ = ++screen_passes_;
  return true;
}

ScreenedRow Executor::ReadCopiedRow(std::uint32_t row) const {
  if (!copy_read_ || row >= kReadRows)
    return {};
  return KeptRow(copy_read_->kept_host + row * kKept, &copy_read_->used[row]);
}

const void* Executor::ReadInput(const Session& session, std::uint64_t pass,
                                std::uint32_t row) const {
  return pass != 0 && session.read_pass_ == pass && row < kReadRows
             ? copy_read_->inputs + row * ScreenInputBytes(1)
             : nullptr;
}

bool Executor::KeepCopies(Session& session, std::uint32_t keep,
                          std::string* error) const {
  const auto& c = config();
  auto& read = *copy_read_;
  if (keep == 0 || keep > read.tokens.size()) {
    AssignError(error, "kept rows outside the copy read");
    return false;
  }
  // The last kept row is the session's from here on; the others go.
  if (session.read_pass_ != 0) {
    session.read_pass_ = 0;
    if (!Check(hipMemcpyAsync(session.screen_inputs_,
                              read.inputs + (keep - 1) * ScreenInputBytes(1),
                              ScreenInputBytes(1), hipMemcpyDeviceToDevice,
                              stream_),
               "last copied row", error))
      return false;
  }
  if (keep == read.tokens.size())
    return Check(Synchronize(stream_), "kept copies", error);
  const auto end = read.position + keep;
  const auto blocks =
      c.compress_ratio == 0 ? session.blocks_ : end / c.compress_ratio;
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(false, end, session.position_,
                                             std::min(session.blocks_, blocks),
                                             session.blocks_);
  // The recurrences run again over the kept rows from where they started,
  // with a prompt's arithmetic; nothing else of the pass is repeated.
  if (!MoveReadState(session, false, error))
    return false;
  const PrefillPhase phase(true);
  const auto& layers = model_->layers();
  half_src_ = nullptr;
  for (std::size_t il = 0; il < session.linear_.size(); ++il)
    if (session.linear_[il].state != nullptr &&
        !LinearAttention(layers[il], session.linear_[il],
                         ReadInputRows(session, il), s_.block_out, keep, false,
                         error, false, false))
      return false;
  half_src_ = nullptr;
  if (session.ple_history_ != nullptr) {
    // MoveReadState left the history of before the pass in place, and its
    // copy at the end of the saved state.
    const auto* before = copy_read_->state + RecurrentFloats(session);
    HistoryPrefix(ReadInputRows(session, session.linear_.size()), c.HcDim(),
                  before, session.ple_history_, keep, c.HcDim(),
                  c.PleConvHistory(), stream_);
  }
  session.ngram_ = read.ngram;
  std::vector<std::uint32_t> hashed(std::size_t{keep} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, session.ngram_, std::span(read.tokens).first(keep),
                  hashed);
  ++session.mutation_epoch_;
  session.position_ = end;
  session.blocks_ = std::min(session.blocks_, blocks);
  // A cache capture copies the state on its own stream.
  return Check(hipGetLastError(), "kept copies", error) &&
         Check(Synchronize(stream_), "kept copies", error);
}

}  // namespace gufo::models::qwen4exp::rocm
