// The screened output head (qwen4exp_mmq_*_screen_head_preq): its selections
// and row masks, the rows it returns, and the full logits of any of them.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <mutex>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/runtime/hip/buffer_sink.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {
/// The row field of an entry the last launch did not write.
constexpr std::uint32_t kNoRow = 0xFFFFFFFFU;
constexpr std::size_t kKeptEntries = QWEN4EXP_MMQ_SCREEN_KEPT;
/// Mask slots: each session's quiet tokens, then grammar masks.
constexpr std::size_t kQuietSlots = kScreenRows;

/// Largest first, equal ones by token.
void SortEntries(std::vector<sampling::LogitCandidate>& entries) {
  std::ranges::sort(entries, [](const auto& a, const auto& b) {
    return a.value > b.value || (a.value == b.value && a.token < b.token);
  });
}
}  // namespace

/// Head rows named by the host and their logits, in mapped memory.
struct Executor::ScreenList {
  std::array<std::int32_t, kKeptEntries> tokens;
  std::array<float, kKeptEntries> logits;
};

bool Executor::AllocateScreen(hip::BufferSink& sink) {
  const std::size_t vocab = config().vocab_size;
  // Zeroed once; every screened head leaves the words zero again.
  screen_scratch_ =
      sink.Take<std::uint8_t>(qwen4exp_mmq_q8_0p_screen_scratch_bytes());
  screen_row_ = sink.Take<float>(vocab);
  const std::size_t words =
      (kQuietSlots + screen_slots_.size()) * ((vocab + 31) / 32);
  screen_masks_ = sink.Take<unsigned>(words);
  constexpr std::size_t kEntries = kScreenRows * kKeptEntries;
  constexpr unsigned kShared = hipHostMallocMapped | hipHostMallocCoherent;
  if (!sink.Pinned(&screen_masks_host_, words * sizeof(unsigned),
                   "pinned screen masks") ||
      !sink.Pinned(&screen_kept_host_, kEntries * sizeof(*screen_kept_host_),
                   "pinned screened rows", kShared) ||
      !sink.Mapped(&screen_kept_, screen_kept_host_, "mapped screened rows") ||
      !sink.Pinned(&screen_list_host_, sizeof(ScreenList),
                   "pinned head row list", kShared) ||
      !sink.Mapped(&screen_list_, screen_list_host_, "mapped head row list"))
    return false;
  screen_used_.fill(kKeptEntries);
  return true;
}

bool Executor::UploadScreenMask(std::size_t slot, std::string* error) const {
  const std::size_t words = (std::size_t{config().vocab_size} + 31) / 32;
  return Check(
      hipMemcpyAsync(screen_masks_ + slot * words,
                     screen_masks_host_ + slot * words,
                     words * sizeof(unsigned), hipMemcpyHostToDevice, stream_),
      "screen mask upload", error);
}

bool Executor::PrepareScreen(std::span<const ScreenItem> items,
                             qwen4exp_mmq_screen_selection* selections,
                             std::string* error) const {
  const std::uint32_t vocab = config().vocab_size;
  const std::size_t words = (std::size_t{vocab} + 31) / 32;
  ++screen_plans_;
  screen_copies_.clear();
  std::uint32_t first = 0;
  for (std::size_t quiet = 0; quiet < items.size(); ++quiet) {
    auto& session = *items[quiet].session;
    const auto& plan = *items[quiet].plan;
    if (session.screen_inputs_ == nullptr &&
        !Check(hip::AllocateDevice(&session.screen_inputs_,
                                   ScreenInputBytes(kScreenRows)),
               "screened head inputs", error))
      return false;
    const auto rows = static_cast<std::uint32_t>(plan.rows.size());
    screen_copies_.push_back({session.screen_inputs_, first, rows});
    // The masks are stream-ordered before the pass, whose graph reads them.
    if (!plan.quiet.empty()) {
      auto* staged = screen_masks_host_ + quiet * words;
      std::fill_n(staged, words, 0U);
      for (const auto token : plan.quiet) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) {
          AssignError(error, "token out of range");
          return false;
        }
        staged[token / 32] |= 1U << (token % 32);
      }
      if (!UploadScreenMask(quiet, error))
        return false;
    }
    const std::int32_t slot =
        plan.quiet.empty() ? -1 : static_cast<std::int32_t>(quiet);
    for (const auto& row : plan.rows)
      if (!PrepareScreenRow(first++, row, slot, plan.penalty, selections,
                            error))
        return false;
  }
  return true;
}

void Executor::FinishScreen(std::span<const ScreenItem> items) const {
  ++screen_passes_;
  screened_rows_ = 0;
  for (const auto& item : items) {
    item.session->screen_pass_ = screen_passes_;
    screened_rows_ += static_cast<std::uint32_t>(item.plan->rows.size());
  }
}

bool Executor::PrepareScreenRow(std::uint32_t i, const ScreenPlan::Row& row,
                                std::int32_t quiet, float penalty,
                                qwen4exp_mmq_screen_selection* selections,
                                std::string* error) const {
  const std::size_t words = (std::size_t{config().vocab_size} + 31) / 32;
  auto& selection = selections[i];
  selection = {row.top, quiet, -1, row.span, penalty};
  screen_allowed_[i] = row.allowed;
  if (row.allowed != nullptr) {
    auto slot =
        std::ranges::find(screen_slots_, row.allowed, &ScreenSlot::mask);
    if (slot == screen_slots_.end()) {
      // More slots than a pass has rows: the oldest is not one of its.
      slot = std::ranges::min_element(screen_slots_, {}, &ScreenSlot::used);
      const auto index =
          kQuietSlots + static_cast<std::size_t>(slot - screen_slots_.begin());
      const auto count = std::min(row.allowed->words.size(), words);
      auto* staged = screen_masks_host_ + index * words;
      std::copy_n(row.allowed->words.begin(), count, staged);
      std::fill(staged + count, staged + words, 0U);
      slot->mask = nullptr;
      if (!UploadScreenMask(index, error))
        return false;
      slot->mask = row.allowed;
    }
    slot->used = screen_plans_;
    selection.allowed = static_cast<std::int32_t>(
        kQuietSlots + static_cast<std::size_t>(slot - screen_slots_.begin()));
  }
  // The launch leaves the entries it does not need as they are.
  auto* kept = screen_kept_host_ + i * kKeptEntries;
  std::fill_n(kept, screen_used_[i], qwen4exp_mmq_screen_entry{kNoRow, 0});
  screen_used_[i] = kKeptEntries;
  return true;
}

std::size_t Executor::ScreenInputBytes(std::uint32_t rows) const {
  const std::uint32_t cols = model_->output().cols;
  return model_->output_bf16().empty()
             ? qwen4exp_mmq_q8_1_bytes(static_cast<int>(rows),
                                       static_cast<int>(cols))
             : std::size_t{rows} * cols * sizeof(float);
}

bool Executor::ScreenedHead(std::uint32_t rows, float* bounds,
                            std::string* error) const {
  // The vector route Dense takes: the same input rows, kept for FullHeadRow.
  const auto& head = model_->output();
  const bool bf16 = !model_->output_bf16().empty();
  const void* input = s_.mixed;
  if (rows > kScreenRows || MatrixRows(rows))
    return false;
  if (!bf16) {
    Q8Input q;
    if (!Quantize(s_.mixed, rows, head.cols, &q, error))
      return false;
    input = q.data;
  }
  if (input == nullptr) {
    AssignError(error, "screened head outside the vector route");
    return false;
  }
  const int n = static_cast<int>(rows);
  const int k = static_cast<int>(head.cols);
  const std::size_t stride = ScreenInputBytes(1);
  for (const auto& copy : screen_copies_)
    if (!Check(hipMemcpyAsync(
                   copy.to,
                   static_cast<const std::uint8_t*>(input) + copy.row * stride,
                   copy.rows * stride, hipMemcpyDeviceToDevice, stream_),
               "screened head inputs", error))
      return false;
  qwen4exp_mmq_progress* const progress =
      model_->head_sketch() != nullptr ? TrackLaunch() : nullptr;
  const auto launch = [&](auto screen, const auto* x) {
    return screen(model_->target_head().data, model_->head_sketch(), x, bounds,
                  screen_scratch_, static_cast<int>(head.rows), n, k,
                  screen_selections_, screen_masks_, screen_kept_, stream_,
                  progress) == 0;
  };
  if (bf16 ? launch(qwen4exp_mmq_bf16_screen_head, s_.mixed)
           : launch(model_->output_q6k().empty()
                        ? qwen4exp_mmq_q8_0p_screen_head_preq
                        : qwen4exp_mmq_q6_Kp_screen_head_preq,
                    input)) {
    // The screen scans the first of the sketch's two codes, and the launches
    // behind it leave DRAM time for the start of the next step.
    TrackedReads(
        progress, model_->head_sketch(),
        qwen4exp_mmq_head_sketch_bytes(static_cast<int>(head.rows), k) / 2);
    if (progress != nullptr && step_started_ != 0) {
      const PrefetchRanges start = StepStart(0, step_started_);
      for (int i = 0; i < start.count; ++i)
        step_reader_.Reads(start.data[i], start.bytes[i]);
    }
    return true;
  }
  AssignError(error, "screened head failed");
  return false;
}

/// One kept row; `written` receives how many entries the host has to clear.
ScreenedRow Executor::KeptRow(const qwen4exp_mmq_screen_entry* kept,
                              std::size_t* written) {
  ScreenedRow result;
  if (kept[0].row == kNoRow)
    return result;
  std::size_t used = 1;
  while (used < kKeptEntries && kept[used].row != kNoRow)
    ++used;
  *written = used;
  result.threshold = kept[0].value;
  result.complete = used < kKeptEntries;
  result.entries.reserve(used - 1);
  for (std::size_t i = 1; i < used; ++i)
    result.entries.push_back({kept[i].row, kept[i].value});
  SortEntries(result.entries);
  return result;
}

ScreenedRow Executor::ReadScreenedRow(std::uint32_t row) const {
  if (row >= screen_used_.size())
    return {};
  auto result =
      KeptRow(screen_kept_host_ + row * kKeptEntries, &screen_used_[row]);
  if (result.complete || !result.entries.empty())
    result.allowed = screen_allowed_[row];
  return result;
}

bool Executor::ScreenedHeadRow(const void* input, float* out,
                               hipStream_t stream, std::string* error) const {
  const auto& head = model_->target_head();
  if (!model_->output_bf16().empty()) {
    HeadBF16(static_cast<const float*>(input), out, 1, stream);
    return true;
  }
  const auto project = model_->output_q6k().empty()
                           ? qwen4exp_mmq_q8_0p_dense_vec_preq
                           : qwen4exp_mmq_q6_Kp_head_preq;
  if (project(head.data, input, out, static_cast<int>(head.rows), 1,
              static_cast<int>(head.cols), stream) == 0)
    return true;
  AssignError(error, "output head projection failed");
  return false;
}

const void* Executor::ScreenedInput(const Session& session, std::uint64_t pass,
                                    std::uint32_t row) const {
  if (const auto* read = ReadInput(session, pass, row))
    return read;
  if (pass == 0 || session.screen_pass_ != pass || row >= kScreenRows ||
      session.screen_inputs_ == nullptr || screen_row_ == nullptr)
    return nullptr;
  return static_cast<const std::uint8_t*>(session.screen_inputs_) +
         row * ScreenInputBytes(1);
}

ScreenedRow Executor::ReadAllowedRow(
    const Session& session, std::uint64_t pass, std::uint32_t row,
    std::shared_ptr<const sampling::TokenBitmask> mask) const {
  ScreenedRow result;
  const void* input = ScreenedInput(session, pass, row);
  if (input == nullptr || mask == nullptr)
    return result;
  const auto& head = model_->output();
  std::size_t count = 0;
  for (const auto word : mask->words)
    count += static_cast<std::size_t>(std::popcount(word));
  if (count == 0 || count > kKeptEntries || mask->words.size() * 32 > head.rows)
    return result;
  // Beside the execution stream, as in FullHeadRow.
  const std::lock_guard lock(screen_row_mutex_);
  std::size_t listed = 0;
  for (std::size_t w = 0; w < mask->words.size(); ++w)
    for (auto bits = mask->words[w]; bits != 0; bits &= bits - 1)
      screen_list_host_->tokens[listed++] =
          static_cast<std::int32_t>(32 * w) + std::countr_zero(bits);
  const auto project = [&](auto rows, const auto* x) {
    return rows(model_->target_head().data, x, static_cast<int>(head.rows),
                static_cast<int>(head.cols), screen_list_->tokens.data(),
                static_cast<int>(count), screen_list_->logits.data(),
                beside_stream_);
  };
  if ((!model_->output_bf16().empty()
           ? project(qwen4exp_mmq_bf16_head_rows,
                     static_cast<const float*>(input))
           : project(model_->output_q6k().empty()
                         ? qwen4exp_mmq_q8_0p_head_rows_preq
                         : qwen4exp_mmq_q6_Kp_head_rows_preq,
                     input)) != 0 ||
      Synchronize(beside_stream_) != hipSuccess)
    return result;
  for (std::size_t i = 0; i < count; ++i)
    if (const float value = screen_list_host_->logits[i]; std::isfinite(value))
      result.entries.push_back(
          {static_cast<sampling::TokenId>(screen_list_host_->tokens[i]),
           value});
  SortEntries(result.entries);
  result.allowed = std::move(mask);
  result.complete = true;
  return result;
}

bool Executor::FullHeadRow(const Session& session, std::uint64_t pass,
                           std::uint32_t row, std::span<float> logits,
                           std::string* error_msg) const {
  const void* input = ScreenedInput(session, pass, row);
  if (input == nullptr || logits.size() != model_->output().rows) {
    AssignError(error_msg, "screened logits are no longer recoverable");
    return false;
  }
  // The session's pass has completed. Cache captures read parked sessions
  // beside other sessions' passes, which may be recording a graph on the
  // execution stream: run beside it, one row at a time.
  const std::lock_guard lock(screen_row_mutex_);
  if (!ScreenedHeadRow(input, screen_row_, beside_stream_, error_msg))
    return false;
  const bool copied =
      Check(hipMemcpyAsync(logits.data(), screen_row_, logits.size_bytes(),
                           hipMemcpyDeviceToHost, beside_stream_),
            "full head row download", error_msg);
  const bool done =
      Check(Synchronize(beside_stream_), "full head row", error_msg);
  return copied && done;
}

}  // namespace gufo::models::qwen4exp::rocm
