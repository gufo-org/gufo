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

bool Executor::AllocateScreen(std::vector<void*>& buffers, std::string* error) {
  const std::size_t vocab = config().vocab_size;
  // Zeroed once; every screened head leaves the words zero again.
  screen_scratch_ = Alloc<std::uint8_t>(
      buffers, qwen4exp_mmq_q8_0p_screen_scratch_bytes(), error);
  screen_row_ = Alloc<float>(buffers, vocab, error);
  const std::size_t words =
      (kQuietSlots + screen_slots_.size()) * ((vocab + 31) / 32);
  screen_masks_ = Alloc<unsigned>(buffers, words, error);
  constexpr std::size_t kEntries = kScreenRows * kKeptEntries;
  void* mapped = nullptr;
  if (!Check(host_allocations_.Allocate(&screen_masks_host_,
                                        words * sizeof(unsigned)),
             "pinned screen masks", error) ||
      !Check(host_allocations_.Allocate(
                 &screen_kept_host_, kEntries * sizeof(*screen_kept_host_),
                 hipHostMallocMapped | hipHostMallocCoherent),
             "pinned screened rows", error) ||
      !Check(hipHostGetDevicePointer(&mapped, screen_kept_host_, 0),
             "mapped screened rows", error))
    return false;
  screen_kept_ = static_cast<qwen4exp_mmq_screen_entry*>(mapped);
  if (!Check(host_allocations_.Allocate(
                 &screen_list_host_, sizeof(ScreenList),
                 hipHostMallocMapped | hipHostMallocCoherent),
             "pinned head row list", error) ||
      !Check(hipHostGetDevicePointer(&mapped, screen_list_host_, 0),
             "mapped head row list", error))
    return false;
  screen_list_ = static_cast<ScreenList*>(mapped);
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
                                   qwen4exp_mmq_q8_1_bytes(
                                       static_cast<int>(kScreenRows),
                                       static_cast<int>(config().hidden_size))),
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

bool Executor::ScreenedHead(std::uint32_t rows, float* bounds,
                            std::string* error) const {
  // The vector route Dense takes: the same quantized rows, kept for
  // FullHeadRow.
  const auto& head = model_->output();
  Q8Input q;
  if (rows > kScreenRows || MatrixRows(rows) ||
      !Quantize(s_.mixed, rows, head.cols, &q, error))
    return false;
  if (q.data == nullptr) {
    AssignError(error, "screened head outside the vector route");
    return false;
  }
  const int n = static_cast<int>(rows);
  const int k = static_cast<int>(head.cols);
  const std::size_t stride = qwen4exp_mmq_q8_1_bytes(1, k);
  for (const auto& copy : screen_copies_)
    if (!Check(hipMemcpyAsync(
                   copy.to,
                   static_cast<const std::uint8_t*>(q.data) + copy.row * stride,
                   copy.rows * stride, hipMemcpyDeviceToDevice, stream_),
               "screened head inputs", error))
      return false;
  const auto screen = model_->output_q6k().empty()
                          ? qwen4exp_mmq_q8_0p_screen_head_preq
                          : qwen4exp_mmq_q6_Kp_screen_head_preq;
  if (screen(model_->target_head().data, model_->head_sketch(), q.data, bounds,
             screen_scratch_, static_cast<int>(head.rows), n, k,
             screen_selections_, screen_masks_, screen_kept_, stream_) == 0)
    return true;
  AssignError(error, "screened head failed");
  return false;
}

ScreenedRow Executor::ReadScreenedRow(std::uint32_t row) const {
  ScreenedRow result;
  if (row >= screen_used_.size())
    return result;
  const auto* kept = screen_kept_host_ + row * kKeptEntries;
  if (kept[0].row == kNoRow)
    return result;
  std::size_t used = 1;
  while (used < kKeptEntries && kept[used].row != kNoRow)
    ++used;
  screen_used_[row] = used;
  result.threshold = kept[0].value;
  result.allowed = screen_allowed_[row];
  result.complete = used < kKeptEntries;
  result.entries.reserve(used - 1);
  for (std::size_t i = 1; i < used; ++i)
    result.entries.push_back({kept[i].row, kept[i].value});
  SortEntries(result.entries);
  return result;
}

bool Executor::PlanarHeadRows(const void* x_q8, float* out, std::uint32_t rows,
                              hipStream_t stream, std::string* error) const {
  const auto& head = model_->target_head();
  const auto project = model_->output_q6k().empty()
                           ? qwen4exp_mmq_q8_0p_dense_vec_preq
                           : qwen4exp_mmq_q6_Kp_head_preq;
  if (project(head.data, x_q8, out, static_cast<int>(head.rows),
              static_cast<int>(rows), static_cast<int>(head.cols), stream) == 0)
    return true;
  AssignError(error, "output head projection failed");
  return false;
}

const void* Executor::ScreenedInput(const Session& session, std::uint64_t pass,
                                    std::uint32_t row) const {
  if (pass == 0 || session.screen_pass_ != pass || row >= kScreenRows ||
      session.screen_inputs_ == nullptr || screen_row_ == nullptr)
    return nullptr;
  return static_cast<const std::uint8_t*>(session.screen_inputs_) +
         row * std::size_t{qwen4exp_mmq_q8_1_bytes(
                   1, static_cast<int>(model_->output().cols))};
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
  const auto project = model_->output_q6k().empty()
                           ? qwen4exp_mmq_q8_0p_head_rows_preq
                           : qwen4exp_mmq_q6_Kp_head_rows_preq;
  if (project(model_->target_head().data, input, static_cast<int>(head.rows),
              static_cast<int>(head.cols), screen_list_->tokens.data(),
              static_cast<int>(count), screen_list_->logits.data(),
              beside_stream_) != 0 ||
      hipStreamSynchronize(beside_stream_) != hipSuccess)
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
  if (!PlanarHeadRows(input, screen_row_, 1, beside_stream_, error_msg))
    return false;
  const bool copied =
      Check(hipMemcpyAsync(logits.data(), screen_row_, logits.size_bytes(),
                           hipMemcpyDeviceToHost, beside_stream_),
            "full head row download", error_msg);
  const bool done =
      Check(hipStreamSynchronize(beside_stream_), "full head row", error_msg);
  return copied && done;
}

}  // namespace gufo::models::qwen4exp::rocm
