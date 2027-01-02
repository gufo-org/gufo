// Copied tokens of a request decoding alone: how many its next copy-only cycle
// verifies, and their verification as a prompt pass (Executor::ReadCopies).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/screened_row.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::models::qwen4exp {

void Model::LimitReadRows(std::uint32_t rows) noexcept {
  executor_->LimitReadRows(rows);
}

void Model::LogCopyReads(bool fits) const {
  const auto rows = executor_->max_read_rows();
  std::string line = "event=copy_reads state=";
  if (rows != 0)
    line += "on rows=" + std::to_string(rows) +
            " device_bytes=" + std::to_string(executor_->CopyReadBytes());
  else
    line += fits ? "off reason=no_dflash2_or_screened_head"
                 : "off reason=would_cost_a_session";
  server::Logger::Info("loader", line);
}

void Session::ResetCopies() {
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_tokens_ = 0;
  copy_breaks_ = 0;
  copy_trust_ = 1.0F;
  copied_ = false;
}

std::uint32_t Session::ReadRows(const sampling::SamplerState& sampler) const {
  const auto rows = model_->executor_->max_read_rows(*session_);
  return rows != 0 && PlanScreen(sampler, {}) ? rows : 0;
}

std::uint32_t Session::PrepareCopyRead(const sampling::SamplerState& sampler) {
  if (copy_rows_ <= kCopyReadFrom || ReadRows(sampler) == 0 ||
      !model_->executor_->ReserveCopyRead(*session_))
    return 0;
  return ReadRows(sampler);
}

bool Session::ReadCopyChain(const sampling::SamplerState& sampler,
                            std::span<const std::int32_t> chain,
                            std::string* error_msg) {
  const auto& exec = *model_->executor_;
  auto plan = PlanScreen(sampler, chain);
  masks_built_ = {};
  if (!plan) {  // ReadRows asked the same of this sampler
    if (error_msg != nullptr)
      *error_msg = "copied tokens need complete rows";
    return false;
  }
  for (auto& row : plan->rows) {
    // The grammar filters the listed tokens afterwards (DecideScreened).
    if (row.allowed != nullptr)
      row.top = std::max<std::uint32_t>(row.top, 8);
    row.allowed = nullptr;
  }
  exec.ClearDflashFeatures(true);
  return exec.ReadCopies(*session_, chain, *plan, error_msg);
}

void Session::KeepCopiedRow(std::uint64_t pass, std::uint32_t row) {
  logits_screened_ = pass;
  logits_screened_row_ = 0;  // where KeepCopies left it
  screened_row_ = model_->executor_->ReadCopiedRow(row);
  frontier_argmax_.reset();
}

void Session::ObserveCopyWidth(std::uint32_t rows, std::uint32_t keep,
                               const sampling::SamplerState& sampler) {
  const auto& exec = *model_->executor_;
  const auto width = std::max(copy_rows_, exec.max_speculative());
  copy_tokens_ += keep;
  if (keep < rows) {
    ++copy_breaks_;
    copy_rows_ = exec.max_speculative();
    copy_streak_ = 0;
  } else if (rows < width) {
    // The copy ended before the width did: it says nothing about it.
  } else if (const auto reads = ReadRows(sampler); reads > kCopyReadFrom) {
    // A pass's fixed part (the weights it reads once) costs as much as f of
    // its rows. For copies of a long mean length m, reads of sqrt(2 m f) rows
    // then lose least to passes that are too short or cut back.
    const float mean = (kCopyPrior + static_cast<float>(copy_tokens_)) /
                       static_cast<float>(1 + copy_breaks_);
    if (mean >= kCopyReadMean && copy_tokens_ >= kCopyReadFrom)
      copy_rows_ = std::min(reads, static_cast<std::uint32_t>(
                                       std::sqrt(mean * 2 * kCopyReadFixed)));
  } else if (++copy_streak_ >= 2) {
    // ForwardWide repeats a decode pass's work for every eight rows.
    copy_rows_ = std::min(
        2 * width, std::max(exec.max_copy_rows(), exec.max_speculative()));
    copy_streak_ = 0;
  }
}

}  // namespace gufo::models::qwen4exp
