#include "src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp"

#include <algorithm>

namespace gufo::models::qwen4exp::rocm {

bool StepReader::Begin(StepPlan* host, const StepPlan* device,
                       StepProgress* progress, hipEvent_t fork,
                       hipStream_t main, hipStream_t side, std::uint32_t rows) {
  StepReset(progress, main);
  if (hipEventRecord(fork, main) != hipSuccess ||
      hipStreamWaitEvent(side, fork, 0) != hipSuccess)
    return false;
  *this = {};
  host_ = host;
  device_ = device;
  progress_ = progress;
  side_ = side;
  host->weights = 0;
  // The experts' own loads leave the cache alone, so one row reads on past
  // them and has a lead when they are done. The experts of several rows take
  // most of DRAM's time: reading beside them only delays them, so there the
  // reader waits for their last 20 MiB.
  experts_ = rows > 1;
  host->window = (rows > 1 ? 20 : 24) << 10;
  std::fill_n(host->until, StepPlan::kMaxParts, UINT32_MAX);
  host->stage[0] = {};
  Return();
  return true;
}

void StepReader::End() {
  if (host_ != nullptr && full_)
    host_->weights = 0;
  *this = {};
}

StepMark StepReader::Stage(bool ends) {
  if (host_ == nullptr)
    return {};
  if (stage_ + (ends ? 2 : 1) >= StepPlan::kMaxStages) {
    full_ = true;
    return {};
  }
  host_->stage[++stage_] = {nullptr, at_, 0, 0, 0};
  const StepMark mark{&progress_->stage, stage_};
  over_ = ends;
  if (ends)
    host_->stage[++stage_] = {nullptr, at_, 0, 0, 0};
  return mark;
}

void StepReader::Unmarked() {
  if (host_ != nullptr && !full_)
    stage_ -= over_ ? 2 : 1;
  over_ = false;
}

void StepReader::Reads(const void* data, std::size_t bytes) {
  if (host_ == nullptr || data == nullptr)
    return;
  if (host_->weights == StepPlan::kMaxWeights) {
    full_ = true;
    return;
  }
  const auto chunks = static_cast<std::uint32_t>(bytes / kStepChunkBytes);
  host_->weight[host_->weights++] = {static_cast<const char*>(data), chunk_,
                                     chunks, at_};
  chunk_ += chunks;
  at_ += static_cast<std::uint32_t>(bytes >> 10);
  if (over_)
    host_->stage[stage_].at = at_;
}

void StepReader::Counts(const std::uint32_t* counter, std::uint32_t units,
                        std::size_t bytes, bool listed) {
  if (host_ == nullptr)
    return;
  const auto kib =
      listed || experts_ ? static_cast<std::uint32_t>(bytes >> 10) : 0;
  if (!listed)
    at_ += kib;
  auto& stage = host_->stage[stage_];
  stage.counter = counter;
  stage.units = units;
  stage.counted = kib;
  stage.before = at_ - stage.at - kib;
}

void StepReader::Leave() {
  if (host_ != nullptr && reading_)
    host_->until[parts_ - 1] = stage_;
  reading_ = false;
}

void StepReader::Return() {
  if (host_ == nullptr || reading_ || parts_ == StepPlan::kMaxParts)
    return;
  StepRead(device_, progress_, parts_++, side_);
  reading_ = true;
}

}  // namespace gufo::models::qwen4exp::rocm
