#include "src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp"

#include <algorithm>

namespace gufo::models::qwen4exp::rocm {

namespace {
/// The reader goes on beside routed experts that read less than this, in a
/// smaller window: 16 MiB outlive 64 MiB of their nontemporal loads in the
/// 32 MiB cache. More of them take most of DRAM's time anyway, so it counts
/// their bytes and waits for the last ones.
constexpr std::size_t kBesideExpertsBytes = std::size_t{64} << 20;
constexpr std::uint32_t kBesideExpertsKib = 16 << 10;
}  // namespace

bool StepReader::Begin(StepPlan* host, const StepPlan* device,
                       StepProgress* progress, hipEvent_t fork,
                       hipStream_t main, hipStream_t side, std::uint32_t rows,
                       std::size_t start) {
  StepReset(device, progress, main);
  if (hipEventRecord(fork, main) != hipSuccess ||
      hipStreamWaitEvent(side, fork, 0) != hipSuccess)
    return false;
  *this = {};
  host_ = host;
  device_ = device;
  progress_ = progress;
  side_ = side;
  main_ = main;
  fork_ = fork;
  host->weights = 0;
  if (rows > 1) {
    host->window = 24 << 10;
    host->lead = 3 << 10;
    host->taper = 650;
  } else {
    // One row's launches leave its weights out of the cache, so the reader has
    // nearly all of it and can stay beside every launch.
    handovers_ = kStepReaderHandovers;
    host->window = 28 << 10;
    host->lead = 4 << 10;
    host->taper = 200;
  }
  host->start = static_cast<std::uint32_t>(start >> 10);
  std::fill_n(host->until, StepPlan::kMaxParts, UINT32_MAX);
  host->stage[0] = {nullptr, 0, 0, 0, 0, host->window};
  Return();
  return true;
}

void StepReader::End() {
  if (host_ != nullptr) {
    host_->kib = kib_;
    host_->last = stage_;
    if (full_)
      host_->weights = 0;
  }
  *this = {};
}

StepMark StepReader::Stage(bool ends) {
  if (host_ == nullptr)
    return {};
  if (stage_ + (ends ? 2 : 1) >= StepPlan::kMaxStages) {
    full_ = true;
    return {};
  }
  if (reading_ && handovers_ != 0 && stage_ > 0) {
    // This part leaves once the launch has started, and the next one follows.
    host_->until[parts_ - 1] = stage_ + 1;
    if (hipEventRecord(fork_, main_) == hipSuccess &&
        hipStreamWaitEvent(side_, fork_, 0) == hipSuccess) {
      reading_ = false;
      Return();
      --handovers_;
    }
  }
  host_->stage[++stage_] = {nullptr, at_, 0, 0, 0, host_->window};
  const StepMark mark{&progress_->stage, stage_};
  over_ = ends;
  if (ends)
    host_->stage[++stage_] = {nullptr, at_, 0, 0, 0, host_->window};
  return mark;
}

void StepReader::Unmarked() {
  if (host_ != nullptr && !full_)
    stage_ -= over_ ? 2 : 1;
  over_ = false;
}

void StepReader::Experts(std::size_t bytes) {
  if (host_ == nullptr)
    return;
  kib_ += static_cast<std::uint32_t>(bytes >> 10);
  experts_ = bytes >= kBesideExpertsBytes;
  if (!experts_)
    host_->stage[stage_].window = kBesideExpertsKib;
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
  kib_ += static_cast<std::uint32_t>(bytes >> 10);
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
