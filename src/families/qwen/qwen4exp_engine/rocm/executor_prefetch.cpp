#include <algorithm>
#include <cstring>
#include <memory>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/side_launch.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's read-ahead: decode passes read the start of the next weights into
// the GPU's last-level cache on the side stream while the kernels before them
// run.

namespace executor_detail {

/// Bytes of a weight in its stored layout (0 for an unhandled type).
std::size_t WeightBytes(const DeviceTensor& w) {
  const std::size_t n = std::size_t{w.rows} * w.cols * w.experts;
  switch (w.type) {
    case GgmlType::kQ8_0:
      return n / 32 * 34;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return n * 2;
    case GgmlType::kF32:
      return n * 4;
    default:
      return 0;
  }
}

/// Bytes a decode pass reads of a dense weight without a 10.9-bit copy for its
/// rows: of a BF16 projection, the 12.25-bit one (SmallGemmC12).
std::size_t DecodeWeightBytes(const DeviceTensor& w) {
  return w.c12 != nullptr ? std::size_t{w.rows} * w.cols / 32 * kC12BlockBytes
                          : WeightBytes(w);
}

bool StoredQ8(const DeviceTensor& w) {
  return w.type == GgmlType::kQ8_0 && w.data != nullptr &&
         w.format_state == nullptr && w.c12 == nullptr;
}

std::size_t ExpertBytes(const DeviceTensor& w) {
  return w.rows * core::QuantizedRowBytes(w.type, w.cols);
}

std::pair<const void*, std::size_t> DecodeWeights(const DeviceTensor& w,
                                                  std::uint32_t n_tokens) {
  if (w.c11.data != nullptr && n_tokens <= C11MaxRows(w.cols))
    return {w.c11.table, w.c11_bytes};
  return {w.c12 != nullptr ? w.c12 : w.data, DecodeWeightBytes(w)};
}

}  // namespace executor_detail

bool Executor::PrefetchOutputEarly(const DeviceTensor& input,
                                   std::uint32_t n_tokens) {
  return n_tokens == 1 && input.type == GgmlType::kQ8_0;
}

void Executor::Prefetch(std::uint32_t n_tokens, const DeviceTensor* a,
                        std::size_t a_bytes, const DeviceTensor* b,
                        std::size_t b_bytes, std::uint32_t blocks) const {
  if (!decode_prefetch_ || prefill_phase || n_tokens > kVecBatch ||
      step_reader_.active())
    return;
  PrefetchRanges ranges;
  for (auto [w, bytes] : {std::pair{a, a_bytes}, std::pair{b, b_bytes}}) {
    if (w == nullptr || w->empty() || bytes == 0)
      continue;
    const auto [data, size] = executor_detail::DecodeWeights(*w, n_tokens);
    bytes = std::min(bytes, size) / 16 * 16;
    if (bytes == 0)
      continue;
    ranges.data[ranges.count] = data;
    ranges.bytes[ranges.count++] = bytes;
  }
  QueuePrefetch(ranges, blocks);
}

void Executor::PrefetchDraftHead() const {
  if (!decode_prefetch_ || prefill_phase)
    return;
  if (const void* mtp_table = model_->mtp_draft_table(); mtp_table != nullptr) {
    PrefetchRanges ranges;
    ranges.data[0] = mtp_table;
    ranges.bytes[0] =
        std::min(kPrefetchDraftBytes,
                 qwen4exp_mmq_mtp_draft_lead_bytes(
                     static_cast<int>(model_->draft_output().rows),
                     static_cast<int>(model_->draft_output().cols)) /
                     16 * 16);
    if (ranges.bytes[0] == 0)
      return;
    ranges.count = 1;
    QueuePrefetch(ranges, kPrefetchBlocks);
    return;
  }
  const auto& sketch = model_->draft_sketch();
  if (sketch.codes == nullptr)
    return;
  PrefetchRanges ranges;
  ranges.data[0] = sketch.codes;
  ranges.bytes[0] =
      std::min(kPrefetchDraftBytes, std::size_t{model_->draft_output().rows} *
                                        (model_->draft_output().cols / 32) *
                                        sizeof(DraftSketchGroup) / 16 * 16);
  ranges.count = 1;
  QueuePrefetch(ranges, kPrefetchBlocks);
}

void Executor::QueuePrefetch(const PrefetchRanges& ranges,
                             std::uint32_t blocks) const {
  if (ranges.count == 0 ||
      hipEventRecord(prefetch_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(side_stream_, prefetch_fork_, 0) != hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, blocks, side_stream_);
  prefetch_pending_ = true;
}

PrefetchRanges Executor::StepStart(std::size_t from, std::size_t to) const {
  const DeviceLayer& l = model_->layers().front();
  PrefetchRanges ranges;
  std::size_t at = 0;
  const auto add = [&](const DeviceTensor& w, std::size_t most) {
    if (w.empty())
      return;
    const auto [data, size] = executor_detail::DecodeWeights(w, 1);
    const std::size_t bytes =
        std::min(most, size) / kStepChunkBytes * kStepChunkBytes;
    const std::size_t first = std::min(std::max(from, at) - at, bytes);
    const std::size_t last = std::min(std::max(to, at) - at, bytes);
    at += bytes;
    if (first == last)
      return;
    ranges.data[ranges.count] = static_cast<const std::uint8_t*>(data) + first;
    ranges.bytes[ranges.count++] = last - first;
  };
  add(l.hc_attn.down, kStepPrefetchMixerBytes);
  add(l.hc_attn.up, kStepPrefetchMixerBytes);
  add(l.linear ? l.ssm_in : l.attn_qkv, kStepPrefetchInputBytes);
  return ranges;
}

void Executor::PrefetchStep() const {
  if (!decode_prefetch_ || model_->layers().empty())
    return;
  const PrefetchRanges ranges = StepStart(step_started_, SIZE_MAX);
  if (ranges.count == 0 || hipEventRecord(step_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(side_stream_, step_fork_, 0) != hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, kStepPrefetchBlocks, side_stream_);
}

bool Executor::StepReaderCovers(const DeviceModel& model) {
  const auto counted = [](const DeviceTensor& w) {
    return w.c11.data != nullptr;
  };
  const auto copied = [](const DeviceTensor& w) { return w.c12 != nullptr; };
  // As stored: Q8_0 projections and mixers, whose vector launches count their
  // blocks, and experts of the vector routes.
  const auto expert = [](const DeviceTensor& w) {
    return w.format_state == nullptr &&
           (w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ5_K ||
            w.type == GgmlType::kQ6_K || w.type == GgmlType::kQ5_1 ||
            w.type == GgmlType::kQ8_0);
  };
  if (!model.layers().empty() &&
      std::ranges::all_of(model.layers(), [&](const DeviceLayer& l) {
        return executor_detail::StoredQ8(l.linear ? l.ssm_in : l.attn_qkv) &&
               executor_detail::StoredQ8(l.linear ? l.ssm_out : l.attn_out) &&
               executor_detail::StoredQ8(l.hc_attn.down) &&
               executor_detail::StoredQ8(l.hc_attn.up) &&
               executor_detail::StoredQ8(l.hc_ffn.down) &&
               executor_detail::StoredQ8(l.hc_ffn.up) &&
               expert(l.ffn_gate_exps) && expert(l.ffn_up_exps) &&
               expert(l.ffn_down_exps);
      }))
    return true;
  return !model.layers().empty() &&
         std::ranges::all_of(model.layers(), [&](const DeviceLayer& l) {
           return counted(l.linear ? l.ssm_in : l.attn_qkv) &&
                  copied(l.linear ? l.ssm_out : l.attn_out) &&
                  l.hc_attn.down.packed() && l.hc_ffn.down.packed() &&
                  copied(l.shexp_gate) && copied(l.shexp_up) &&
                  copied(l.shexp_down) &&
                  qwen4exp_mmq_moe_one_launch(
                      static_cast<int>(l.ffn_gate_exps.type),
                      static_cast<int>(l.ffn_down_exps.type),
                      static_cast<int>(l.ffn_gate_exps.rows),
                      static_cast<int>(l.ffn_gate_exps.cols), 8, 1);
         });
}

qwen4exp_mmq_progress* Executor::TrackLaunch() const {
  // What runs beside the main stream does not say where the step is.
  if (!step_reader_.active() || stream_ == side_stream_)
    return nullptr;
  const StepMark mark = step_reader_.Stage();
  launch_progress_ = {mark.at, mark.value, step_reader_.Done(), 0};
  return &launch_progress_;
}

void Executor::TrackedReads(const qwen4exp_mmq_progress* launch,
                            const void* data, std::size_t bytes) const {
  if (launch == nullptr)
    return;
  if (launch->blocks == 0) {
    step_reader_.Unmarked();
    return;
  }
  step_reader_.Reads(data, bytes);
  step_reader_.Counts(launch->done, launch->blocks, bytes, data != nullptr);
}

bool Executor::ReserveStepPlan(std::uint64_t key) const {
  auto& plan = step_plans_[key];
  if (plan.device != nullptr)
    return true;
  plan.host = std::make_unique<StepPlan>();
  plan.copied = std::make_unique<StepPlan>();
  // Zeroed, as `copied` is: a plan without weights, which no part reads.
  if (hipMalloc(&plan.device, sizeof(StepPlan)) != hipSuccess ||
      hipMemset(plan.device, 0, sizeof(StepPlan)) != hipSuccess) {
    (void)hipFree(plan.device);
    plan.device = nullptr;
    return false;
  }
  return true;
}

bool Executor::BeginStepReader(std::uint64_t key, std::uint32_t rows) const {
  auto& plan = step_plans_[key];
  *plan.host = {};
  if (!step_reader_.Begin(plan.host.get(), plan.device, step_progress_,
                          prefetch_fork_, stream_, side_stream_, rows,
                          std::exchange(read_start_, 0)))
    return false;
  prefetch_pending_ = true;
  return true;
}

bool Executor::EndStepReader(std::uint64_t key, std::string* error_msg) const {
  step_reader_.End();
  auto& plan = step_plans_[key];
  if (std::memcmp(plan.host.get(), plan.copied.get(), sizeof(StepPlan)) == 0)
    return true;
  // A graph of the same shape may still be reading the plan this replaces.
  if (!Check(Synchronize(stream_), "read-ahead plan", error_msg) ||
      !Check(hipMemcpy(plan.device, plan.host.get(), sizeof(StepPlan),
                       hipMemcpyHostToDevice),
             "read-ahead plan", error_msg))
    return false;
  *plan.copied = *plan.host;
  return true;
}

void Executor::JoinPrefetch() const {
  if (!prefetch_pending_)
    return;
  prefetch_pending_ = false;
  if (hipEventRecord(prefetch_done_, side_stream_) != hipSuccess ||
      hipStreamWaitEvent(stream_, prefetch_done_, 0) != hipSuccess)
    (void)hipStreamSynchronize(side_stream_);
}

bool Executor::SideLaunch::Start(std::string* error_msg) {
  e.step_reader_.Leave();
  if (!Check(hipEventRecord(e.side_start_, main), "side stream fork",
             error_msg) ||
      !Check(hipStreamWaitEvent(e.side_stream_, e.side_start_, 0),
             "side stream wait", error_msg))
    return false;
  if (e.capturing_) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (!Check(hipStreamIsCapturing(e.side_stream_, &status),
               "side stream capture query", error_msg) ||
        status != hipStreamCaptureStatusActive) {
      AssignError(error_msg, "side stream did not join the graph capture");
      return false;
    }
  }
  active = true;
  e.stream_ = e.side_stream_;
  return true;
}

hipError_t Executor::SideLaunch::Finish() noexcept {
  if (!active || finished)
    return hipSuccess;
  e.stream_ = main;
  finished = true;
  const auto status = hipEventRecord(e.side_done_, e.side_stream_);
  if (status == hipSuccess)
    e.side_pending_ = true;
  else if (!e.capturing_)
    // Capture cleanup discards recorded work; eager work needs a host
    // wait when no completion event could be recorded.
    (void)hipStreamSynchronize(e.side_stream_);
  e.step_reader_.Return();
  return status;
}

Executor::SideLaunch::~SideLaunch() {
  if (active) {
    (void)Finish();
    (void)e.JoinSide(nullptr);
  }
}

bool Executor::JoinSide(std::string* error_msg) const {
  if (!side_pending_)
    return true;
  side_pending_ = false;
  const auto status = hipStreamWaitEvent(stream_, side_done_, 0);
  if (status != hipSuccess && !capturing_)
    (void)hipStreamSynchronize(side_stream_);
  return Check(status, "side stream join wait", error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
