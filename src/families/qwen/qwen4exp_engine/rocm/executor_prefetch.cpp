#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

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
  if (!decode_prefetch_ || prefill_phase || n_tokens > kVecBatch)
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
  const auto& sketch = model_->draft_sketch();
  if (!decode_prefetch_ || prefill_phase || sketch.codes == nullptr)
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

void Executor::PrefetchStep() const {
  const auto& layers = model_->layers();
  if (!decode_prefetch_ || layers.empty())
    return;
  const DeviceLayer& l = layers.front();
  PrefetchRanges ranges;
  const auto add = [&](const DeviceTensor* w, std::size_t bytes) {
    if (w == nullptr || w->empty() || ranges.count == PrefetchRanges::kMax)
      return;
    const auto [data, size] = executor_detail::DecodeWeights(*w, 1);
    bytes = std::min(bytes, size) / 16 * 16;
    if (bytes == 0)
      return;
    ranges.data[ranges.count] = data;
    ranges.bytes[ranges.count++] = bytes;
  };
  add(&l.hc_attn.down, kStepPrefetchMixerBytes);
  add(&l.hc_attn.up, kStepPrefetchMixerBytes);
  add(l.linear ? &l.ssm_in : &l.attn_qkv, kStepPrefetchInputBytes);
  if (ranges.count == 0 || hipEventRecord(step_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(side_stream_, step_fork_, 0) != hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, kPrefetchBlocks, side_stream_);
}

void Executor::JoinPrefetch() const {
  if (!prefetch_pending_)
    return;
  prefetch_pending_ = false;
  if (hipEventRecord(prefetch_done_, side_stream_) != hipSuccess ||
      hipStreamWaitEvent(stream_, prefetch_done_, 0) != hipSuccess)
    (void)hipStreamSynchronize(side_stream_);
}

}  // namespace gufo::models::qwen4exp::rocm
