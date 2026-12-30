#include <utility>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/side_launch.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's per-layer operators: projections, expert routing, the
// hyper-connection mixers, PLE, linear and full attention, and MoE.

hip::LowRankRegime Executor::LoraRegime(std::uint32_t rows) {
  return MatrixRows(rows) ? hip::LowRankRegime::Matrix
                          : hip::LowRankRegime::SmallRows;
}

bool Executor::Dense(const DeviceTensor& w, const Q8Input& q, float* out,
                     std::string* error_msg) const {
  if (w.type == GgmlType::kQ8_0 && q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    const bool planar = PlanarHead(w);
    auto* const launch = planar ? nullptr : TrackLaunch();
    if ((planar ? qwen4exp_mmq_q8_0p_dense_vec_preq(
                      w.data, q.data, out, static_cast<int>(w.rows),
                      static_cast<int>(q.n), static_cast<int>(w.cols), stream_)
                : qwen4exp_mmq_q8_0_dense_vec_preq(
                      w.data, nullptr, q.data, out, static_cast<int>(w.rows),
                      static_cast<int>(q.n), static_cast<int>(w.cols), stream_,
                      launch)) != 0) {
      AssignError(error_msg, "Q8_0 GEMV failed");
      return false;
    }
    TrackedReads(launch, w.data, WeightBytes(w));
    return true;
  }
  return Dense(w, q.x, out, q.n, error_msg);
}

bool Executor::HasSharedInputLora(const DeviceLayer& l) const noexcept {
  return LoraAt(l, kLoraSharedGate) || LoraAt(l, kLoraSharedUp);
}

bool Executor::GatedDense(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens, const DeviceTensor* down,
                          std::string* error_msg, bool defer_swiglu) const {
  const DeviceTensor& up = l.shexp_up;
  const DeviceTensor& gate = l.shexp_gate;
  // Decode and verification use the same fused projections and activation.
  // A different SwiGLU rounding can change later activation quantization.
  // A gate or up update must land before the activation, so such a layer
  // takes the separate projections in both (GatedDenseBatch).
  if (!MatrixRows(n_tokens) && !HasSharedInputLora(l) &&
      up.type == GgmlType::kQ8_0 && gate.type == GgmlType::kQ8_0 &&
      up.rows == gate.rows && up.cols == gate.cols) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    if (qwen4exp_mmq_q8_0_dense_vec_preq(
            up.data, gate.data, xq.data, out, static_cast<int>(up.rows),
            static_cast<int>(n_tokens), static_cast<int>(up.cols),
            stream_) != 0) {
      AssignError(error_msg, "gated Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  // Swiglu is in place over its first operand. A decode row of F16
  // projections takes both in one launch.
  const bool small_pair = !MatrixRows(n_tokens) && gate.f16_projection &&
                          up.f16_projection && gate.cols == up.cols;
  const bool paired =
      small_pair &&
      ((gate.c12 != nullptr && up.c12 != nullptr &&
        SmallGemmC12Pair({gate.c12, gate.c12_side}, {up.c12, up.c12_side}, x,
                         out, s_.shexp_gate, n_tokens, gate.rows, up.rows,
                         gate.cols, stream_)) ||
       (gate.data != nullptr && up.data != nullptr &&
        SmallGemmPair(gate.data, up.data, WeightType::kF16, x, out,
                      s_.shexp_gate, n_tokens, gate.rows, up.rows, gate.cols,
                      stream_)));
  if (!paired && (!Dense(gate, x, out, n_tokens, error_msg) ||
                  !Dense(up, x, s_.shexp_gate, n_tokens, error_msg))) {
    return false;
  }
  if (const auto site = LoraAt(l, kLoraSharedGate))
    pass_lora_->Add(*site, x, out, n_tokens, LoraRegime(n_tokens), stream_);
  if (const auto site = LoraAt(l, kLoraSharedUp))
    pass_lora_->Add(*site, x, s_.shexp_gate, n_tokens, LoraRegime(n_tokens),
                    stream_);
  if (defer_swiglu && small_pair) {
    return true;
  }
  // A wide batch writes the down projection's staged input directly (the
  // F32 rows are read by nothing else): F16 rows for the F16 route, else
  // the tiled Q8 layout; the cache lets Dense skip its activation pass.
  if (down != nullptr && down->cols == up.rows && MatrixRows(n_tokens) &&
      n_tokens <= options_.max_batch) {
    if (DenseF16Route(*down, n_tokens)) {
      // A private F16 buffer: s_.x_half keeps the narrowed token rows the
      // router left there, which the routed experts read next.
      SwigluHalf(out, s_.shexp_gate, s_.shexp_half,
                 static_cast<std::size_t>(n_tokens) * up.rows, stream_);
      shexp_half_ready_ = true;
      return true;
    }
    if (down->type == GgmlType::kQ8_0 &&
        SwigluQ8Tiled(out, s_.shexp_gate, s_.x_q8t, n_tokens, up.rows,
                      stream_)) {
      q8t_src_ = out;
      q8t_rows_ = n_tokens;
      q8t_cols_ = up.rows;
      return true;
    }
  }
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

void Executor::PrepareHalfInput(const float* x, std::uint32_t rows,
                                std::uint32_t cols, bool packed) const {
  const std::size_t stride = packed ? cols : HalfStride(cols);
  if (half_src_ == x && half_rows_ == rows && half_cols_ == cols &&
      half_stride_ == stride && !half_bf16_) {
    return;
  }
  if (stride == cols)
    NarrowActivations(x, s_.x_half, false,
                      static_cast<std::size_t>(rows) * cols, stream_);
  else
    NarrowActivationRows(x, static_cast<__half*>(s_.x_half), rows, cols, stride,
                         stream_);
  half_src_ = x;
  half_rows_ = rows;
  half_cols_ = cols;
  half_stride_ = stride;
  half_bf16_ = false;
}

bool Executor::HalfRowsGemm(const DeviceTensor& w, const float* x, float* out,
                            std::uint32_t rows) const {
  auto* half = static_cast<__half*>(s_.x_half);
  const std::size_t stride = DenseF16PaddedStride(rows, w.rows, w.cols);
  // s_.x_half holds scratch_rows_ x (max_half_cols + kHalfRowPad) halves.
  if (stride != 0 && stride <= model_->max_half_cols() + kHalfRowPad) {
    NarrowActivationRows(x, half, rows, w.cols, stride, stream_);
    half_src_ = nullptr;  // not PrepareHalfInput's layout
    return DenseF16Gemm(WeightsOf(w), DenseRowsOf(w), half, out, rows, w.rows,
                        w.cols, stream_, stride);
  }
  PrepareHalfInput(x, rows, w.cols);
  return DenseF16Gemm(WeightsOf(w), DenseRowsOf(w), half, out, rows, w.rows,
                      w.cols, stream_, HalfStride(w.cols));
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  // A BF16 projection uploaded as F16 has no integer route: every shape
  // takes the F16 one.
  return MatrixRows(n_tokens) && w.cols <= model_->max_half_cols() &&
         (w.f16_projection ||
          (w.type == GgmlType::kQ8_0 && w.rows >= kDenseF16MinRows &&
           w.cols <= kDenseF16MaxCols));
}

bool Executor::HeadQ6K(const float* x, float* out, std::uint32_t n_tokens,
                       std::string* error_msg) const {
  const DeviceTensor& w = model_->output_q6k();
  const auto kRows = static_cast<std::uint32_t>(qwen4exp_mmq_q6_K_head_rows());
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += kRows) {
    const std::uint32_t rows = std::min(kRows, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    const void* input = nullptr;
    if (rows <= kVecBatch) {
      Q8Input q;
      if (!Quantize(src, rows, w.cols, &q, error_msg))
        return false;
      input = q.data;
    }
    if (input == nullptr) {
      // Wide rows and prefill passes (which defer quantization to their
      // tiled kernels) quantize into the head's own buffer.
      if (qwen4exp_mmq_quantize_q8_1(src, s_.head_q8, static_cast<int>(rows),
                                     static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "activation quantization failed");
        return false;
      }
      input = s_.head_q8;
    }
    if ((model_->head_planar() ? qwen4exp_mmq_q6_Kp_head_preq
                               : qwen4exp_mmq_q6_K_head_wmma_preq)(
            w.data, input, out + static_cast<std::size_t>(r0) * w.rows,
            static_cast<int>(w.rows), static_cast<int>(rows),
            static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q6_K output head projection failed");
      return false;
    }
  }
  return true;
}

void Executor::HeadBF16(const float* x, float* out, std::uint32_t n_tokens,
                        hipStream_t stream) const {
  const DeviceTensor& w = model_->output_bf16();
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += kDecodeRows) {
    const std::uint32_t rows = std::min(kDecodeRows, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    float* dst = out + static_cast<std::size_t>(r0) * w.rows;
    if (w.c12 == nullptr || !SmallGemmC12({w.c12, w.c12_side, true}, src, dst,
                                          rows, w.rows, w.cols, stream))
      SmallGemm(w.data, SmallType(w.type), src, dst, rows, w.rows, w.cols,
                stream);
  }
}

bool Executor::Dense(const DeviceTensor& w, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg) const {
  if (w.format_state != nullptr) [[unlikely]] {
    return StageLinear(w, {x, n_tokens, 1, nullptr}, out, n_tokens, error_msg);
  }
  if (&w == &model_->output() && !model_->output_q6k().empty())
    return HeadQ6K(x, out, n_tokens, error_msg);
  if (&w == &model_->output() && !model_->output_bf16().empty()) {
    HeadBF16(x, out, n_tokens, stream_);
    return true;
  }
  if (w.packed()) {
    if (DenseC12(w, x, out, n_tokens))
      return true;
    AssignError(error_msg, "packed BF16 projection refused its input");
    return false;
  }
  if (w.type == GgmlType::kQ4_K) {
    // The draft head (DeviceModel::SetDraftVocab): use the dense Q4_K decode
    // kernel at decode widths.
    if (n_tokens <= kVecBatch && w.cols % 256 == 0) {
      Q8Input q;
      if (!Quantize(x, n_tokens, w.cols, &q, error_msg))
        return false;
      if (qwen4exp_mmq_q4_K_dense_vec_preq(
              w.data, q.data, out, static_cast<int>(w.rows),
              static_cast<int>(n_tokens), static_cast<int>(w.cols),
              stream_) != 0) {
        AssignError(error_msg, "Q4_K draft head projection failed");
        return false;
      }
      return true;
    }
    if (n_tokens > kDraftHeadRows || s_.draft_head_ids == nullptr ||
        qwen4exp_mmq_moe_vec(static_cast<int>(GgmlType::kQ4_K), w.data, x,
                             s_.draft_head_ids, out, static_cast<int>(w.rows),
                             static_cast<int>(w.cols),
                             static_cast<int>(n_tokens), 1, 1, stream_) != 0) {
      AssignError(error_msg, "Q4_K draft head projection failed");
      return false;
    }
    return true;
  }
  if (w.f16_projection && DenseF16Route(w, n_tokens)) {
    // Wide batches of a BF16 projection uploaded as F16: the F16 WMMA
    // routes the Q8_0 projections take, in pieces of the staging rows.
    const std::uint32_t piece = scratch_rows_;
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (!HalfRowsGemm(w, src, out + static_cast<std::size_t>(r0) * w.rows,
                        rows)) {
        AssignError(error_msg, "dense F16 projection GEMM failed");
        return false;
      }
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0) {
    if (!MatrixRows(n_tokens)) {
      Q8Input q;
      return Quantize(x, n_tokens, w.cols, &q, error_msg) &&
             Dense(w, q, out, error_msg);
    }
    // Wide batches: the F16 route for the shapes it wins (F16 rows in
    // s_.x_half, often left there by a producer), else activations
    // quantized per 32-wide block into the tiled layout and the int8 WMMA
    // GEMM. Both staging buffers hold max_batch rows; a wider call (the
    // draft block folds its streams into rows) runs in pieces.
    const bool f16 = DenseF16Route(w, n_tokens);
    const std::uint32_t piece = scratch_rows_;
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      // The staging buffer may already hold this input (a producer wrote
      // it, or the previous projection read the same rows).
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (f16) {
        if (!HalfRowsGemm(w, src, out + static_cast<std::size_t>(r0) * w.rows,
                          rows)) {
          AssignError(error_msg, "dense F16 GEMM failed");
          return false;
        }
        continue;
      }
      if (!(q8t_src_ == src && q8t_rows_ == rows && q8t_cols_ == w.cols)) {
        QuantizeQ8Tiled(src, s_.x_q8t, rows, w.cols, stream_);
        q8t_src_ = src;
        q8t_rows_ = rows;
        q8t_cols_ = w.cols;
      }
      if (!(PlanarHead(w) ? W8A8GemmPlanar : W8A8Gemm)(
              w.data, s_.x_q8t, out + static_cast<std::size_t>(r0) * w.rows,
              rows, w.rows, w.cols, stream_)) {
        AssignError(error_msg, "W8A8 GEMM failed");
        return false;
      }
    }
    return true;
  }
  if (!MatrixRows(n_tokens)) {
    const StepMark mark = step_reader_.Stage();
    const auto [data, bytes] = DecodeWeights(w, n_tokens);
    if (SmallGemmC11(w.c11, x, out, n_tokens, w.rows, w.cols, c11_claims_,
                     stream_, mark)) {
      step_reader_.Reads(data, bytes);
      step_reader_.Counts(c11_claims_, C11Units(w.rows, w.cols), bytes, true);
      return true;
    }
    if (w.c12 != nullptr &&
        SmallGemmC12({w.c12, w.c12_side, w.type == GgmlType::kBF16}, x, out,
                     n_tokens, w.rows, w.cols, stream_, mark)) {
      step_reader_.Reads(data, bytes);
      return true;
    }
    step_reader_.Unmarked();
    if (w.data == nullptr) {
      AssignError(error_msg, "C12 projection refused its input");
      return false;
    }
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    return true;
  }
  // Wide batches of the unquantized projections (router, alpha/beta,
  // indexer): out[t][m] = sum_k w[m][k] x[t][k].
  const int m = static_cast<int>(w.rows);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(n_tokens);
  if (w.type == GgmlType::kF32) {
    const float alpha = 1.0F;
    const float beta = 0.0F;
    if (hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, &alpha,
                     static_cast<const float*>(w.data), k, x, k, &beta, out,
                     m) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "hipBLAS GEMM failed");
      return false;
    }
    return true;
  }
  const bool bf16 = w.type == GgmlType::kBF16;
  const hipDataType type = bf16 ? HIP_R_16BF : HIP_R_16F;
  if (!bf16 && BlasLt::UsesOwnKernel(type, m, k)) {
    PrepareHalfInput(x, n_tokens, w.cols);
    return blaslt_->Gemm(w.data, s_.x_half, out, type, m, n, k, error_msg,
                         HalfStride(w.cols));
  }
  if (!(half_src_ == x && half_rows_ == n_tokens && half_cols_ == w.cols &&
        half_stride_ == w.cols && half_bf16_ == bf16)) {
    NarrowActivations(x, s_.x_half, bf16, static_cast<std::size_t>(n) * k,
                      stream_);
    half_src_ = x;
    half_rows_ = n_tokens;
    half_cols_ = w.cols;
    half_stride_ = w.cols;
    half_bf16_ = bf16;
  }
  return blaslt_->Gemm(w.data, s_.x_half, out, type, m, n, k, error_msg);
}

void Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  // The column grid is bounded by the largest expert bucket and the tile
  // width fitted to the whole distribution (see RouteHints); the fallback
  // bound is the token count with a tile near twice the mean bucket.
  if (routed_max_rows_ > 0) {
    qwen4exp_mmq_set_routed_max_expert_rows(static_cast<int>(routed_max_rows_));
    qwen4exp_mmq_set_routed_tile_cols(routed_tile_cols_);
    return;
  }
  qwen4exp_mmq_set_routed_max_expert_rows(static_cast<int>(n_tokens));
  qwen4exp_mmq_set_routed_tile_cols(
      RoutedTileCols(n_tokens, config().num_experts_used, w.experts));
}

hipError_t Executor::SynchronizeCounts() const {
  const gufo::distributed::GpuWait wait(options_.communicator.get());
  return hipEventSynchronize(counts_ready_);
}

bool Executor::WaitCounts(std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return !ExpertMatrixRows(n_tokens) ||
         Check(SynchronizeCounts(), "expert counts", error_msg);
}

bool Executor::RouteHints(std::uint32_t n_tokens, std::string* error_msg,
                          const DeviceLayer* layer) const {
  // Every column tile past an expert's bucket still costs a dispatch and a
  // full shared-memory reservation, so the grid is cut to the real largest
  // bucket. Counts are downloaded before the shared expert; wait only for
  // that download while the shared expert continues (on the side stream in
  // overlapped passes, joined by JoinSide).
  const Config& c = config();
  routed_max_rows_ = 0;
  routed_n_tiles_ = 0;
  routed_int8_tiles_ = 0;
  routed_wide_tiles_ = 0;
  routed_down_tiles_ = 0;
  if (!ExpertMatrixRows(n_tokens)) {
    return true;
  }
  if (!Check(SynchronizeCounts(), "expert counts", error_msg)) {
    return false;
  }
  // The F16 expert GEMM launches one block per (expert, row tile of its
  // 16-padded bucket): the map is built here and uploaded ahead of the
  // launches on the same stream. Tile heights are multiples of 16, so a
  // bucket's tile count follows from its unpadded rows.
  std::uint32_t max_rows = 0;
  std::uint32_t n_tiles = 0;
  routed_tile_rows_ = RoutedTileRows(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  std::uint64_t routed = 0;
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    max_rows = std::max(max_rows, counts_host_[e]);
    routed += counts_host_[e];
  }
  // Top-k over softmax probabilities picks an expert for every slot unless
  // a token's router logits are not finite: then it picks none, and the
  // expert GEMMs would run without that token (or, for a whole pass, with
  // no tiles at all). Name the cause rather than a GEMM failure. A last-row
  // catch-up reads the counts of the whole batch it follows.
  const std::uint64_t slots =
      static_cast<std::uint64_t>(n_tokens) * c.num_experts_used;
  if (counts_tokens_ == n_tokens && routed != slots) {
    AssignError(error_msg, "router selected no expert for " +
                               std::to_string(slots - routed) + " of " +
                               std::to_string(slots) +
                               " token slots: non-finite router logits");
    return false;
  }
  routed_max_rows_ = std::max<std::uint32_t>(1, max_rows);
  const auto append = [&](std::uint32_t tile_rows) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      for (std::uint32_t j = 0;
           j < (counts_host_[e] + tile_rows - 1) / tile_rows; ++j) {
        tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      }
    }
  };
  routed_tile_cols_ = qwen4exp_mmq_routed_tile_cols_for_counts(
      counts_host_, static_cast<int>(c.num_experts));
  if (layer != nullptr && Int8Experts(*layer)) {
    append(RoutedInt8TileRows(static_cast<std::uint32_t>(routed_tile_cols_)));
    routed_int8_tiles_ = n_tiles;
  } else if (prefill_phase) {
    // Prefill batches: one map of 128-token tiles serves the paired gate/up
    // and the down projections.
    append(128);
    routed_wide_tiles_ = n_tiles;
  } else {
    append(routed_tile_rows_);
    routed_n_tiles_ = n_tiles;
    append(128);
    routed_down_tiles_ = n_tiles - routed_n_tiles_;
  }
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}

bool Executor::Experts(const DeviceTensor& w, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_rows, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::string* error_msg,
                       qwen4exp_mmq_progress* launch) const {
  if (w.format_state != nullptr) [[unlikely]] {
    return StageLinear(w, {x, n_rows, n_used, ids}, out, n_tokens, error_msg);
  }
  const int M = static_cast<int>(w.rows);
  const int K = static_cast<int>(w.cols);
  const int E = static_cast<int>(w.experts);
  const int T = static_cast<int>(n_rows);
  const int U = static_cast<int>(n_used);
  // The vector entries loop over column chunks, so the decode-time down
  // projection (top-k rows, one expert each) stays on them as well.
  // Verification keeps the same quantization and reduction as single-token
  // decoding even when top-k expansion produces more than 32 slot rows.
  const bool tiled =
      (prefill_phase || n_rows > 4 * kVecBatch) && MatrixRows(n_tokens);
  if (tiled) {
    RoutedHints(w, n_tokens);
  }
  int rc = -1;
  if (!tiled) {
    rc = qwen4exp_mmq_moe_vec(static_cast<int>(w.type), w.data, x, ids, out, M,
                              K, T, E, U, stream_, nullptr, nullptr, launch);
  } else {
    switch (w.type) {
      case GgmlType::kQ4_K:
        rc = qwen4exp_mmq_q4_K_moe_raw(w.data, x, ids, out, M, K, T, E, U,
                                       stream_);
        break;
      case GgmlType::kQ5_K:
        rc = qwen4exp_mmq_q5_K_moe_raw(w.data, x, ids, out, M, K, T, E, U,
                                       stream_);
        break;
      case GgmlType::kQ5_1:
        rc = qwen4exp_mmq_q5_1_moe_raw(w.data, x, ids, out, M, K, T, E, U,
                                       stream_);
        break;
      case GgmlType::kQ8_0:
        rc = qwen4exp_mmq_q8_0_moe_raw(w.data, x, ids, out, M, K, T, E, U,
                                       stream_);
        break;
      case GgmlType::kQ6_K:
        rc = qwen4exp_mmq_q6_K_moe_raw(w.data, x, ids, out, M, K, T, E, U,
                                       stream_);
        break;
      default:
        break;
    }
  }
  if (rc != 0) {
    AssignError(error_msg, "expert GEMM failed");
    return false;
  }
  return true;
}

bool Executor::GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                            const float* x, const std::int32_t* ids, float* out,
                            std::uint32_t n_tokens, std::uint32_t n_used,
                            std::string* error_msg,
                            qwen4exp_mmq_progress* launch) const {
  if (a.format_state != nullptr || b.format_state != nullptr) [[unlikely]] {
    const ext::qwen::qwen4exp::LinearJob jobs[] = {{ToTensor(a), out},
                                                   {ToTensor(b), s_.up_e}};
    if (!StageGroup(jobs, {x, n_tokens, n_used, ids}, n_tokens, error_msg))
      return false;
    Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
           stream_);
    return true;
  }
  const bool same_shape = a.type == b.type && a.rows == b.rows &&
                          a.cols == b.cols && a.experts == b.experts;
  if (!MatrixRows(n_tokens) && n_used <= 32 && same_shape &&
      (a.type == GgmlType::kQ4_K || a.type == GgmlType::kQ5_K ||
       a.type == GgmlType::kQ6_K || a.type == GgmlType::kQ8_0)) {
    // The shared expert quantized the same rows (or their producer did).
    const void* ready = ReadyQ8(x, n_tokens, a.cols);
    if ((gate_groups_ != nullptr
             ? qwen4exp_mmq_moe_gated_vec_routed(
                   static_cast<int>(a.type), a.data, b.data, x, ready, ids,
                   gate_groups_, out, static_cast<int>(a.rows),
                   static_cast<int>(a.cols), static_cast<int>(n_tokens),
                   static_cast<int>(a.experts), static_cast<int>(n_used),
                   stream_)
         : ready != nullptr
             ? qwen4exp_mmq_moe_gated_vec_preq(
                   static_cast<int>(a.type), a.data, b.data, ready, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_, launch)
             : qwen4exp_mmq_moe_gated_vec(
                   static_cast<int>(a.type), a.data, b.data, x, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_, launch)) != 0) {
      AssignError(error_msg, "gated expert vector projection failed");
      return false;
    }
    return true;
  }
  if (!ExpertMatrixRows(n_tokens) && same_shape) {
    if (qwen4exp_mmq_moe_vec(
            static_cast<int>(a.type), a.data, x, ids, out,
            static_cast<int>(a.rows), static_cast<int>(a.cols),
            static_cast<int>(n_tokens), static_cast<int>(a.experts),
            static_cast<int>(n_used), stream_, b.data, s_.up_e) != 0) {
      AssignError(error_msg, "expert vector pair GEMM failed");
      return false;
    }
  } else if (same_shape && a.type == GgmlType::kQ4_K) {
    // The wide Q4_K path shares its gather and tiled quantization as well.
    RoutedHints(a, n_tokens);
    if (qwen4exp_mmq_q4_K_moe_pair_unique(
            a.data, b.data, x, ids, out, s_.up_e, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used),
            stream_) != 0) {
      AssignError(error_msg, "expert pair GEMM failed");
      return false;
    }
  } else if (!Experts(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
             !Experts(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens,
                      error_msg)) {
    return false;
  }
  Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
         stream_);
  return true;
}

bool Executor::FusedDownInput(const DeviceLayer& l) const {
  const Config& c = config();
  const auto& g = l.ffn_gate_exps;
  const auto& u = l.ffn_up_exps;
  const auto& d = l.ffn_down_exps;
  return moe_down_q8_state_ != nullptr && g.format_state == nullptr &&
         u.format_state == nullptr && d.format_state == nullptr &&
         g.type == u.type && g.rows == u.rows && g.cols == u.cols &&
         g.experts == u.experts && g.rows <= c.expert_ff &&
         qwen4exp_mmq_moe_down_view(static_cast<int>(g.rows)) &&
         g.rows <= kMoeDownQ8Rows && c.num_experts_used > 1 &&
         c.num_experts_used <= 32 && d.cols == g.rows &&
         (g.type == GgmlType::kQ4_K || g.type == GgmlType::kQ5_K ||
          g.type == GgmlType::kQ6_K || g.type == GgmlType::kQ8_0) &&
         (d.type == GgmlType::kQ5_1 || d.type == GgmlType::kQ5_K ||
          d.type == GgmlType::kQ6_K || d.type == GgmlType::kQ8_0);
}

bool Executor::OneExpertLaunch(const DeviceLayer& l,
                               std::uint32_t n_tokens) const {
  const auto& g = l.ffn_gate_exps;
  return qwen4exp_mmq_moe_one_launch(
      static_cast<int>(g.type), static_cast<int>(l.ffn_down_exps.type),
      static_cast<int>(g.rows), static_cast<int>(g.cols),
      static_cast<int>(config().num_experts_used), static_cast<int>(n_tokens));
}

bool Executor::FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const {
  // Model geometry and Q8_0 or packed BF16 projections only: a mixer in
  // another format keeps the separate kernels.
  const Config& c = config();
  // A multi-session batch keeps every row's decode arithmetic up to
  // kFusedMixerRows (its batched projections match the scalar rows). At rank
  // 320 (a second Q8 block per lane) the wider launches measured slower.
  const std::uint32_t limit =
      batch_mixer_rows_ && c.hc_low_rank <= 256 ? kFusedMixerRows : kVecBatch;
  return hc_fused_state_ != nullptr && !prefill_phase && n_tokens <= limit &&
         c.hc_count == 4 && c.MatchGeometry().has_value() &&
         ((m.down.type == GgmlType::kQ8_0 && m.up.type == GgmlType::kQ8_0) ||
          (m.down.packed() && m.up.packed())) &&
         m.down.rows == c.hc_low_rank && m.down.cols == c.HcDim() &&
         m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
}

void Executor::Combine(float* res, const float* gamma, std::uint32_t n_tokens,
                       const float* inject_w, const DeviceMixer* next) const {
  const Config& c = config();
  inject_fused_ = nullptr;
  // The term of the write this combine reads (a fused steering pass).
  const hip::SteeringTerm steer = std::exchange(steer_, {});
  const bool moe_vec = std::exchange(moe_vec_pending_, false);
  const bool fuse_next =
      next != nullptr && gamma != nullptr && FusedMixer(*next, n_tokens);
  if (moe_vec && !fuse_next)
    PendingMoeEpilogue(n_tokens);
  // Wide batches hand the next mixer an F16 norm for its epilogue and the
  // same norm quantized into the tiled Q8 layout for its W8A8 down
  // projection: half the bytes for the combine and the epilogue, and no
  // separate activation pass for the projection.
  xn_half_ =
      !fuse_next && wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr;
  xn_q8_ready_ = {};  // s_.xn is rewritten (or left stale) below
  // Packed BF16 mixers multiply the norm itself, not its Q8 codes.
  const bool packed_next = next != nullptr && next->down.packed();
  void* const xn_q8t = packed_next ? nullptr : s_.xn_q8t;
  // The next mixer's inject pass reads only the F16 norm written here.
  const float* fused_inject = xn_half_ && n_tokens >= 96 ? inject_w : nullptr;
  const bool defer = defer_residual_;
  defer_residual_ = false;
  const bool deferred = res_deferred_;
  res_deferred_ = false;
  if (moe_pending_) {
    // The MoE epilogue was deferred to this combine (see Moe), and with it
    // the previous combine's residual update when that was deferred too.
    moe_pending_ = false;
    const bool f32 = std::exchange(moe_pending_f32_, false);
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    const float* fused_w = deferred ? fused_inject : nullptr;
    // Beside F32 expert rows the residual keeps its precision, too.
    std::uint16_t* res16 =
        res16_ok_ && !f32 && res == s_.res ? s_.res16 : nullptr;
    if (res16 == nullptr)
      EnsureRes32(n_tokens);
    const auto combine = [&](auto launch, const auto* rows,
                             std::size_t stride) {
      return launch(res, rows, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1,
                    c.num_experts_used, s_.inject, inject_parts_, gamma,
                    s_.xn_half, xn_q8t, n_tokens, c.hidden_size, c.hc_count,
                    c.rms_eps, stream_, deferred ? s_.block_out : nullptr,
                    deferred ? s_.hc_defer_w : nullptr, s_.inject, fused_w,
                    res16, res16_live_, steer, XnHalfPad(), stride);
    };
    if (wide_mixer_ && MatrixRows(n_tokens) &&
        (f32 ? combine(&HcCombineMoeF32, s_.down_e, 0)
             : combine(&HcCombineMoeF16, down, expert_stride_))) {
      inject_fused_ = fused_w;
      if (res16 != nullptr)
        res16_live_ = true;
      return;
    }
    EnsureRes32(n_tokens);
    if (deferred) {
      HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                      stream_);
    }
    if (f32)
      MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                      s_.router + c.num_experts, c.num_experts + 1,
                      s_.block_out, n_tokens, c.num_experts_used, c.hidden_size,
                      stream_);
    else
      MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                         s_.router + c.num_experts, c.num_experts + 1,
                         s_.block_out, n_tokens, c.num_experts_used,
                         c.hidden_size, stream_, expert_stride_);
  }
  const bool defer_now = xn_half_ && defer && c.hc_count == 4;
  // A deferring F16 combine only reads the residual: it may stay BF16.
  const bool read16 = res16_live_ && !deferred && defer_now && res == s_.res;
  if (!read16)
    EnsureRes32(n_tokens);
  if (deferred) {
    // Only a fused MoE combine follows a deferring one; settle the update
    // before anything else reads the residual.
    HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                    stream_);
  }
  if (xn_half_) {
    // The FFN combine that follows rereads this block output (42 MB at
    // 4,096 tokens) instead of this combine writing the residual and the
    // next reading it back (168 MB each).
    res_deferred_ =
        HcCombineF16(res, s_.block_out, s_.inject, inject_parts_, gamma,
                     s_.xn_half, xn_q8t, n_tokens, c.hidden_size, c.hc_count,
                     c.rms_eps, stream_, defer_now ? s_.hc_defer_w : nullptr,
                     s_.inject, defer_now ? fused_inject : nullptr,
                     read16 ? s_.res16 : nullptr, steer, XnHalfPad());
    if (res_deferred_)
      inject_fused_ = fused_inject;
    return;
  }
  // A decode batch's next mixer quantizes xn for its down projection: the
  // combine writes those rows as well, or joins that mixer's single launch.
  if (fuse_next) {
    pending_combine_ = {next,      res,           gamma, s_.block_out,
                        s_.inject, inject_parts_, s_.xn, s_.xn_q8_1,
                        n_tokens,  moe_vec,       steer, steer_scales_};
    if (!packed_next)
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  if (!MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim()) &&
      HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                    s_.xn_q8_1, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
                    stream_, steer, steer_scales_)) {
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_, false, steer,
            steer_scales_);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only,
                     bool no_f32) const {
  const Config& c = config();
  if (!normed)
    EnsureRes32(n_tokens);  // the mixer's grouped norm reads the residual
  mixed_q8_ready_ = {};     // `mixed` is rewritten below
  if (!normed && !half_only && !no_f32 && pending_combine_.mixer == nullptr &&
      FusedMixer(m, n_tokens)) {
    // The first mixer of a pass, the one after the PLE layer and the heads'
    // follow no combine. Adding zero leaves `res` as it is, and the combine's
    // norm is RmsNormRows', so they take the single launch as well.
    pending_combine_ = {&m,
                        const_cast<float*>(res),
                        m.norm.f32(),
                        mix_zeros_,
                        mix_zeros_,
                        1,
                        s_.xn,
                        s_.xn_q8_1,
                        n_tokens,
                        false,
                        {}};
    xn_half_ = false;
    xn_q8_ready_ = {};
    if (!m.down.packed())
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    normed = true;
  }
  if (pending_combine_.mixer != nullptr) {
    const PendingCombine p = pending_combine_;
    pending_combine_ = {};
    const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                              m.inject.type == GgmlType::kF32;
    if (normed && p.mixer == &m && p.res == res && p.n == n_tokens &&
        !half_only && !no_f32) {
      // The combine, both projections, SiLU and the epilogue in one launch,
      // with the outputs and producer-written Q8_1 rows of the kernels below.
      HcFusedMix mix{
          m.down.data,
          m.up.data,
          p.res,
          p.block_out,
          p.inject,
          p.inject_parts,
          p.gamma,
          p.xn,
          p.xn_q8,
          s_.lo,
          s_.lo_q8_1,
          static_cast<std::uint32_t>(
              qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 *
              32),
          fused_inject ? m.inject.f32() : nullptr,
          mixed,
          s_.mixed_q8_1,
          fused_inject ? inject : nullptr,
          c.hidden_size,
          c.hc_count,
          c.hc_low_rank,
          c.rms_eps,
          1.0F / static_cast<float>(c.hc_count)};
      if (mix_next_ != nullptr && !mix_next_->empty()) {
        const auto [data, size] = DecodeWeights(*mix_next_, n_tokens);
        mix.next = data;
        mix.next_bytes = std::min(kMixNextBytes, size) / 16 * 16;
      }
      mix.steer = p.steer;
      if (m.down.packed()) {
        mix.weights = HcMixWeights::kC12;
        mix.down = m.down.c12;
        mix.down_side = m.down.c12_side;
        mix.up = m.up.c12;
        mix.up_side = m.up.c12_side;
      }
      if (p.moe) {
        mix.moe_out = s_.down_e;
        mix.moe_weights = s_.weights;
        mix.moe_shared = s_.shexp_out;
        mix.moe_gate = s_.router + c.num_experts;
        mix.moe_gate_stride = c.num_experts + 1;
        mix.moe_k = c.num_experts_used;
        mix.moe_block_out = s_.block_out;
      }
      mix.mark = step_reader_.Stage(true);
      // Past a vector batch the projections that follow quantize their own
      // input.
      const bool vec_rows = n_tokens <= kVecBatch;
      if (!vec_rows)
        mix.mixed_q8 = nullptr;
      if (options_.ops->hc_mix_q8_fused(hc_fused_state_, mix, n_tokens, stream_,
                                        p.steer_scales)) {
        if (step_reader_.active()) {
          for (const DeviceTensor* w : {&m.down, &m.up}) {
            const auto [data, size] = DecodeWeights(*w, n_tokens);
            step_reader_.Reads(data, size);
          }
        }
        inject_fused_ = nullptr;
        q8t_src_ = nullptr;
        half_src_ = nullptr;
        if (vec_rows)
          mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
        inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
        return inject == nullptr || m.inject.empty() || fused_inject ||
               Dense(m.inject, s_.xn, inject, n_tokens, error_msg);
      }
      step_reader_.Unmarked();
      // An ops override may decline a steered mix (Qwen4expOps): the combine
      // and the mixer then run unfused below, as they would without it.
      if (p.steer.v == nullptr) {
        AssignError(error_msg, "fused HC mixer failed");
        return false;
      }
    }
    // Another mixer follows after all: run the combine Combine left.
    if (p.moe)
      PendingMoeEpilogue(p.n);
    HcCombineQ8_1(p.res, p.block_out, p.inject, p.inject_parts, p.gamma, p.xn,
                  p.xn_q8, p.n, c.hidden_size, c.hc_count, c.rms_eps, stream_,
                  p.steer, p.steer_scales);
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  if (!normed) {
    xn_half_ = false;
    xn_q8_ready_ = {};
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
    if (m.down.packed() && wide_mixer_ && MatrixRows(n_tokens)) {
      // A packed mixer's wide route reads the F16 norm a combine would write.
      NarrowActivationRows(s_.xn, s_.xn_half, n_tokens, c.HcDim(),
                           XnHalfStride(), stream_);
      xn_half_ = true;
    }
  }
  const bool extras = n_tokens <= options_.max_batch &&
                      c.hidden_size <= model_->max_half_cols();
  const bool packed = m.down.packed() && m.up.packed();
  const bool fused_projection =
      xn_half_ && (n_tokens >= 96 || packed) && extras && c.hc_count == 4 &&
      c.hidden_size % 64 == 0 && c.hc_low_rank % 64 == 0 &&
      (packed ||
       (m.down.type == GgmlType::kQ8_0 && m.up.type == GgmlType::kQ8_0)) &&
      m.down.rows == c.hc_low_rank && m.up.rows == c.HcDim() &&
      m.up.cols == c.hc_low_rank;
  if (packed && xn_half_ && !fused_projection) {
    AssignError(error_msg, "packed HC mixer refused its input");
    return false;
  }
  if (packed && fused_projection) {
    if (!HcDownF16Gemm(DenseWeights::kC12, m.down.c12, s_.xn_half,
                       XnHalfStride(), reinterpret_cast<__half*>(s_.hc_gate),
                       n_tokens, c.hc_low_rank, c.HcDim(), stream_)) {
      AssignError(error_msg, "packed HC down projection failed");
      return false;
    }
  } else if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                       reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                       c.hc_low_rank, c.HcDim(), stream_)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    if (xn_half_) {
      if (!W8A8Gemm(m.down.data, s_.xn_q8t, s_.lo, n_tokens, m.down.rows,
                    m.down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
      return false;
    }
    const float scale = 1.0F / static_cast<float>(c.hc_count);
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
    if (!MatrixRows(n_tokens) && m.up.type == GgmlType::kQ8_0 &&
        m.up.cols == c.hc_low_rank &&
        SiluScaleQ8_1(s_.lo, scale, n_tokens, c.hc_low_rank, lo_q8_cols,
                      s_.lo_q8_1, stream_)) {
      const Q8Input lo{s_.lo, s_.lo_q8_1, n_tokens, c.hc_low_rank};
      if (!Dense(m.up, lo, s_.hc_gate, error_msg)) {
        return false;
      }
    } else {
      SiluScale(s_.lo, scale,
                static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
      if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
        return false;
      }
    }
  }
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
  // The previous combine already wrote these partials from the same norm.
  const bool inject_done = fused_inject && inject == s_.inject &&
                           inject_fused_ != nullptr &&
                           inject_fused_ == m.inject.f32();
  inject_fused_ = nullptr;
  // A separate inject projection (BF16 or F16 rows) narrows its own input
  // into the cached half buffer. Keep the full mixed row available for the
  // projections that follow in that case: they narrow it again.
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  half_only = half_only && !separate_inject;
  no_f32 = no_f32 && !separate_inject;
  const float* xn = s_.xn;
  const bool vectorized =
      xn_half_ ||
      (MatrixRows(n_tokens) && c.hc_count == 4 && c.hidden_size % 4 == 0);
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  if (xn_half_) {
    if (fused_projection) {
      if (!HcMixF16Gemm(packed ? DenseWeights::kC12 : DenseWeights::kQ8_0,
                        packed ? m.up.c12 : m.up.data,
                        reinterpret_cast<const __half*>(s_.hc_gate), s_.xn_half,
                        fused_inject && !inject_done ? m.inject.f32() : nullptr,
                        half_only || no_f32 ? nullptr : mixed,
                        static_cast<__half*>(s_.x_half),
                        half_only ? nullptr : s_.x_q8t, inject, n_tokens,
                        c.hidden_size, c.hc_low_rank, stream_,
                        HalfStride(c.hidden_size), XnHalfPad())) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(
          s_.xn_half, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
          mixed, extras ? static_cast<__half*>(s_.x_half) : nullptr,
          extras ? s_.x_q8t : nullptr, inject, n_tokens, c.hidden_size, stream_,
          HalfStride(c.hidden_size), XnHalfPad());
    }
    if (extras) {
      half_src_ = mixed;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_stride_ = HalfStride(c.hidden_size);
      half_bf16_ = false;
      if (!half_only || !fused_projection) {
        q8t_src_ = mixed;
        q8t_rows_ = n_tokens;
        q8t_cols_ = c.hidden_size;
      }
    }
  } else if (vectorized) {
    HcMixEpilogueVec4(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_);
  } else {
    // A decode batch's projections of `mixed` share its Q8_1 rows, which
    // the epilogue writes as it stores them.
    const bool q8 = !MatrixRows(n_tokens) && UnpaddedQ8(c.hidden_size);
    HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                  mixed, inject, n_tokens, c.hidden_size, c.hc_count, stream_,
                  q8 ? s_.mixed_q8_1 : nullptr);
    if (q8) {
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
    }
  }
  inject_parts_ = fused_inject ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                             : HcInjectParts(c.hidden_size))
                               : 1;
  if (separate_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (xn_half_) {
      xn_q8_ready_ = {};
      RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                  c.rms_eps, stream_);
    }
    if (!Dense(m.inject, xn, inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::PleFetch(Session& session, std::span<const std::int32_t> tokens,
                        bool speculative, std::string* error_msg) const {
  if (ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  // Rows a previous pass prefetched are ready by the PLE layer; any others
  // are read now, and that layer waits for them.
  ple_cold_ = true;
  if ((prefetch_.pending || prefetch_.ready) && !speculative &&
      session.ngram_ == prefetch_.before) {
    // A cache checkpoint or another step budget can end this chunk before
    // or after the hinted one. Rows are per token, so a common prefix still
    // serves every token both cover.
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(tokens, prefetch_.tokens).in1 - tokens.begin());
    if (shared == tokens.size() || shared == prefetch_.tokens.size()) {
      prefetch_.claimed = shared;
      ple_pending_ = true;
      if (shared == prefetch_.tokens.size()) {
        session.ngram_ = prefetch_.after;
      } else {
        HashNgramRows(
            c, session.ngram_, tokens,
            std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
      }
      if (shared == tokens.size()) {
        ple_cold_ = false;
        return true;
      }
      // Only one table read runs at a time: finish the prefetch, which had a
      // whole chunk to complete, then read the rows past it.
      FinishPrefetch();
      const auto rest = tokens.subspan(shared);
      const auto rows = rest.size() * c.ple_heads;
      HashNgramRows(c, session.ngram_, rest,
                    std::span<std::uint32_t>(host_rows_.data(), rows));
      const NgramGatherOwner owner{rows, &session.ngram_counters_};
      prefetch_.tail = ngram_->StartRead(
          std::span<const std::uint32_t>(host_rows_.data(), rows),
          std::span<float>(host_emb_ + shared * c.PleEmbeddingDim(),
                           rest.size() * c.PleEmbeddingDim()),
          std::span(&owner, 1));
      if (!prefetch_.tail) {
        prefetch_.claimed = 0;
        prefetch_.ready = false;
        ple_pending_ = false;
        AssignError(error_msg, "n-gram table read could not start");
      }
      return prefetch_.tail;
    }
  }
  FinishPrefetch();
  // Only proper prefixes need snapshots; the full batch keeps its live state.
  if (speculative) {
    for (std::uint32_t i = 0; i < n; ++i) {
      HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  } else {
    HashNgramRows(c, session.ngram_, tokens,
                  std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
  }
  const NgramGatherOwner owner{n * c.ple_heads, &session.ngram_counters_};
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), n * c.ple_heads),
      std::span<float>(host_emb_,
                       static_cast<std::size_t>(n) * c.PleEmbeddingDim()),
      std::span(&owner, 1));
  if (!ple_pending_) {
    AssignError(error_msg, "n-gram table read could not start");
  }
  return ple_pending_;
}

bool Executor::WaitPle(std::string* error_msg) const {
  bool ok = ple_pending_;
  if (ok && prefetch_.claimed != 0) {
    FinishPrefetch();
    ok = prefetch_.ready;
    if (ok) {
      std::copy_n(prefetch_.rows.data(),
                  prefetch_.claimed * config().PleEmbeddingDim(), host_emb_);
    }
    if (prefetch_.tail)
      ok = ngram_->WaitRead() && ok;
    prefetch_.ready = false;
    prefetch_.claimed = 0;
    prefetch_.tail = false;
  } else if (ok) {
    ok = ngram_->WaitRead();
  }
  ple_pending_ = false;
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

void Executor::PrefetchPle(const Session& session,
                           std::span<const std::int32_t> next) const {
  const Config& c = config();
  if (ple_pending_ || prefetch_.pending || next.empty() ||
      next.size() > options_.max_batch) {
    return;
  }
  // Hashed from the history after this batch, which PleFetch already
  // advanced; the session keeps it until the next batch claims the rows.
  prefetch_.ready = false;
  prefetch_.before = session.ngram_;
  prefetch_.after = session.ngram_;
  const std::span<std::uint32_t> rows(host_rows_.data(),
                                      next.size() * c.ple_heads);
  HashNgramRows(c, prefetch_.after, next, rows);
  prefetch_.tokens.assign(next.begin(), next.end());
  const std::size_t count = next.size() * c.PleEmbeddingDim();
  if (prefetch_.rows.size() < count) {
    prefetch_.rows.resize(count);
  }
  const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
  prefetch_.pending =
      ngram_->StartRead(rows, std::span<float>(prefetch_.rows.data(), count),
                        std::span(&owner, 1));
}

void Executor::FinishPrefetch() const {
  if (prefetch_.pending) {
    prefetch_.ready = ngram_->WaitRead();
    prefetch_.pending = false;
  }
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, bool speculative, std::string* error_msg,
                   bool embeddings_ready,
                   std::span<PrefillCheckpoint* const> checkpoints,
                   bool projected) const {
  const Config& c = config();
  if (!embeddings_ready && !WaitPle(error_msg)) {
    return false;
  }
  if (!embeddings_ready && !prefetch_next_.empty()) {
    // A decode between layer groups first finishes the table read in
    // flight, so a pass that yields starts this one after its first decode
    // round (RunLayerHook); it still has most of the pass to complete.
    if (hook_ && prefill_phase) {
      prefetch_deferred_ = true;
    } else {
      PrefetchPle(session, prefetch_next_);
      prefetch_next_ = {};
    }
  }
  const std::uint32_t hc_dim = c.HcDim();
  if (!projected) {
    // s_.ple_emb is the coherent host buffer the n-gram reader fills. Decode
    // rows of unquantized (BF16) key and value projections read every row
    // once per block of weight rows, each read crossing to host memory (8
    // rows: 1.4 of 1.5 ms); they read a device copy instead, in s_.ple_gated,
    // which PleGate overwrites only after both projections. A decode batch
    // projects every session's rows at once instead (PleProjectRows).
    const float* emb_rows = s_.ple_emb;
    if (!MatrixRows(n) && (l.ple_key.type != GgmlType::kQ8_0 ||
                           l.ple_value.type != GgmlType::kQ8_0)) {
      if (!Check(hipMemcpyAsync(
                     s_.ple_gated, s_.ple_emb,
                     std::size_t{n} * c.PleEmbeddingDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 "n-gram rows copy", error_msg))
        return false;
      emb_rows = s_.ple_gated;
    }
    Q8Input emb;
    if (!Quantize(emb_rows, n, c.PleEmbeddingDim(), &emb, error_msg) ||
        !Dense(l.ple_key, emb, s_.ple_key, error_msg) ||
        !Dense(l.ple_value, emb, s_.ple_value, error_msg)) {
      return false;
    }
    RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
                c.hc_count, c.rms_eps, stream_);
    RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim,
                c.hc_count, c.rms_eps, stream_);
    PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
            c.hidden_size, c.hc_count, stream_);
    RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
                c.hc_count, c.rms_eps, stream_);
  }
  for (const auto* checkpoint : checkpoints)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  checkpoint->state->ple_history_, checkpoint->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_,
          s_.ple_history_scratch, s_.ple_conv,
          speculative ? session.ple_snapshots_ : RollbackRows{}, n, hc_dim,
          c.ple_conv_kernel, c.ple_ngram_size, stream_);
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  return true;
}

bool Executor::PleProjectRows(const DeviceLayer& l, const Scratch& base,
                              std::uint32_t rows) const {
  const Config& c = config();
  // Ple's Dense takes SmallGemm for these (at most kVecBatch rows per
  // segment, outside prefill); a Q8_0 or F16-uploaded projection keeps the
  // per-session route.
  const auto small = [&](const DeviceTensor& w) {
    return !w.empty() && w.format_state == nullptr && !w.f16_projection &&
           (w.type == GgmlType::kF32 || w.type == GgmlType::kBF16 ||
            w.type == GgmlType::kF16) &&
           w.cols == c.PleEmbeddingDim();
  };
  if (prefill_phase || !small(l.ple_key) || !small(l.ple_value) ||
      ple_emb_dev_ == nullptr || rows > kRouteRows)
    return false;
  const auto aligned = [](const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
  };
  if (!aligned(l.ple_key.data) || !aligned(l.ple_value.data) ||
      !aligned(ple_emb_dev_) || l.ple_key.cols % (32 * 4 * 4) != 0)
    return false;
  // The embeddings sit in host-coherent memory, uncached on the GPU, and
  // every weight row's wave rereads all of them: project from a device copy
  // (the same floats).
  if (hipMemcpyAsync(ple_emb_dev_, base.ple_emb,
                     std::size_t{rows} * c.PleEmbeddingDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_) != hipSuccess)
    return false;
  const std::uint32_t hc_dim = c.HcDim();
  // A BF16 projection's 12.25-bit copy in groups of decode rows, as a
  // session's own decode projects them (DenseBatch): the same products and
  // order for every row, a quarter fewer bytes.
  const auto project = [&](const DeviceTensor& w, float* out) {
    if (w.c12 != nullptr) {
      const C12Weights c12{w.c12, w.c12_side, w.type == GgmlType::kBF16};
      bool done = true;
      for (std::uint32_t r0 = 0; r0 < rows && done; r0 += kVecBatch) {
        const std::uint32_t n = std::min(kVecBatch, rows - r0);
        done = SmallGemmC12(c12, ple_emb_dev_ + std::size_t{r0} * w.cols,
                            out + std::size_t{r0} * w.rows, n, w.rows, w.cols,
                            stream_);
      }
      if (done)
        return true;
    }
    return SmallGemmWholeRows(w.data, SmallType(w.type), ple_emb_dev_, out,
                              rows, w.rows, w.cols, stream_);
  };
  if (!project(l.ple_key, base.ple_key) ||
      !project(l.ple_value, base.ple_value))
    return false;
  RmsNormRows(base.ple_key, l.ple_norm_key.f32(), base.ple_key, rows, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(base.res, l.ple_norm_query.f32(), base.ple_query, rows, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  PleGate(base.ple_key, base.ple_query, base.ple_value, base.ple_gated, rows,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(base.ple_gated, l.ple_norm_conv.f32(), base.ple_norm, rows,
              hc_dim, c.hc_count, c.rms_eps, stream_);
  return true;
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output,
                               GdnCheckpoint checkpoint) const {
  const ext::qwen::qwen4exp::LinearAttentionArgs args{
      s, n_tokens, speculative, projections_ready, project_output, checkpoint};
  if (!stages_->LinearAttention(StageCtx(&l, n_tokens, error_msg), args, x,
                                out))
    return false;
  if (project_output && l.mixer_split && !AllReduce(out, n_tokens, error_msg))
    return false;
  if (project_output)
    SteerOutput(l, out, n_tokens, false);
  if (reduce_output_hook_ && project_output && &l != &model_->mtp()) {
    return stages_->ReduceOutput(StageCtx(&l, n_tokens, error_msg), out,
                                 n_tokens, config().hidden_size,
                                 ext::qwen::qwen4exp::StageOutputKind::kMixer);
  }
  return true;
}

bool Executor::HasMixerInputLora(const DeviceLayer& l) const noexcept {
  if (!pass_lora_)
    return false;
  return l.linear ? LoraAt(l, kLoraSsmQkv) || LoraAt(l, kLoraSsmGate)
                  : LoraAt(l, kLoraAttnQ) || LoraAt(l, kLoraAttnK) ||
                        LoraAt(l, kLoraAttnV);
}

// Each pair writes its own GGUF columns. A stacked matrix projection
// leaves its input in x_half; packed verification always reads F32 rows.
void Executor::AddMixerInputs(const DeviceLayer& l, const float* x,
                              std::uint32_t rows,
                              hip::LowRankRegime regime) const {
  if (!pass_lora_)
    return;
  const auto& stack = l.linear ? l.ssm_in : l.attn_qkv;
  const auto pitch = stack.empty() ? 0U : stack.rows;
  const bool half = pitch && regime == hip::LowRankRegime::Matrix &&
                    rows <= scratch_rows_ && DenseF16Route(stack, rows);
  const auto add = [&](LoraSlot slot, float* out) {
    if (const auto site = LoraAt(l, slot)) {
      if (half) {
        pass_lora_->AddFp16(*site, s_.x_half, out, rows, regime, stream_,
                            pitch);
        ++lora_half_adds_;
      } else {
        pass_lora_->Add(*site, x, out, rows, regime, stream_, pitch);
      }
    }
  };
  if (l.linear) {
    add(kLoraSsmQkv, pitch ? s_.qkvz : s_.qkv);
    add(kLoraSsmGate, pitch ? s_.qkvz + l.heads.SsmConvChannels() : s_.z);
  } else {
    const auto qg = 2 * l.heads.AttentionQDim();
    add(kLoraAttnQ, s_.qg);
    add(kLoraAttnK, pitch ? s_.qg + qg : s_.k);
    add(kLoraAttnV, pitch ? s_.qg + qg + l.heads.AttentionKvDim() : s_.v);
  }
}

bool Executor::RecurrenceInParts(const DeviceLayer& l, Session::LinearState& s,
                                 float* out, std::uint32_t n_tokens,
                                 std::uint32_t part, __half* gated_half,
                                 std::uint32_t half_stride,
                                 const GdnCheckpoint& checkpoint,
                                 std::string* error_msg) const {
  const Config& c = config();
  const MixerHeads& heads = l.heads;
  const std::size_t channels = heads.SsmConvChannels();
  const std::size_t rows = l.ssm_in.rows;
  const std::size_t value_dim = heads.SsmValueDim();
  const std::size_t x_stride = HalfStride(l.ssm_in.cols) != 0
                                   ? HalfStride(l.ssm_in.cols)
                                   : l.ssm_in.cols;
  const std::size_t gated_stride = half_stride != 0 ? half_stride : value_dim;
  // On every exit the main stream follows the side stream, which writes this
  // pass's buffers and the state.
  struct Join {
    const Executor& e;
    bool pending = false;
    ~Join() {
      if (pending)
        (void)hipStreamSynchronize(e.side_stream_);
    }
  } join{*this};
  const auto fork = [&] {
    return Check(hipEventRecord(side_start_, stream_), "side stream fork",
                 error_msg) &&
           Check(hipStreamWaitEvent(side_stream_, side_start_, 0),
                 "side stream fork", error_msg);
  };
  const auto wait_for_part = [&] {
    return Check(hipStreamWaitEvent(stream_, side_done_, 0), "side stream join",
                 error_msg);
  };
  const auto project_output = [&](std::uint32_t first, std::uint32_t tokens) {
    if (out == nullptr ||
        DenseF16Gemm(WeightsOf(l.ssm_out), DenseRowsOf(l.ssm_out),
                     gated_half + first * gated_stride,
                     out + std::size_t{first} * l.ssm_out.rows, tokens,
                     l.ssm_out.rows, l.ssm_out.cols, stream_, half_stride))
      return true;
    AssignError(error_msg, "SSM output F16 GEMM failed");
    return false;
  };
  const std::uint32_t parts = n_tokens / part;
  for (std::uint32_t i = 0; i < parts; ++i) {
    const std::uint32_t first = i * part;
    const std::uint32_t tokens = i + 1 == parts ? n_tokens - first : part;
    // The checkpoints that end inside this part, counted from its start.
    PassCheckpoints raw_rows;
    GdnCheckpoint captures;
    for (std::uint32_t j = 0; j < checkpoint.count; ++j) {
      const std::uint32_t end = checkpoint.tokens[j];
      if (end <= first || end > first + tokens)
        continue;
      captures.state[captures.count] = checkpoint.state[j];
      captures.history[captures.count] = checkpoint.history[j];
      captures.tokens[captures.count++] = end - first;
      raw_rows.tokens[raw_rows.count++] = end - first;
    }
    float* const qkvz = s_.qkvz + first * rows;
    float* const convolved = s_.conv_scratch + first * channels;
    // A later part's convolution continues from the raw rows before it.
    const float* const history = i == 0 ? s.conv_state : qkvz - 3 * rows;
    if (!DenseF16SsmGemm(
            WeightsOf(l.ssm_in), DenseRowsOf(l.ssm_in),
            static_cast<const __half*>(s_.x_half) + first * x_stride,
            l.ssm_conv1d.f32(), history, qkvz, convolved, tokens, l.ssm_in.rows,
            l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_, raw_rows,
            nullptr, nullptr, x_stride, i == 0 ? 0 : l.ssm_in.rows)) {
      AssignError(error_msg, "SSM input F16 GEMM failed");
      return false;
    }
    if (!fork() || (i != 0 && !wait_for_part()))
      return false;
    join.pending = true;
    if (!GatedDeltaNet(
            qkvz, l.ssm_in.rows, qkvz + channels, l.ssm_in.rows,
            s_.alpha_beta + std::size_t{first} * 2 * heads.ssm_v,
            l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(),
            s.conv_state, convolved, nullptr, nullptr, nullptr, s.state,
            s_.gdn_out + first * value_dim, nullptr, {}, {}, tokens,
            heads.ssm_k, heads.ssm_v, heads.ssm_dim, c.ssm_conv_kernel, true,
            true, c.rms_eps, side_stream_,
            gated_half != nullptr ? gated_half + first * gated_stride : nullptr,
            captures, half_stride, nullptr, nullptr, nullptr, {},
            i == 0 ? PendingFor(s) : GdnPending{})) {
      AssignError(error_msg, "DeltaNet launch failed");
      return false;
    }
    if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
               error_msg) ||
        (i != 0 && !project_output(first - part, part)))
      return false;
  }
  if (!wait_for_part())
    return false;
  join.pending = false;
  return project_output((parts - 1) * part, n_tokens - (parts - 1) * part);
}

bool Executor::DefaultLinearAttention(const DeviceLayer& l,
                                      Session::LinearState& s, const float* x,
                                      float* out, std::uint32_t n_tokens,
                                      bool speculative, std::string* error_msg,
                                      bool projections_ready,
                                      bool project_output,
                                      GdnCheckpoint checkpoint) const {
  const Config& c = config();
  const MixerHeads& heads = l.heads;
  const std::uint32_t channels = heads.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = heads.SsmValueDim();
  GdnZTail tail;
  bool convolved = false;
  bool in_parts = false;
  hipEvent_t z_ready = nullptr;
  // Until GatedDeltaNet queues its wait for the Z rows, every exit orders
  // the main stream after them: the side stream still writes s_.qkvz.
  struct ZJoin {
    hipStream_t stream;
    hipEvent_t event = nullptr;
    ~ZJoin() {
      if (event != nullptr)
        (void)hipStreamWaitEvent(stream, event, 0);
    }
  } z_join{stream_};
  if (!l.ssm_in.empty()) {
    // Wide prefill convolves QKV in the projection's LDS tile. The raw
    // boundary rows remain available for the rolling history update.
    if (!projections_ready && !speculative && WideProjections(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.ssm_in, n_tokens) &&
        !HasMixerInputLora(l)) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols);
      // Long passes run in two parts below (RecurrenceInParts), after the
      // alpha/beta GEMM.
      in_parts = n_tokens >= kRecurrencePartsMinTokens &&
                 c.MatchGeometry().has_value();
      // The Z rows feed only the output norm: in shorter passes the side
      // stream computes them beside the convolution boundary and the
      // alpha/beta GEMM; the recurrence waits for them. With the
      // shared-expert overlap on ROCm 10.1: pp512 1,287 -> 1,330 tok/s,
      // pp2048 and pp4096 within 1 %.
      convolved =
          in_parts ||
          DenseF16SsmGemm(
              WeightsOf(l.ssm_in), DenseRowsOf(l.ssm_in),
              static_cast<const __half*>(s_.x_half), l.ssm_conv1d.f32(),
              s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens, l.ssm_in.rows,
              l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_,
              [&] {
                PassCheckpoints rows;
                rows.count = checkpoint.count;
                for (std::uint32_t i = 0; i < checkpoint.count; ++i)
                  rows.tokens[i] = checkpoint.tokens[i];
                return rows;
              }(),
              side_stream_, side_start_, HalfStride(l.ssm_in.cols));
      if (convolved && !in_parts) {
        if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
                   error_msg)) {
          (void)hipStreamSynchronize(side_stream_);
          return false;
        }
        z_ready = side_done_;
        z_join.event = side_done_;
      }
    }
    const auto& w = l.ssm_in;
    if (project_output && PrefetchOutputEarly(w, n_tokens))
      Prefetch(n_tokens, &l.ssm_out, kPrefetchOutputBytes);
    qkv_stride = z_stride = w.rows;
    if (!projections_ready && !convolved) {
      // Only the epilogue needs Z. Keep a compact [QKV | Z prefix]
      // matrix, then project the remaining gates beside the recurrence.
      // No intervening stage may update either the input or the gates.
      const auto& ab = l.ssm_alpha_beta;
      const bool split =
          halo_wave32_ && default_stages_ && n_tokens >= 2 && n_tokens <= 8 &&
          !MatrixRows(n_tokens) && gdn_fused_state_ && !checkpoint.count &&
          c.ssm_conv_kernel == 4 && heads.ssm_k == 16 && heads.ssm_v == 32 &&
          heads.ssm_dim == 128 && w.rows == channels + heads.SsmValueDim() &&
          w.cols == GdnZTail::kCols && w.type == GgmlType::kQ8_0 &&
          !w.format_state && !HasMixerInputLora(l) && !ab.format_state &&
          ab.type == GgmlType::kF16 && ab.rows == 2 * heads.ssm_v &&
          ab.cols == w.cols &&
          (reinterpret_cast<std::uintptr_t>(ab.data) |
           reinterpret_cast<std::uintptr_t>(x)) %
                  16 ==
              0;
      const auto* input = split ? ReadyQ8(x, n_tokens, w.cols) : nullptr;
      if (input) {
        const auto prefix = w.rows - GdnZTail::kRows;
        const std::size_t row_bytes = core::QuantizedRowBytes(w.type, w.cols);
        auto* const launch = TrackLaunch();
        if (qwen4exp_mmq_q8_0_dense_vec_preq(w.data, nullptr, input, s_.qkvz,
                                             prefix, n_tokens, w.cols, stream_,
                                             launch)) {
          AssignError(error_msg, "Q8_0 QKV/Z prefix projection failed");
          return false;
        }
        TrackedReads(launch, w.data, prefix * row_bytes);
        qkv_stride = z_stride = prefix;
        tail = {static_cast<const std::byte*>(w.data) + prefix * row_bytes,
                input, s_.qkvz + n_tokens * prefix};
        // The recurrence beside them takes the rest.
        step_reader_.Reads(tail.weights, GdnZTail::kRows * row_bytes);
      } else if (!Dense(w, x, s_.qkvz, n_tokens, error_msg)) {
        return false;
      }
    }
    qkv = s_.qkvz;
    z = s_.qkvz + channels;
  } else if (!projections_ready) {
    if (l.ssm_qkv.format_state != nullptr || l.ssm_gate.format_state != nullptr)
        [[unlikely]] {
      const ext::qwen::qwen4exp::LinearJob jobs[] = {
          {ToTensor(l.ssm_qkv), s_.qkv}, {ToTensor(l.ssm_gate), s_.z}};
      if (!StageGroup(jobs, {x, n_tokens, 1, nullptr}, n_tokens, error_msg))
        return false;
    } else {
      Q8Input xq;
      if (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
          !Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
          !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
        return false;
      }
    }
  }
  if (!projections_ready && !convolved)
    AddMixerInputs(l, x, n_tokens, LoraRegime(n_tokens));
  if (project_output && !PrefetchOutputEarly(l.ssm_in, n_tokens))
    Prefetch(
        n_tokens, &l.ssm_out,
        n_tokens == 1 || l.ssm_out.c12 ? kPrefetchOutputBytes
                                       : kPrefetchRowsOutputBytes,
        nullptr, 0,
        n_tokens == 1 && l.ssm_out.c12 ? kPrefetchBf16Blocks : kPrefetchBlocks);
  // GatedDeltaNet runs a decode pass's alpha/beta projection itself, inside
  // its fused launch where it has one.
  GdnAlphaBeta alpha_beta;
  if (!projections_ready) {
    const auto& w = l.ssm_alpha_beta;
    if (w.format_state == nullptr && !MatrixRows(n_tokens) &&
        w.rows == 2 * heads.ssm_v &&
        (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
         w.type == GgmlType::kBF16)) {
      alpha_beta = {w.data, SmallType(w.type), x, s_.alpha_beta, w.cols};
    } else if (!Dense(w, x, s_.alpha_beta, n_tokens, error_msg)) {
      return false;
    }
  }
  // An adapted output projection keeps rows the update reads: F32, or
  // contiguous F16 rows (LaunchLowRankAddFp16), never only tiled Q8 rows.
  const auto lora = project_output ? LoraAt(l, kLoraMixerOut) : std::nullopt;
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  // A BF16 output projection uploaded as F16 takes only the F16 epilogue.
  const bool half_ssm_out =
      l.ssm_out.f16_projection && c.MatchGeometry().has_value() &&
      l.ssm_out.rows == c.hidden_size && l.ssm_out.cols == c.SsmValueDim();
  const bool tiled = MatrixRows(n_tokens) &&
                     (l.ssm_out.type == GgmlType::kQ8_0 || half_ssm_out) &&
                     n_tokens <= options_.max_batch;
  const bool half_output = tiled && c.MatchGeometry().has_value() &&
                           l.ssm_out.rows == c.hidden_size &&
                           l.ssm_out.cols == heads.SsmValueDim();
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // Shift successive rows off the 12 KiB pitch while retaining every half.
  // The existing F32 scratch has room for these slightly padded F16 rows.
  // Only the shapes the padded GEMM takes (DenseF16PaddedStride).
  const auto half_stride =
      half_output && !lora ? static_cast<std::uint32_t>(DenseF16PaddedStride(
                                 n_tokens, l.ssm_out.rows, l.ssm_out.cols))
                           : 0U;
  // A decode batch's output projection reads the epilogue's Q8_1 rows.
  const std::uint32_t value_dim = heads.SsmValueDim();
  const bool out_q8_1 = project_output && !tiled && !MatrixRows(n_tokens) &&
                        c.ssm_head_dim == 128 &&
                        l.ssm_out.type == GgmlType::kQ8_0 &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  if (in_parts) {
    // Two parts of whole 128-token tiles, the second with the rest.
    const bool output_too = project_output && half_output && !lora;
    if (!RecurrenceInParts(l, s, output_too ? out : nullptr, n_tokens,
                           n_tokens / 256 * 128, out_half, half_stride,
                           checkpoint, error_msg))
      return false;
    if (output_too)
      return true;
  } else if (!GatedDeltaNet(
                 qkv, qkv_stride, z, z_stride, s_.alpha_beta,
                 l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                 l.ssm_norm.f32(), s.conv_state, s_.conv_scratch, s_.qn, s_.kn,
                 s_.gdn_raw, s.state, s_.gdn_out,
                 tiled && !half_output && !lora ? s_.x_q8t : nullptr,
                 speculative ? s.state_snapshots : RollbackRows{},
                 speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
                 heads.ssm_k, heads.ssm_v, heads.ssm_dim, c.ssm_conv_kernel,
                 MatrixRows(n_tokens) && !speculative, convolved, c.rms_eps,
                 stream_, out_half, checkpoint, half_stride,
                 out_q8_1 ? s_.gdn_q8_1 : nullptr, z_ready,
                 n_tokens <= kVecBatch ? gdn_fused_state_ : nullptr, alpha_beta,
                 PendingFor(s), tail)) {
    AssignError(error_msg, "DeltaNet launch failed");
    return false;
  }
  z_join.event = nullptr;  // GatedDeltaNet waited for the Z rows
  if (!project_output) {
    return true;
  }
  if (half_output) {
    if (!DenseF16Gemm(WeightsOf(l.ssm_out), DenseRowsOf(l.ssm_out), out_half,
                      out, n_tokens, l.ssm_out.rows, l.ssm_out.cols, stream_,
                      half_stride)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    if (lora) {
      pass_lora_->AddFp16(*lora, out_half, out, n_tokens, LoraRegime(n_tokens),
                          stream_);
      ++lora_half_adds_;
    }
    return true;
  }
  if (tiled && !lora) {
    q8t_src_ = nullptr;
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    return true;
  }
  const bool ok =
      out_q8_1 ? Dense(l.ssm_out,
                       Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim},
                       out, error_msg)
               : Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
  if (ok && lora)
    pass_lora_->Add(*lora, s_.gdn_out, out, n_tokens, LoraRegime(n_tokens),
                    stream_);
  return ok;
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output,
                         PassCheckpoints checkpoints) const {
  const ext::qwen::qwen4exp::AttentionArgs args{s,
                                                n_tokens,
                                                pos,
                                                first_block,
                                                start_pos,
                                                pool_grid,
                                                max_context,
                                                sparse,
                                                last_only,
                                                projections_ready,
                                                project_output,
                                                checkpoints};
  if (!stages_->Attention(StageCtx(&l, n_tokens, error_msg), args, x, out))
    return false;
  if (project_output && l.mixer_split && !AllReduce(out, n_tokens, error_msg))
    return false;
  // The output projection read the gated context rows.
  if (const auto site =
          project_output ? LoraAt(l, kLoraMixerOut) : std::nullopt)
    pass_lora_->Add(*site, s_.ctx, out, n_tokens, LoraRegime(n_tokens),
                    stream_);
  if (project_output)
    SteerOutput(l, out, n_tokens, false);
  if (reduce_output_hook_ && project_output && &l != &model_->mtp()) {
    return stages_->ReduceOutput(StageCtx(&l, n_tokens, error_msg), out,
                                 n_tokens, config().hidden_size,
                                 ext::qwen::qwen4exp::StageOutputKind::kMixer);
  }
  return true;
}

bool Executor::DefaultAttention(
    const DeviceLayer& l, Session::AttentionState& s, const float* x,
    float* out, std::uint32_t n_tokens, const std::uint32_t* pos,
    const std::uint32_t* first_block, std::uint32_t start_pos,
    std::uint32_t pool_grid, std::uint32_t max_context, bool sparse,
    std::string* error_msg, bool last_only, bool projections_ready,
    bool project_output, PassCheckpoints checkpoints) const {
  const Config& c = config();
  const MixerHeads& heads = l.heads;
  const std::uint32_t kv_row = heads.AttentionKvDim();
  const std::uint32_t index_capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  // A sparse decode pass runs its whole indexer in one launch (see
  // IndexerDecodeFusedKernel); other passes take the separate launches.
  const auto small = [](const DeviceTensor& w) {
    return w.format_state == nullptr &&
           (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
            w.type == GgmlType::kBF16);
  };
  // Rows projected beforehand (projections_ready: the MTP head's steps and
  // catch-up, batched passes) take it too: up to eight rows, DenseBatch is
  // Dense, whose rows the fused projection reproduces.
  const bool fused_indexer =
      sparse && s.index_k != nullptr && n_tokens <= kVecBatch &&
      !MatrixRows(n_tokens) && small(l.indexer_k) && small(l.indexer_q) &&
      l.indexer_k.type == l.indexer_q.type &&
      l.indexer_k.rows == c.indexer_head_dim &&
      l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim &&
      l.indexer_k.cols == l.indexer_q.cols;
  const auto launch_indexer = [&](hipStream_t stream) {
    return IndexerDecodeFused({.wk = l.indexer_k.data,
                               .wq = l.indexer_q.data,
                               .type = SmallType(l.indexer_k.type),
                               .x = x,
                               .k = l.indexer_k.cols,
                               .ik = s_.ik,
                               .iq = s_.iq,
                               .ring = s.index_k,
                               .q_gamma = l.indexer_q_norm.f32(),
                               .k_gamma = l.indexer_k_norm.f32(),
                               .blocks = s.block_k,
                               .first_block = first_block,
                               .start_pos = pos,
                               .n_tokens = n_tokens,
                               .heads = c.indexer_heads,
                               .dim = c.indexer_head_dim,
                               .ratio = c.compress_ratio,
                               .rotary_dim = c.rotary_dim,
                               .theta = c.rope_theta,
                               .eps = c.rms_eps,
                               .capacity = index_capacity,
                               .pool_blocks = pool_grid,
                               .rope = s.rope,
                               .yarn = yarn_,
                               .state = indexer_fused_state_},
                              stream);
  };
  // Usually the fused indexer runs beside the projections. On Halo, put
  // QKV on the side instead so it also overlaps selection and compaction.
  // Projected rows still use fusion, but have no projection to overlap.
  const bool early = !sparse && PrefetchOutputEarly(l.attn_qkv, n_tokens);
  if (project_output && early)
    Prefetch(n_tokens, &l.attn_out, kPrefetchOutputBytes);
  // Beside a StepReader neither moves: it reads the projections ahead while
  // the selection runs.
  const bool overlap = fused_indexer && !projections_ready && decode_overlap_ &&
                       !side_pending_ && !step_reader_.active();
  // Require producer-written Q8_1 rows so neither branch stages x. Honor
  // the same graph/runtime exclusions as shared-expert overlap.
  const bool side_qkv = overlap && !prefill_phase && halo_wave32_ &&
                        default_stages_ && !pass_lora_ &&
                        checkpoints.count == 0 && !l.attn_qkv.empty() &&
                        !l.attn_qkv.format_state &&
                        (l.attn_qkv.type == GgmlType::kQ8_0
                             ? ReadyQ8(x, n_tokens, l.attn_qkv.cols) != nullptr
                             : l.attn_qkv.c12 != nullptr);
  const bool indexer_side = overlap && !side_qkv;
  SideLaunch side{*this};
  if (overlap && !side.Start(error_msg))
    return false;
  bool indexed = false;
  if (indexer_side) {
    indexed = launch_indexer(stream_);
    if (!Check(side.Finish(), "indexer completion", error_msg))
      return false;
  }
  RawIndexerKeys raw_keys{};
  bool prepared = false;
  if (!l.attn_qkv.empty()) {
    const bool fused_projection =
        !projections_ready && WideProjections(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.attn_qkv, n_tokens) &&
        l.attn_qkv.rows == 2 * (heads.attn + heads.attn_kv) * 256 &&
        l.attn_qkv.cols == c.hidden_size && c.MatchGeometry().has_value() &&
        (heads.attn_kv == 2 || heads.attn_kv == 1) && heads.attn_dim == 256 &&
        c.rotary_dim == 64 && !HasMixerInputLora(l);
    if (fused_projection) {
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols);
      prepared = AttentionF16Gemm(
          WeightsOf(l.attn_qkv), DenseRowsOf(l.attn_qkv),
          static_cast<const __half*>(s_.x_half), l.attn_q_norm.f32(),
          l.attn_k_norm.f32(), s_.q, s_.attn_gate, s.k_cache, s.v_cache,
          n_tokens, pos, c.rope_theta, c.rms_eps, heads.attn, c.hidden_size,
          stream_, s.rope, yarn_, heads.attn_kv, HalfStride(c.hidden_size));
      if (!prepared) {
        AssignError(error_msg, "fused attention projection failed");
        return false;
      }
    } else {
      if (!projections_ready) {
        if (!Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg))
          return false;
        AddMixerInputs(l, x, n_tokens, LoraRegime(n_tokens));
      }
      // Before sparse selection begins, produce raw keys in the QKV grid.
      // The dense pass still pools every completed block below.
      const auto& key = l.indexer_k;
      if (!sparse && s.index_k && halo_wave32_ && default_stages_ &&
          !pass_lora_ && !projections_ready && !prefill_phase &&
          checkpoints.count == 0 && n_tokens <= 8 && !MatrixRows(n_tokens) &&
          key.type == GgmlType::kBF16 && !key.format_state && !key.c12 &&
          key.rows == 128 && key.cols % 512 == 0 && c.indexer_head_dim == 128 &&
          heads.attn_dim == 256 && c.rotary_dim == 64 &&
          l.attn_qkv.rows == 2 * (heads.attn + heads.attn_kv) * 256 &&
          (reinterpret_cast<std::uintptr_t>(key.data) |
           reinterpret_cast<std::uintptr_t>(x)) %
                  16 ==
              0)
        raw_keys = {key.data, x, s.index_k, index_capacity, key.cols};
      prepared = PrepareAttention(
          s_.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, heads.attn,
          heads.attn_kv, heads.attn_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase, yarn_, raw_keys);
      if (!prepared) {
        UnpackQGate(s_.qg, l.attn_qkv.rows, s_.q, s_.attn_gate, s_.k, s_.v,
                    n_tokens, heads.attn, heads.attn_dim, kv_row, stream_);
      }
    }
  } else if (!projections_ready && (l.attn_q.format_state != nullptr ||
                                    l.attn_k.format_state != nullptr ||
                                    l.attn_v.format_state != nullptr))
      [[unlikely]] {
    const ext::qwen::qwen4exp::LinearJob jobs[] = {{ToTensor(l.attn_q), s_.qg},
                                                   {ToTensor(l.attn_k), s_.k},
                                                   {ToTensor(l.attn_v), s_.v}};
    if (!StageGroup(jobs, {x, n_tokens, 1, nullptr}, n_tokens, error_msg))
      return false;
    AddMixerInputs(l, x, n_tokens, LoraRegime(n_tokens));
    UnpackQGate(s_.qg, 2 * heads.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, heads.attn, heads.attn_dim, 0, stream_);
  } else {
    Q8Input xq;
    if (!projections_ready &&
        (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
         !Dense(l.attn_q, xq, s_.qg, error_msg) ||
         !Dense(l.attn_k, xq, s_.k, error_msg) ||
         !Dense(l.attn_v, xq, s_.v, error_msg))) {
      return false;
    }
    if (!projections_ready)
      AddMixerInputs(l, x, n_tokens, LoraRegime(n_tokens));
    UnpackQGate(s_.qg, 2 * heads.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, heads.attn, heads.attn_dim, 0, stream_);
  }
  if (project_output && !sparse && !early)
    Prefetch(n_tokens, &l.attn_out, kPrefetchOutputBytes);
  if (!prepared) {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * heads.attn,
                heads.attn_dim, 1, c.rms_eps, stream_);
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * heads.attn_kv,
                heads.attn_dim, 1, c.rms_eps, stream_);
    Rope(s_.q, n_tokens, heads.attn, heads.attn_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_);
    Rope(s_.k, n_tokens, heads.attn_kv, heads.attn_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_);
    StoreKv(s_.k, s.k_cache, n_tokens, kv_row, pos, stream_);
    StoreKv(s_.v, s.v_cache, n_tokens, kv_row, pos, stream_);
  }
  if (side_qkv && !Check(side.Finish(), "QKV completion", error_msg))
    return false;

  if (fused_indexer && !indexer_side)
    indexed = launch_indexer(stream_);
  if (indexer_side && !JoinSide(error_msg))
    return false;
  // Raw keys survive only until pooling: every pass pools the blocks it
  // completes, so between passes the ring holds at most one incomplete block
  // (and, after a snapshot written before eager pooling, its backlog).
  if (s.index_k != nullptr && !indexed) {
    if (!(prepared && raw_keys.ring)) {
      if (!(projections_ready
                ? DenseBatch(l.indexer_k, x, s_.ik, n_tokens, error_msg)
                : Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg))) {
        return false;
      }
      StoreRows(s_.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
                index_capacity, stream_);
    }
    // Before the budget nothing reads the pooled keys yet; pooling them now
    // gives the arithmetic of the deferred pool (same rows, same kernel).
    if (!sparse)
      PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k,
                        first_block, pos, n_tokens, pool_grid, c.compress_ratio,
                        c.indexer_head_dim, c.rotary_dim, c.rope_theta,
                        c.rms_eps, index_capacity, stream_, s.rope, yarn_);
  }
  const std::uint32_t* mask = nullptr;
  bool lists_ready = false;
  if (sparse) {
    if (!indexed) {
      if (!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg)) {
        return false;
      }
      RmsNormRows(s_.iq, l.indexer_q_norm.f32(), s_.iq,
                  n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                  stream_);
      Rope(s_.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
           pos, c.rope_theta, stream_, s.rope, yarn_);
      PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k,
                        first_block, pos, n_tokens, pool_grid, c.compress_ratio,
                        c.indexer_head_dim, c.rotary_dim, c.rope_theta,
                        c.rms_eps, index_capacity, stream_, s.rope, yarn_);
    }
    // Align score rows to full cache lines. The selector still considers
    // only complete causal blocks, so padding cannot change the ranking.
    // Wide prefill is never captured: compact score rows to the populated
    // context. Graphs retain the maximum stride for replay at later positions.
    const auto score_context =
        n_tokens > kVecBatch ? start_pos + n_tokens : max_context;
    const std::uint32_t blocks =
        (score_context + c.compress_ratio - 1) / c.compress_ratio;
    const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
    // Query rows are independent; rounding down to a power of two wasted
    // up to half the bounded scratch and doubled launches above 160K.
    const auto select_chunk = static_cast<std::uint32_t>(
        std::min(std::size_t{512}, select_score_floats_ / max_blocks));
    // Catch-up consumes only the final attention tile. Cover its masks even
    // when the dense/sparse boundary shifts the four-query sparse groups.
    const auto first_query = last_only && n_tokens > 16 ? n_tokens - 16 : 0U;
    // Only a single narrow selection covers exactly the rows consumed by
    // split attention. A short tail of a deep sweep is not a narrow pass.
    lists_ready = n_tokens <= 8 && n_tokens <= select_chunk && halo_wave32_ &&
                  default_stages_ && !MatrixRows(n_tokens) &&
                  checkpoints.count == 0 && c.indexer_heads == 4 &&
                  c.indexer_head_dim == 128 && c.compress_ratio == 4 &&
                  c.indexer_top_k == 2048 && s_.attn_lists && s_.attn_counts;
    const auto select = [&](std::uint32_t first, std::uint32_t rows,
                            const SelectDeepScratch* deep) {
      for (std::uint32_t t0 = first; t0 < first + rows; t0 += select_chunk) {
        const std::uint32_t n = std::min(select_chunk, first + rows - t0);
        // Batches wider than kVecBatch are never captured, so the host
        // position bounds the scored range (a replayed graph must cover
        // max_blocks).
        const std::uint32_t live =
            n_tokens > kVecBatch ? (start_pos + t0 + n) / c.compress_ratio : 0;
        SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                                 c.indexer_head_dim,
                     s.block_k,
                     s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                     s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                     c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                     mask_words_, max_blocks, stream_, live,
                     deep != nullptr ? deep->rows + (t0 - first) : nullptr,
                     deep != nullptr ? deep->key_max : nullptr,
                     lists_ready ? s_.attn_lists : nullptr,
                     lists_ready ? s_.attn_counts : nullptr);
      }
    };
    // Deep prompt rows select without the score matrix, a sweep over the
    // keys per kSelectDeepRows rows instead of per score-scratch chunk;
    // the rows it hands back finish on the ordinary path.
    const bool deep =
        s_.select_deep != nullptr && n_tokens > kVecBatch &&
        (start_pos + n_tokens) / c.compress_ratio >= kSelectDeepMinBlocks &&
        c.indexer_heads == 4 && c.indexer_head_dim == 128;
    for (std::uint32_t d0 = first_query; deep && d0 < n_tokens;
         d0 += kSelectDeepRows) {
      const std::uint32_t rows = std::min(kSelectDeepRows, n_tokens - d0);
      const SelectDeepScratch scratch = SelectDeepLayout(s_.select_deep, rows);
      SelectBlocksDeep(
          s_.iq + static_cast<std::size_t>(d0) * c.indexer_heads *
                      c.indexer_head_dim,
          s.block_k, s_.mask + static_cast<std::size_t>(d0) * mask_words_,
          scratch, rows, pos, d0, c.compress_ratio,
          c.indexer_top_k / c.compress_ratio, mask_words_, max_blocks,
          (start_pos + d0 + rows) / c.compress_ratio, stream_);
      select(d0, rows, &scratch);
    }
    if (!deep)
      select(first_query, n_tokens - first_query, nullptr);
    mask = s_.mask;
  }
  if (side_qkv && !JoinSide(error_msg))
    return false;
  // Sparse attention's loads leave memory bandwidth free: read the output
  // projection ahead beside it.
  if (sparse && project_output)
    Prefetch(n_tokens, &l.attn_out, kPrefetchOutputBytes);
  // Wide batches run the fused WMMA kernel (never inside a graph: the kv
  // extent is a host value), output gate included, skipping the key tiles
  // no query of a block selected; the per-token kernel covers the rest.
  if (last_only &&
      !Check(hipMemsetAsync(s_.ctx, 0,
                            static_cast<std::size_t>(n_tokens) *
                                heads.AttentionQDim() * sizeof(float),
                            stream_),
             "partial attention output initialization", error_msg)) {
    return false;
  }
  // Queries before the token budget always take the dense tiles, also in a
  // batch that crosses it, so each position's key sweep (and its rounding)
  // does not depend on where the prefill chunks fall. The sparse part goes
  // first: it is the launch that can be refused.
  const auto attend = [&](std::uint32_t first, std::uint32_t rows, bool last) {
    const std::uint32_t pos = start_pos + first;
    const std::uint32_t dense_rows = mask != nullptr && pos < c.indexer_top_k
                                         ? std::min(rows, c.indexer_top_k - pos)
                                         : 0;
    const auto at = [&](std::uint32_t row) {
      return std::size_t{first + row} * heads.AttentionQDim();
    };
    return (dense_rows == rows ||
            WmmaCausalAttention(
                s_.q + at(dense_rows), s_.attn_gate + at(dense_rows), s.k_cache,
                s.v_cache,
                mask ? mask + std::size_t{first + dense_rows} * mask_words_
                     : nullptr,
                mask_words_, s_.ctx + at(dense_rows), rows - dense_rows,
                pos + dense_rows, heads.attn, heads.attn_kv, heads.attn_dim,
                c.compress_ratio, stream_, last)) &&
           (dense_rows == 0 || (last && dense_rows != rows) ||
            WmmaCausalAttention(s_.q + at(0), s_.attn_gate + at(0), s.k_cache,
                                s.v_cache, nullptr, mask_words_, s_.ctx + at(0),
                                dense_rows, pos, heads.attn, heads.attn_kv,
                                heads.attn_dim, c.compress_ratio, stream_,
                                last));
  };
  // One launch groups the sparse queries in fours from the first one past
  // the dense rows; a checkpoint there or a multiple of four after it (or
  // among the dense rows) keeps that grouping in a pass ending at it, so
  // the segments below are not needed (four launches per layer at 8K cost
  // their tails).
  const std::uint32_t sparse_first =
      mask != nullptr && start_pos < c.indexer_top_k
          ? std::min(n_tokens, c.indexer_top_k - start_pos)
          : 0;
  bool aligned_checkpoints = true;
  for (std::uint32_t i = 0; i < checkpoints.count; ++i) {
    const auto t = checkpoints.tokens[i];
    if (t < n_tokens && t > sparse_first && (t - sparse_first) % 4 != 0)
      aligned_checkpoints = false;
  }
  if (checkpoints.count != 0 && checkpoints.tokens[0] < n_tokens &&
      !(aligned_checkpoints && MatrixRows(n_tokens))) {
    // Sparse tiles compact the union of their queries' selected keys.
    // Keep each checkpoint's query grouping identical to a pass ending
    // there.
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i <= checkpoints.count; ++i) {
      const auto end = i < checkpoints.count
                           ? std::min(checkpoints.tokens[i], n_tokens)
                           : n_tokens;
      if (end > first && !attend(first, end - first, false)) {
        AssignError(error_msg, "checkpoint attention geometry is unsupported");
        return false;
      }
      first = std::max(first, end);
    }
    return !project_output ||
           Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
  }
  // Checkpoint rows need their attention too.
  const bool checkpointed =
      checkpoints.count != 0 && checkpoints.tokens[0] < n_tokens;
  if (MatrixRows(n_tokens) && attend(0, n_tokens, last_only && !checkpointed)) {
    return !project_output ||
           Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
  }
  // Narrow batches split each row's key tiles over kAttnSplits blocks so a
  // decode step at depth fills the device.
  const bool split = !MatrixRows(n_tokens);
  const std::uint32_t q_dim = heads.AttentionQDim();
  const bool gate_q8 = project_output && split &&
                       l.attn_out.type == GgmlType::kQ8_0 &&
                       l.attn_out.cols == q_dim && UnpaddedQ8(q_dim);
  // The merge then applies the output gate and writes the projection's Q8_1
  // rows itself.
  const bool merge_gate = gate_q8 && default_stages_ && kAttnSplits > 1 &&
                          s_.attn_partials != nullptr && halo_wave32_;
  rocm::Attention(
      s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
      split ? s_.attn_partials : nullptr, kAttnSplits, n_tokens, pos,
      heads.attn, heads.attn_kv, heads.attn_dim, c.compress_ratio, stream_,
      split ? s_.attn_lists : nullptr, split ? s_.attn_counts : nullptr,
      c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
      c.indexer_top_k, lists_ready, merge_gate ? s_.attn_gate : nullptr,
      merge_gate ? s_.ctx_q8_1 : nullptr);
  const std::size_t ctx_count = static_cast<std::size_t>(n_tokens) * q_dim;
  // A decode batch's output projection reads the gate's Q8_1 rows.
  if (merge_gate || (gate_q8 && SigmoidMulQ8_1(s_.ctx, s_.attn_gate, ctx_count,
                                               s_.ctx_q8_1, stream_))) {
    return Dense(l.attn_out, Q8Input{s_.ctx, s_.ctx_q8_1, n_tokens, q_dim}, out,
                 error_msg);
  }
  SigmoidMul(s_.ctx, s_.attn_gate, ctx_count, stream_);
  return !project_output || Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
}

Executor::AttentionBytes Executor::BatchAttentionSize() const {
  const Config& c = config();
  constexpr std::size_t rows = kAttentionBatchRows;
  return {rows * sizeof(AttentionBatchRow) + std::size_t{c.num_layers} *
                                                 kAttentionBatchSessions *
                                                 sizeof(AttentionBatchSession),
          rows * c.num_heads * kAttnSplits * (c.head_dim + 2) * sizeof(float),
          c.compress_ratio == 0 ? 0
                                : rows * (c.indexer_top_k / c.compress_ratio) *
                                      sizeof(std::uint32_t),
          rows * sizeof(std::uint32_t)};
}

bool Executor::AllocateBatchAttention(std::string* error) const {
  if (attn_batch_table_ != nullptr)
    return true;
  const auto size = BatchAttentionSize();
  void* host = nullptr;
  void* table = nullptr;
  void* partials = nullptr;
  void* lists = nullptr;
  void* counts = nullptr;
  if (!Check(host_allocations_.Allocate(&host, size.table),
             "batched attention table staging", error) ||
      !Check(hip::AllocateDevice(&table, size.table), "batched attention table",
             error) ||
      !Check(hip::AllocateDevice(&partials, size.partials),
             "batched attention partials", error) ||
      !Check(hip::AllocateDevice(&lists, size.lists), "batched attention lists",
             error) ||
      !Check(hip::AllocateDevice(&counts, size.counts),
             "batched attention counts", error)) {
    (void)hipFree(table);
    (void)hipFree(partials);
    (void)hipFree(lists);
    (void)hipFree(counts);
    return false;
  }
  attn_batch_host_ = host;
  attn_batch_partials_ = static_cast<float*>(partials);
  attn_batch_lists_ = static_cast<std::uint32_t*>(lists);
  attn_batch_counts_ = static_cast<std::uint32_t*>(counts);
  attn_batch_table_ = table;
  return true;
}

bool Executor::BatchAttentionLayer(const DeviceLayer& l) const {
  const Config& c = config();
  const MixerHeads& heads = l.heads;
  // Unquantized indexer projections through SmallGemm's whole-pass route,
  // as Dense takes them for a session's 1-8 rows.
  const auto whole = [&](const DeviceTensor& w) {
    return w.format_state == nullptr &&
           (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
            w.type == GgmlType::kBF16) &&
           reinterpret_cast<std::uintptr_t>(w.data) % 16 == 0 &&
           w.cols % (32 * 4 * 4) == 0 && w.cols == c.hidden_size;
  };
  // DefaultAttention's decode route for projected rows: PrepareAttention,
  // the separate indexer launches, split attention over compacted lists.
  return !l.linear && !l.attn_qkv.empty() && heads.attn_dim == 256 &&
         c.rotary_dim != 0 && c.rotary_dim <= heads.attn_dim &&
         c.rotary_dim % 2 == 0 && heads.attn_kv != 0 &&
         heads.attn % heads.attn_kv == 0 &&
         (heads.attn / heads.attn_kv) % 4 == 0 &&
         l.attn_qkv.rows >= 2 * (heads.attn + heads.attn_kv) * heads.attn_dim &&
         c.compress_ratio == 4 && c.indexer_heads == 4 &&
         c.indexer_head_dim == 128 && whole(l.indexer_k) &&
         whole(l.indexer_q) && l.indexer_k.rows == c.indexer_head_dim &&
         l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim;
}

void Executor::BatchAttention(const DeviceLayer& l, std::uint32_t il,
                              const Scratch& base, std::uint32_t rows,
                              std::uint32_t sessions, std::uint32_t pool_grid,
                              std::uint32_t max_context, bool sparse) const {
  const Config& c = config();
  const MixerHeads& heads = l.heads;
  // One line per process, so a server log shows that a decode batch's
  // sparse attention runs batched (the per-session route is silent).
  if (++attention_batches_ == 1)
    std::fprintf(stderr,
                 "qwen4exp: decode batch attention batched (%u sessions, %u "
                 "rows)\n",
                 sessions, rows);
  const auto* rows_table =
      static_cast<const AttentionBatchRow*>(attn_batch_table_);
  const AttentionBatchTable table{
      rows_table, reinterpret_cast<const AttentionBatchSession*>(
                      rows_table + kAttentionBatchRows) +
                      std::size_t{il} * kAttentionBatchSessions};
  const std::uint32_t capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  (void)PrepareAttentionBatch(
      base.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
      base.q, base.attn_gate, rows, heads.attn, heads.attn_kv, heads.attn_dim,
      c.rotary_dim, c.rope_theta, c.rms_eps, table, stream_);
  (void)SmallGemmWholeRows(l.indexer_k.data, SmallType(l.indexer_k.type),
                           base.mixed, base.ik, rows, l.indexer_k.rows,
                           l.indexer_k.cols, stream_);
  StoreRowsBatch(base.ik, rows, c.indexer_head_dim, capacity, table, stream_);
  // Before the token budget DefaultAttention pools the completed blocks but
  // runs no indexer query or selection, and sweeps densely.
  if (!sparse) {
    PoolIndexerBlocksBatch(l.indexer_k_norm.f32(), sessions, pool_grid,
                           c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                           c.rope_theta, c.rms_eps, capacity, table, stream_);
    AttentionBatch(base.q, nullptr, mask_words_, base.ctx, attn_batch_partials_,
                   kAttnSplits, rows, heads.attn, heads.attn_kv, heads.attn_dim,
                   c.compress_ratio, nullptr, nullptr, 0, c.indexer_top_k,
                   table, stream_);
    SigmoidMul(base.ctx, base.attn_gate,
               std::size_t{rows} * heads.AttentionQDim(), stream_);
    return;
  }
  (void)SmallGemmWholeRows(l.indexer_q.data, SmallType(l.indexer_q.type),
                           base.mixed, base.iq, rows, l.indexer_q.rows,
                           l.indexer_q.cols, stream_);
  RmsNormRows(base.iq, l.indexer_q_norm.f32(), base.iq, rows * c.indexer_heads,
              c.indexer_head_dim, 1, c.rms_eps, stream_);
  RopeBatch(base.iq, rows, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
            c.rope_theta, table, stream_);
  PoolIndexerBlocksBatch(l.indexer_k_norm.f32(), sessions, pool_grid,
                         c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                         c.rope_theta, c.rms_eps, capacity, table, stream_);
  // DefaultAttention's score stride for a captured-width batch.
  const std::uint32_t blocks =
      (max_context + c.compress_ratio - 1) / c.compress_ratio;
  const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
  const std::uint32_t budget = c.indexer_top_k / c.compress_ratio;
  SelectBlocksBatch(base.iq, base.mask, s_.scores, rows, c.indexer_heads,
                    c.indexer_head_dim, c.compress_ratio, budget, mask_words_,
                    max_blocks, table, stream_);
  AttentionBatch(base.q, base.mask, mask_words_, base.ctx, attn_batch_partials_,
                 kAttnSplits, rows, heads.attn, heads.attn_kv, heads.attn_dim,
                 c.compress_ratio, attn_batch_lists_, attn_batch_counts_,
                 budget, c.indexer_top_k, table, stream_);
  SigmoidMul(base.ctx, base.attn_gate,
             std::size_t{rows} * heads.AttentionQDim(), stream_);
}

bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg,
                   bool last_only) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  // A grouped gate/up writes SwiGLU directly. Its unused up scratch holds
  // the gate's records and anchor list, followed by packed down masks.
  const auto& gate = l.ffn_gate_exps;
  const auto& up = l.ffn_up_exps;
  const bool group =
      halo_wave32_ && default_stages_ && !last_only && n_tokens >= 4 &&
      n_tokens <= 8 && used == 8 && c.num_experts == 256 && gate.rows == 512 &&
      gate.cols == 2048 && gate.format_state == nullptr &&
      up.format_state == nullptr && up.type == gate.type &&
      up.rows == gate.rows && up.cols == gate.cols &&
      up.experts == gate.experts &&
      (gate.type == GgmlType::kQ4_K || gate.type == GgmlType::kQ5_K);
  auto* groups = group ? reinterpret_cast<std::int32_t*>(s_.up_e) : nullptr;
  // The router's weights are mostly cached by the mixer before it: read the
  // shared expert's gate and up projections ahead beside it. Passes of several
  // rows gain nothing from it with BF16 ones (Qwen4 UD-Q8).
  if (decode_overlap_ && SharedExpertOverlaps(l, n_tokens) &&
      (n_tokens == 1 || l.shexp_gate.type == GgmlType::kQ8_0))
    Prefetch(n_tokens, &l.shexp_gate, WeightBytes(l.shexp_gate), &l.shexp_up,
             WeightBytes(l.shexp_up),
             l.shexp_gate.c12 ? kPrefetchBf16Blocks : kPrefetchBlocks);
  // Router logits and the shared-expert gate come out of one GEMM.
  // A decode pass projects and selects in one launch (see RouterFusedKernel).
  const StepMark mark = step_reader_.Stage();
  const bool fused =
      l.router.format_state == nullptr && !MatrixRows(n_tokens) &&
      l.router.rows == c.num_experts + 1 &&
      (l.router.type == GgmlType::kF32 || l.router.type == GgmlType::kF16 ||
       l.router.type == GgmlType::kBF16) &&
      RouterFused(l.router.data, SmallType(l.router.type), x, s_.router, s_.ids,
                  s_.weights, n_tokens, l.router.rows, l.router.cols,
                  c.num_experts, used, router_fused_state_, stream_,
                  s_.expert_counts, groups, mark);
  if (!fused)
    step_reader_.Unmarked();
  if (step_reader_.active()) {
    for (const DeviceTensor* w :
         {&l.router, &l.shexp_gate, &l.shexp_up, &l.shexp_down}) {
      const auto [data, size] = DecodeWeights(*w, n_tokens);
      step_reader_.Reads(data, size);
    }
  }
  if (!fused) {
    if (!Dense(l.router, x, s_.router, n_tokens, error_msg)) {
      return false;
    }
    RouterTopK(s_.router, c.num_experts + 1, s_.ids, s_.weights, n_tokens,
               c.num_experts, used, stream_);
  }
  // Keep the counts fresh on device for EVERY pass: narrow passes never
  // download them, but extension stages (CompactRoutes) still build their
  // padded bucket maps from s_.expert_counts there. Left at the last wide
  // pass's values, a stale sum can push pad_total past the map carve and
  // RoutedPadBoundsKernel's padding blank would write -1 sentinels outside
  // the maps into adjacent state. The download contract below is unchanged.
  // The fused router counted them already.
  if (!fused)
    ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                 stream_);
  if (ExpertMatrixRows(n_tokens)) {
    counts_tokens_ = n_tokens;
    if (!Check(hipMemcpyAsync(counts_host_, s_.expert_counts,
                              c.num_experts * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream_),
               "expert counts download", error_msg) ||
        !Check(hipEventRecord(counts_ready_, stream_), "expert counts event",
               error_msg)) {
      return false;
    }
  }
  // Only shared experts whose launches all take stream_ overlap (see
  // DefaultMoeFfn).
  const bool overlap = (ExpertMatrixRows(n_tokens) ||
                        (decode_overlap_ && n_tokens <= kVecBatch)) &&
                       (!last_only || n_tokens == 2) &&
                       SharedExpertOverlaps(l, n_tokens);
  const ext::qwen::qwen4exp::MoeRouting routing{
      s_.ids,
      s_.weights,
      s_.router,
      c.num_experts + 1,
      c.num_experts,
      used,
      counts_host_,
      tiles_host_,
      tiles_host_capacity_,
      last_only,
      overlap,
      {s_.gate_e, s_.up_e, s_.down_e, s_.shexp_up, s_.shexp_gate, s_.shexp_out,
       s_.expert_counts, s_.routed_bounds, s_.routed_cursors, s_.rows_token,
       s_.rows_slot, s_.routed_tiles}};
  // An override that forked the shared expert and failed still leaves the
  // main stream joined (the default joins before it returns).
  {
    struct JoinGuard {
      const Executor* executor;
      ~JoinGuard() {
        executor->gate_groups_ = nullptr;
        (void)executor->JoinSide(nullptr);
      }
    } join_guard{this};
    moe_lora_mask_ = 0;
    moe_lora_rows_ = n_tokens;
    gate_groups_ = fused ? groups : nullptr;
    if (!stages_->MoeFfn(StageCtx(&l, n_tokens, error_msg), routing, x, out))
      return false;
  }
  if (pass_lora_ && moe_lora_mask_ != kMoeLoraMask) {
    for (const auto& [slot, name] :
         {std::pair{kLoraSharedGate, "ffn_gate_shexp"},
          std::pair{kLoraSharedUp, "ffn_up_shexp"},
          std::pair{kLoraSharedDown, "ffn_down_shexp"},
          std::pair{kLoraRoutedDown, "ffn_down_exps"}}) {
      if (!(moe_lora_mask_ & (1U << slot)) && LoraAt(l, slot)) {
        AssignError(error_msg,
                    std::string("MoeFfn skipped text LoRA for ") + name);
        return false;
      }
    }
  }
  // Every trunk layer's experts are split; the draft block is whole.
  if (model_->tp_world_size() > 1 && &l != &model_->mtp() &&
      !AllReduce(
          last_only ? out + std::size_t{n_tokens - 1} * c.hidden_size : out,
          last_only ? 1 : n_tokens, error_msg))
    return false;
  SteerOutput(l, out, n_tokens, true);
  if (reduce_output_hook_ && &l != &model_->mtp()) {
    return stages_->ReduceOutput(StageCtx(&l, n_tokens, error_msg), out,
                                 n_tokens, c.hidden_size,
                                 ext::qwen::qwen4exp::StageOutputKind::kMoe);
  }
  return true;
}

bool Executor::TailExpertsQ8(const DeviceLayer& l) const {
  return halo_wave32_ && default_stages_ && FusedDownInput(l) &&
         l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
         l.ffn_up_exps.type == GgmlType::kQ8_0 &&
         l.ffn_down_exps.type == GgmlType::kQ8_0;
}

bool Executor::SharedExpertOverlaps(const DeviceLayer& l,
                                    std::uint32_t n_tokens) const {
  if (l.shexp_gate.type == GgmlType::kQ8_0 &&
      l.shexp_up.type == GgmlType::kQ8_0 &&
      l.shexp_down.type == GgmlType::kQ8_0)
    return true;
  // Decode rows of 12.25-bit copies take SmallGemmC12 (or its SmallGemm
  // fallback) on stream_, never a BLAS handle, and no adapter.
  if (l.shexp_gate.c12 == nullptr || l.shexp_up.c12 == nullptr ||
      l.shexp_down.c12 == nullptr || LoraAt(l, kLoraSharedDown) ||
      HasSharedInputLora(l))
    return false;
  if (!MatrixRows(n_tokens))
    return true;
  // Wide rows take the F16 route (DenseF16Gemm, SwigluHalf) on stream_ in
  // one piece, reading the F16 rows DefaultMoeFfn leaves in s_.x_half
  // before the fork, so neither stream writes them while the other reads.
  return n_tokens <= scratch_rows_ && n_tokens <= options_.max_batch &&
         DenseF16Route(l.shexp_gate, n_tokens) &&
         DenseF16Route(l.shexp_up, n_tokens) &&
         DenseF16Route(l.shexp_down, n_tokens);
}

bool Executor::SharedExpertRows(const DeviceLayer& l, const float* x,
                                std::uint32_t n_tokens,
                                std::string* error_msg) const {
  shexp_half_ready_ = false;
  // The tiled Q8 SwiGLU keeps no rows an adapted down projection can read.
  const auto lora = LoraAt(l, kLoraSharedDown);
  // Decode rows of a 12.25-bit 512-wide down projection form SwiGLU as they
  // read their input. Adapted shared experts materialize the activation.
  const bool fused_swiglu =
      !lora && !HasSharedInputLora(l) && !MatrixRows(n_tokens) &&
      l.shexp_down.c12 != nullptr && l.shexp_down.cols == kC12NarrowK &&
      l.shexp_gate.f16_projection && l.shexp_up.f16_projection &&
      l.shexp_up.rows == kC12NarrowK;
  if (!GatedDense(l, x, s_.shexp_up, n_tokens,
                  lora && !DenseF16Route(l.shexp_down, n_tokens)
                      ? nullptr
                      : &l.shexp_down,
                  error_msg, fused_swiglu)) {
    return false;
  }
  if (fused_swiglu) {
    if (SmallGemmC12Swiglu({l.shexp_down.c12, l.shexp_down.c12_side},
                           s_.shexp_up, s_.shexp_gate, s_.shexp_out, n_tokens,
                           l.shexp_down.rows, stream_))
      return true;
    Swiglu(s_.shexp_up, s_.shexp_gate,
           static_cast<std::size_t>(n_tokens) * l.shexp_up.rows, stream_);
  }
  if (shexp_half_ready_) {
    shexp_half_ready_ = false;
    if (!DenseF16Gemm(WeightsOf(l.shexp_down), DenseRowsOf(l.shexp_down),
                      s_.shexp_half, s_.shexp_out, n_tokens, l.shexp_down.rows,
                      l.shexp_down.cols, stream_)) {
      AssignError(error_msg, "shared expert F16 GEMM failed");
      return false;
    }
    if (lora) {
      pass_lora_->AddFp16(*lora, s_.shexp_half, s_.shexp_out, n_tokens,
                          LoraRegime(n_tokens), stream_);
      ++lora_half_adds_;
    }
    return ClearPeerSharedExpert(l, s_.shexp_out, n_tokens, error_msg);
  }
  if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens, error_msg))
    return false;
  if (lora)
    AddLoraRows(*lora, s_.shexp_up, s_.shexp_out, n_tokens,
                LoraRegime(n_tokens));
  return ClearPeerSharedExpert(l, s_.shexp_out, n_tokens, error_msg);
}

bool Executor::AllReduce(float* data, std::uint32_t rows,
                         std::string* error_msg) const {
  if (model_->tp_world_size() == 1 || rows == 0)
    return true;
  const std::size_t bytes =
      std::size_t{rows} * config().hidden_size * sizeof(float);
  const auto& sum = pair_sums_ ? options_.start_reduce : options_.all_reduce;
  if (!sum(data, bytes, stream_, error_msg)) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "TP all-reduce failed";
    return false;
  }
  return true;
}

hipError_t Executor::Synchronize(hipStream_t stream) const {
  const gufo::distributed::GpuWait wait(options_.communicator.get());
  return hipStreamSynchronize(stream);
}

bool Executor::Drained(const char* what, std::string* error_msg) const {
  return Check(Synchronize(stream_), what, error_msg) &&
         (!options_.reduce_status || options_.reduce_status(error_msg));
}

bool Executor::ClearPeerSharedExpert(const DeviceLayer& l, float* out,
                                     std::uint32_t rows,
                                     std::string* error_msg) const {
  // Rank 1 still runs the whole shared expert: its projections refresh the
  // activation staging the next projections reuse, which must stay in step
  // with rank 0's.
  if (model_->tp_rank() == 0 || l.shexp_split || &l == &model_->mtp())
    return true;
  return Check(
      hipMemsetAsync(out, 0,
                     std::size_t{rows} * config().hidden_size * sizeof(float),
                     stream_),
      "peer shared expert clear", error_msg);
}

bool Executor::DefaultMoeFfn(const DeviceLayer& l,
                             const ext::qwen::qwen4exp::MoeRouting& routing,
                             const float* x, float* out, std::uint32_t n_tokens,
                             std::string* error_msg) const {
  const Config& c = config();
  const bool last_only = routing.last_only;
  // The shared expert (gated by the last router row) does not depend on
  // routing. Queue its GEMMs after the count download, then prepare the
  // routed dispatch on the CPU without waiting for these GEMMs to finish.
  // The side stream runs them beside the routed experts. Any gain depends on
  // the workload: both paths read weights and can contend for DRAM. The shared
  // expert writes its own scratch and may quantize x into s_.x_q8t, so no
  // main-stream work may use s_.x_q8t before JoinSide. The fork follows the
  // mixer update and the routed path uses no dense LoRA scratch, so the
  // shared expert can reuse the mixer's rank vector until the join.
  // Only SharedExpertOverlaps experts overlap: their kernels take stream_,
  // while the wide BF16, F16 and F32 routes go through BLAS handles bound to
  // the main stream.
  // A decode pass replays from a captured graph, so the fork and join below
  // must stay inside the capture region: side_stream_ joins the capture
  // through side_start_, and the main stream joins back through side_done_.
  // Extend the existing wide/prefill overlap to 1-8 decode rows only where
  // Create measured it to pay for its joins (decode_overlap_). The
  // intermediate 9-32-row route keeps its previous serial dispatch until it
  // is separately qualified. Rows are the total token rows, not sessions.
  const bool overlap = routing.overlap;
  if (overlap && MatrixRows(n_tokens)) {
    // The F16 rows both streams read (see SharedExpertOverlaps), narrowed
    // on the main stream unless the router left them in s_.x_half.
    PrepareHalfInput(x, n_tokens, c.hidden_size);
  }
  SideLaunch shared{*this};
  if (overlap && !shared.Start(error_msg))
    return false;
  const bool shared_ok = SharedExpertRows(l, x, n_tokens, error_msg);
  if (!Check(shared.Finish(), "side stream join", error_msg))
    return false;
  if (!shared_ok) {
    return false;
  }
  if (last_only && n_tokens == 2 && !prefill_phase &&
      (l.ffn_gate_exps.type == GgmlType::kQ5_K || TailExpertsQ8(l))) {
    // MtpBody's short catch-up: shift the routing, shared output and
    // expert workspaces together. RowScratch leaves activation staging
    // at its base, so slice the mixer's Q8_1 view separately.
    struct RestoreTail {
      const Executor* executor;
      Scratch scratch;
      ReadyRows mixed;
      ~RestoreTail() {
        executor->UseScratch(scratch);
        executor->mixed_q8_ready_ = mixed;
      }
    } restore{this, s_, mixed_q8_ready_};
    const auto* ready =
        static_cast<const std::uint8_t*>(ReadyQ8(x, n_tokens, c.hidden_size));
    UseScratch(RowScratch(restore.scratch, 1));
    x += c.hidden_size;
    if (ready) {
      const auto stride = qwen4exp_mmq_q8_1_bytes(1, c.hidden_size);
      mixed_q8_ready_ = {x, ready + stride, 1, c.hidden_size};
    }
    return MoeExperts(l, x, out + c.hidden_size, 1, error_msg);
  }
  return MoeExperts(l, x, out, n_tokens, error_msg) && JoinSide(error_msg);
}

void Executor::EnsureRes32(std::uint32_t rows) const {
  if (!res16_live_)
    return;
  res16_live_ = false;
  ExpandRes16(s_.res16, s_.res,
              static_cast<std::size_t>(rows) * config().HcDim(), stream_);
}

bool Executor::WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const {
  const Config& c = config();
  // Q8_0 gate/up (UD-Q8_K_XL, llama.cpp's Q8_0 conversion) pair only on
  // the 128-token tiles of prefill passes (RoutedPairQ8F16Kernel).
  const bool q8_0 = prefill_phase && l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
                    l.ffn_up_exps.type == GgmlType::kQ8_0 &&
                    l.ffn_down_exps.type == GgmlType::kQ8_0;
  return ExpertMatrixRows(n_tokens) &&
         (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
          l.ffn_gate_exps.type == GgmlType::kQ5_K || q8_0) &&
         l.ffn_up_exps.type == l.ffn_gate_exps.type &&
         (l.ffn_down_exps.type == GgmlType::kQ5_1 ||
          l.ffn_down_exps.type == GgmlType::kQ5_K ||
          l.ffn_down_exps.type == GgmlType::kQ6_K ||
          l.ffn_down_exps.type == GgmlType::kQ8_0) &&
         c.hidden_size % 256 == 0 && l.ffn_gate_exps.rows % 64 == 0 &&
         (l.ffn_down_exps.type != GgmlType::kQ6_K ||
          l.ffn_gate_exps.rows % 256 == 0);
}

bool Executor::Int8Experts(const DeviceLayer& l) const {
  const auto q4k = [](const DeviceTensor& w) {
    return w.format_state == nullptr && w.type == GgmlType::kQ4_K &&
           w.rows % 256 == 0 && w.cols % 256 == 0;
  };
  return hidden_pass_ && prefill_phase && !gated_ready_ && !down_ready_ &&
         q4k(l.ffn_gate_exps) && q4k(l.ffn_up_exps) && q4k(l.ffn_down_exps);
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;
  // This rank's share of each expert under TP=2; the draft block's whole.
  const std::uint32_t expert_ff = l.ffn_gate_exps.rows;
  if (!RouteHints(n_tokens, error_msg, &l)) {
    const auto index = LayerHandle(l).index();
    if (error_msg)
      *error_msg += index == ext::qwen::qwen4exp::Layer::kMtp
                        ? " (MTP layer)"
                        : " (layer " + std::to_string(index) + ")";
    return false;
  }
  // An adapted down projection updates each unweighted (token, slot) row;
  // the epilogue weights it with the base row.
  const auto lora = LoraAt(l, kLoraRoutedDown);
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const bool wmma_experts = WmmaExperts(l, n_tokens);
  if (wmma_experts) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    PrepareHalfInput(x, n_tokens, c.hidden_size);
    const std::size_t x_stride = HalfStride(c.hidden_size);
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    // Prefill pairs the gate/up projections and applies SwiGLU without
    // materializing the gate; decode-time batches keep separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    const WeightType gate_type =
        l.ffn_gate_exps.type == GgmlType::kQ8_0   ? WeightType::kQ8_0
        : l.ffn_gate_exps.type == GgmlType::kQ5_K ? WeightType::kQ5_K
                                                  : WeightType::kQ4_K;
    // The paired rows stay in expert order for the down projection, unless an
    // adapter reads them by slot or their padded buckets outgrow the scratch.
    const bool in_place =
        routed_wide_tiles_ != 0 && !lora && expert_ff % 64 == 0 &&
        RoutedCompactRows(slots, c.num_experts) <= std::size_t{2} * slots;
    const bool gated_ok =
        routed_wide_tiles_ != 0
            ? RoutedGatedF16Gemm(
                  l.ffn_gate_exps.data, l.ffn_up_exps.data, gate_type, x_half,
                  s_.routed_tiles, routed_wide_tiles_, s_.routed_bounds,
                  s_.rows_token, in_place ? nullptr : s_.rows_slot, up_half,
                  expert_ff, c.hidden_size, stream_, x_stride)
            : (RoutedF16Gemm(l.ffn_gate_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, nullptr, s_.gate_e, nullptr,
                             expert_ff, c.hidden_size, stream_, x_stride) &&
               RoutedF16Gemm(l.ffn_up_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, s_.gate_e, nullptr, up_half,
                             expert_ff, c.hidden_size, stream_, x_stride));
    if (!gated_ok) {
      AssignError(error_msg, "routed F16 gate/up GEMM failed");
      return false;
    }
    const WeightType down_type =
        l.ffn_down_exps.type == GgmlType::kQ8_0   ? WeightType::kQ8_0
        : l.ffn_down_exps.type == GgmlType::kQ5_K ? WeightType::kQ5_K
        : l.ffn_down_exps.type == GgmlType::kQ6_K ? WeightType::kQ6_K
                                                  : WeightType::kQ5_1;
    // Prefill takes the gate/up map's 128-token tiles: each wave decodes its
    // rows' weights once for up to 128 tokens.
    const bool wide_down = routed_wide_tiles_ != 0;
    // Q6_K rows take the 128-row tiles at every width (routed_down_tiles_).
    const bool q6k_down = !wide_down && down_type == WeightType::kQ6_K;
    // The down projection's rows are F16 too: the epilogue reads half the
    // bytes of the largest routed intermediate. An adapter updates them
    // packed.
    expert_stride_ = wide_down && !lora ? PaddedExpertStride() : c.hidden_size;
    if (!RoutedF16Gemm(
            l.ffn_down_exps.data, down_type, up_half,
            q6k_down ? s_.routed_tiles + routed_n_tiles_ : s_.routed_tiles,
            wide_down  ? routed_wide_tiles_
            : q6k_down ? routed_down_tiles_
                       : routed_n_tiles_,
            wide_down || q6k_down ? 128 : routed_tile_rows_, s_.routed_bounds,
            in_place ? nullptr : s_.rows_slot, s_.rows_slot, nullptr, nullptr,
            reinterpret_cast<__half*>(s_.down_e), c.hidden_size, expert_ff,
            stream_, 0, expert_stride_)) {
      AssignError(error_msg, "routed F16 down GEMM failed");
      return false;
    }
    // Both GEMMs scattered their rows to (token, slot) order.
    if (lora)
      pass_lora_->AddIndexedFp16(
          *lora, up_half, s_.down_e, slots,
          {s_.ids,
           nullptr,
           nullptr,
           LoraRegime(n_tokens),
           {s_.routed_bounds, c.num_experts, s_.rows_slot}},
          stream_);
  } else if (routed_int8_tiles_ != 0) {
    // The mmq arithmetic of the branch below in tiles of up to 128 rows.
    // Every row is quantized once: a token's for all of its experts, then a
    // slot's SwiGLU. up_e holds both tables (16 KiB per token; 2.25 and 4.5).
    const auto quantized = [](std::size_t values) {
      return values / 128 * 144;
    };
    auto* x_q8 = reinterpret_cast<std::uint8_t*>(s_.up_e);
    auto* mid_q8 = x_q8 + n_tokens * quantized(c.hidden_size);
    if (qwen4exp_mmq_routed_rows(s_.ids, s_.routed_bounds, s_.rows_token,
                                 s_.rows_slot, static_cast<int>(n_tokens),
                                 static_cast<int>(c.num_experts),
                                 static_cast<int>(used), stream_) != 0 ||
        qwen4exp_mmq_quantize_rows(x, x_q8, static_cast<int>(c.hidden_size),
                                   static_cast<int>(n_tokens), stream_) != 0 ||
        !RoutedInt8Q4K(l.ffn_gate_exps.data, l.ffn_up_exps.data, x_q8,
                       s_.routed_tiles, routed_int8_tiles_, s_.routed_bounds,
                       s_.rows_token, s_.rows_slot, s_.gate_e, expert_ff,
                       c.hidden_size, routed_tile_cols_, stream_) ||
        qwen4exp_mmq_quantize_rows(s_.gate_e, mid_q8,
                                   static_cast<int>(expert_ff),
                                   static_cast<int>(slots), stream_) != 0 ||
        !RoutedInt8Q4K(l.ffn_down_exps.data, nullptr, mid_q8, s_.routed_tiles,
                       routed_int8_tiles_, s_.routed_bounds, s_.rows_slot,
                       s_.rows_slot, s_.down_e, c.hidden_size, expert_ff,
                       routed_tile_cols_, stream_)) {
      AssignError(error_msg, "routed Q4_K GEMM failed");
      return false;
    }
    if (lora)
      AddLoraSlots(*lora, s_.gate_e, s_.down_e, slots, s_.ids);
  } else if (const void* ready = ReadyQ8(x, n_tokens, c.hidden_size);
             !gated_ready_ && ready != nullptr && FusedDownInput(l) &&
             (n_tokens == 1 || OneExpertLaunch(l, n_tokens))) {
    // The gated launch also quantizes the down input, or computes both.
    const auto& g = l.ffn_gate_exps;
    const auto& d = l.ffn_down_exps;
    if (qwen4exp_mmq_moe_gated_down_vec(
            static_cast<int>(g.type), g.data, l.ffn_up_exps.data, ready, s_.ids,
            s_.gate_e, static_cast<int>(d.type), d.data, s_.down_e,
            static_cast<int>(g.rows), static_cast<int>(g.cols),
            static_cast<int>(g.experts), static_cast<int>(used),
            static_cast<int>(n_tokens),
            static_cast<std::uint32_t*>(moe_down_q8_state_), stream_) != 0) {
      AssignError(error_msg, "routed expert vector projections failed");
      return false;
    }
    if (step_reader_.active() && OneExpertLaunch(l, n_tokens)) {
      std::uint32_t units = 0;
      const std::uint32_t* taken = qwen4exp_mmq_moe_one_launch_taken(
          static_cast<const std::uint32_t*>(moe_down_q8_state_),
          static_cast<int>(n_tokens), &units);
      const std::size_t expert =
          (WeightBytes(l.ffn_gate_exps) + WeightBytes(l.ffn_up_exps) +
           WeightBytes(l.ffn_down_exps)) /
          l.ffn_gate_exps.experts;
      step_reader_.Counts(taken, units, slots * expert, false);
    }
    if (lora)
      AddLoraSlots(*lora, s_.gate_e, s_.down_e, slots, s_.ids);
  } else {
    const auto expert_bytes = [](const DeviceTensor& w) {
      return w.rows * core::QuantizedRowBytes(w.type, w.cols);
    };
    if (!gated_ready_) {
      auto* const launch = TrackLaunch();
      if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                        n_tokens, used, error_msg, launch)) {
        return false;
      }
      TrackedReads(launch, nullptr,
                   slots * (expert_bytes(l.ffn_gate_exps) +
                            expert_bytes(l.ffn_up_exps)));
    }
    // The routed gate left its masks at the start of up_e. The second
    // half has 1024 bytes per slot, enough for a 576-byte Q8_1 row.
    const auto& down = l.ffn_down_exps;
    if (!down_ready_ && !gated_ready_ && gate_groups_ &&
        down.format_state == nullptr && down.cols == 512 && down.rows == 2048 &&
        (down.type == GgmlType::kQ5_K || down.type == GgmlType::kQ6_K)) {
      if (qwen4exp_mmq_moe_down_vec_masks(
              static_cast<int>(down.type), down.data, s_.gate_e,
              s_.up_e + slots * 256, gate_groups_ + slots * kRouterDownOffset,
              s_.down_e, slots, stream_) != 0) {
        AssignError(error_msg, "grouped down projection failed");
        return false;
      }
    } else if (!down_ready_) {
      auto* const launch = TrackLaunch();
      if (!Experts(down, s_.gate_e, s_.ids, s_.down_e, slots, 1, n_tokens,
                   error_msg, launch)) {
        return false;
      }
      TrackedReads(launch, nullptr, slots * expert_bytes(down));
    }
    if (lora)
      AddLoraSlots(*lora, s_.gate_e, s_.down_e, slots, s_.ids);
  }
  // The epilogue reads the shared expert's output.
  if (!JoinSide(error_msg))
    return false;
  MoeEpilogueRows(out, n_tokens, wmma_experts);
  return true;
}

void Executor::MoeEpilogueRows(float* out, std::uint32_t n_tokens,
                               bool half_down) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  if (half_down) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    moe_pending_ = !KeepsOutputs() && out == s_.block_out;
    if (!moe_pending_) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_, expert_stride_);
    }
  } else if (routed_int8_tiles_ != 0 && !KeepsOutputs() &&
             MatrixRows(n_tokens) && out == s_.block_out) {
    // As above, with F32 rows.
    moe_pending_ = true;
    moe_pending_f32_ = true;
  } else if (MatrixRows(n_tokens)) {
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, out, n_tokens,
                    used, c.hidden_size, stream_);
  } else if (!KeepsOutputs() && moe_defer_ok_ && out == s_.block_out &&
             used <= kFusedMoeEpilogueSlots) {
    // The combine that follows computes it inside the next fused mixer
    // (Combine), or launches it there.
    moe_vec_pending_ = true;
  } else {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, used, c.hidden_size, stream_);
  }
}

void Executor::PendingMoeEpilogue(std::uint32_t n_tokens) const {
  const Config& c = config();
  MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, s_.block_out, n_tokens, c.num_experts_used,
              c.hidden_size, stream_);
}

bool Executor::MtpHead(const DeviceMixer& head, const float* res, bool token,
                       bool candidates, const Session* draft,
                       std::string* error_msg) const {
  const ext::qwen::qwen4exp::MtpHeadArgs args{head, res, token, candidates,
                                              draft};
  return stages_->MtpHead(StageCtx(nullptr, 1, error_msg), args);
}

bool Executor::DefaultMtpHead(const DeviceMixer& head, const float* res,
                              bool token, bool candidates, const Session* draft,
                              std::string* error_msg) const {
  const std::uint32_t prefix = model_->draft_output().rows;
  const std::uint32_t rows = draft != nullptr
                                 ? prefix + draft->mtp_.draft_table_rows
                                 : model_->output().rows;
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg) ||
      !(draft != nullptr
            ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg)
            : Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg))) {
    return false;
  }
  const auto ids = draft != nullptr ? DraftRows(*draft) : DraftIds{};
  if (candidates)
    SelectDraftCandidates(s_.logits, s_.mtp_scratch_ids, mtp_candidates_host_,
                          rows, ids, stream_);
  if (token)
    SelectDraftToken(s_.logits, s_.mtp_argmax, mtp_token_host_, rows, ids,
                     stream_);
  return true;
}

DraftIds Executor::DraftRows(const Session& draft) const noexcept {
  return {.prefix = model_->draft_output().rows,
          .table = draft.mtp_.draft_ids,
          .table_rows = draft.mtp_.draft_table_rows};
}

}  // namespace gufo::models::qwen4exp::rocm
