#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DEVICE_MODEL_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/families/qwen/draft_vocab/draft_vocab.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/primitives.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::ext::qwen::qwen4exp {
class WeightSource;
}  // namespace gufo::ext::qwen::qwen4exp

namespace gufo::models::qwen4exp::distributed {
struct TpPartition;
}  // namespace gufo::models::qwen4exp::distributed

namespace gufo::models::qwen4exp::rocm {

/// One weight resident in device memory, still in its GGUF encoding, or in
/// the encoding its weight source describes by `format_state` (Tensor).
struct DeviceTensor {
  void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};
  const void* format_state{nullptr};
  /// A BF16 projection uploaded as F16 rows (UD-Q8_K_XL; see
  /// Uploader::HalfProjection): the dense F16 WMMA routes take it as they
  /// take Q8_0 weights, with F16 rows in place of the decoded codes.
  bool f16_projection{false};
  /// The same F16 projection in 12.25 bits per weight, for one to eight token
  /// rows (C12Weights in kernels.hpp); null where its K or its blocks do not
  /// allow it.
  void* c12{nullptr};
  void* c12_side{nullptr};
  /// The stored Q4_K, Q5_K or Q6_K rows of a projection whose `data` is
  /// their Q8_0 re-encoding (the trunk projections and head of low-bit
  /// files), for decode rows: a decode GEMV is bound by the bytes it reads,
  /// and the stored rows are 0.53 to 0.77 of the Q8_0 ones.
  void* stored{nullptr};
  core::GgmlType stored_type{core::GgmlType::kF32};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] const float* f32() const noexcept {
    return static_cast<const float*>(data);
  }
  /// Rows [first, first + count) of `data` and of the stored rows, without
  /// copying them or changing their arithmetic. The 12.25-bit copy packs its
  /// rows from the first, so the slice has none.
  [[nodiscard]] DeviceTensor Slice(std::uint32_t first,
                                   std::uint32_t count) const noexcept {
    const auto at = [&](void* rows, core::GgmlType encoding) {
      return static_cast<std::uint8_t*>(rows) +
             std::size_t{first} *
                 TensorRef{.type = encoding, .cols = cols}.RowBytes();
    };
    DeviceTensor slice = *this;
    slice.data = at(data, type);
    if (stored != nullptr)
      slice.stored = at(stored, stored_type);
    slice.rows = count;
    slice.c12 = nullptr;
    slice.c12_side = nullptr;
    return slice;
  }
  /// Bytes of the stored rows.
  [[nodiscard]] std::size_t StoredBytes() const noexcept {
    return std::size_t{rows} *
           TensorRef{.type = stored_type, .cols = cols}.RowBytes();
  }
  /// `count` other rows of this encoding at `table` (gathered rows): the
  /// copies that mirror `data` (12.25-bit, stored) do not hold them.
  [[nodiscard]] DeviceTensor Table(void* table,
                                   std::uint32_t count) const noexcept {
    DeviceTensor other = *this;
    other.data = table;
    other.rows = count;
    other.c12 = nullptr;
    other.c12_side = nullptr;
    other.stored = nullptr;
    return other;
  }
};

/// The stage-facing handle of a device weight, and back. `f16_projection`
/// does not cross it: an F16 projection a stage sets back is read as a plain
/// F16 tensor (library GEMM, generic GEMV), which is correct but slower.
[[nodiscard]] inline ext::qwen::qwen4exp::Tensor ToTensor(
    const DeviceTensor& d) noexcept {
  return {d.data, d.type, d.cols, d.rows, d.experts, d.format_state};
}
[[nodiscard]] inline DeviceTensor FromTensor(
    const ext::qwen::qwen4exp::Tensor& t) noexcept {
  return {t.data(), t.type(),    t.cols(),
          t.rows(), t.experts(), t.format_state()};
}

struct DeviceMixer {
  DeviceTensor norm;
  DeviceTensor down;
  DeviceTensor up;
  DeviceTensor inject;
};

/// The heads of a GDN or attention block: all of them on a whole model, or
/// the local shard when layers partition heads.
struct MixerHeads {
  std::uint32_t ssm_k{0};     ///< GDN key heads
  std::uint32_t ssm_v{0};     ///< GDN value heads
  std::uint32_t ssm_dim{0};   ///< GDN head width
  std::uint32_t attn{0};      ///< attention query heads
  std::uint32_t attn_kv{0};   ///< attention KV heads
  std::uint32_t attn_dim{0};  ///< attention head width

  [[nodiscard]] static MixerHeads All(const Config& c) noexcept {
    return {c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
            c.num_heads,       c.num_kv_heads,    c.head_dim};
  }
  [[nodiscard]] std::uint32_t SsmKeyDim() const noexcept {
    return ssm_k * ssm_dim;
  }
  [[nodiscard]] std::uint32_t SsmValueDim() const noexcept {
    return ssm_v * ssm_dim;
  }
  [[nodiscard]] std::uint32_t SsmConvChannels() const noexcept {
    return 2 * SsmKeyDim() + SsmValueDim();
  }
  [[nodiscard]] std::uint32_t AttentionQDim() const noexcept {
    return attn * attn_dim;
  }
  [[nodiscard]] std::uint32_t AttentionKvDim() const noexcept {
    return attn_kv * attn_dim;
  }
};

struct DeviceLayer {
  bool linear{false};
  /// The heads of this layer's GDN or attention block.
  MixerHeads heads;
  /// Under TP, the GDN or attention block holds this rank's heads and ends in
  /// a partial sum the ranks exchange.
  bool mixer_split{false};
  /// The shared expert holds this rank's share of its width; a whole one
  /// (false under TP) is added on rank 0 only.
  bool shexp_split{false};
  DeviceMixer hc_attn;
  DeviceMixer hc_ffn;

  DeviceTensor ssm_qkv, ssm_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
  /// qkv and gate rows stacked ([hidden -> conv channels + value dim]) when
  /// both are Q8_0, or both BF16 (stacked as F16); then ssm_qkv/ssm_gate are
  /// empty.
  DeviceTensor ssm_in;
  /// alpha and beta rows stacked: [hidden -> 2 * v_heads] F16.
  DeviceTensor ssm_alpha_beta;
  DeviceTensor attn_q, attn_k, attn_v, attn_out, attn_q_norm, attn_k_norm,
      indexer_q, indexer_k, indexer_q_norm, indexer_k_norm;
  /// [q|gate ; k ; v] rows stacked when all are Q8_0, or all BF16 (stacked
  /// as F16); then attn_q/k/v are empty.
  DeviceTensor attn_qkv;
  DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
      ple_conv1d;
  /// Router rows followed by the shared-expert gate row:
  /// [hidden -> num_experts + 1] F16.
  DeviceTensor router;
  DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps, shexp_gate, shexp_up,
      shexp_down;
  DeviceTensor nextn_enorm, nextn_hnorm, nextn_fc_embedding, nextn_fc_hidden;
  DeviceMixer nextn_head;
};

/// How Upload stores a hyper-connection inject projection read in `disk`
/// format. The binder accepts F32, Q8_0 and BF16 rows, and each reaches the
/// device as F32 rows for the fused inject kernels, which compute a prompt
/// row the same way at any pass width. A separate 16-bit projection would
/// take the library GEMM, whose sums depend on the pass width, and on the
/// wide HC route it shares the half staging buffer with the mixed row.
enum class HcInjectUpload { kCopy, kExpandQ8_0, kWidenBF16 };

[[nodiscard]] constexpr HcInjectUpload HcInjectUploadFor(
    core::GgmlType disk) noexcept {
  switch (disk) {
    case core::GgmlType::kQ8_0:
      return HcInjectUpload::kExpandQ8_0;
    case core::GgmlType::kBF16:
      return HcInjectUpload::kWidenBF16;
    default:
      return HcInjectUpload::kCopy;
  }
}

/// Widens `count` BF16 values to F32 exactly: a BF16 value is the upper half
/// of an F32.
void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept;

/// The trunk (and optionally the MTP draft block) uploaded to the GPU. The
/// n-gram table is never uploaded: it is read from disk per token.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// Streams tensors from the same open files used to bind their metadata.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, const core::GgufReader& reader,
      const MtpWeights* mtp, const core::GgufReader* mtp_reader,
      std::string* error_msg = nullptr,
      const distributed::TpPartition* partition = nullptr);
  /// Receives, before the upload allocates anything, a model without storage
  /// that has the sizes of the one about to load (Executor::Count).
  using MeasuredFn = std::function<void(DeviceModel& planned)>;
  /// Streams tensors from `source`'s regions; tensors with format_state go
  /// through WeightSource::Upload.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, const MtpWeights* mtp,
      ext::qwen::qwen4exp::WeightSource& source,
      std::string* error_msg = nullptr,
      const distributed::TpPartition* partition = nullptr,
      const MeasuredFn& measured = {});

  const Config& config() const noexcept { return config_; }
  const DeviceTensor& token_embd() const noexcept { return token_embd_; }
  const DeviceTensor& output() const noexcept { return output_; }
  /// The output head as the GGUF stores it when that is Q6_K, which the
  /// executor projects every head row through (output() then holds its Q8_0
  /// re-encoding for the MTP draft tables, or with no MTP block the same
  /// Q6_K tensor); empty otherwise.
  const DeviceTensor& output_q6k() const noexcept { return output_q6k_; }
  /// The tensor every target head row is projected through: output_q6k()
  /// when there is one, else output().
  const DeviceTensor& target_head() const noexcept {
    return output_q6k_.empty() ? output_ : output_q6k_;
  }
  /// The leading output() rows the MTP draft head scores (see
  /// draft_vocab.hpp): a Q4_K copy of a Q8_0 head, else those rows in
  /// place; empty when the draft projects the full vocabulary.
  const DeviceTensor& draft_output() const noexcept { return draft_output_; }
  /// A two-bit sketch of a Q4_K draft_output() (SketchQ4K, 2.25 bits per
  /// weight) and the device counters its greedy draft heads use; null
  /// without one. It halves the bytes a greedy draft step's head reads.
  struct DraftSketch {
    const void* codes{nullptr};
    const void* scales{nullptr};
    const float* row_scales{nullptr};
    std::uint32_t* counters{nullptr};
  };
  const DraftSketch& draft_sketch() const noexcept { return draft_sketch_; }
  /// Special tokens above the prefix: the first rows of each session's
  /// draft table.
  std::span<const std::int32_t> draft_specials() const noexcept {
    return draft_specials_;
  }
  /// Rows of a session's draft table before it is extended:
  /// draft_specials(), then the request's own tokens.
  std::uint32_t draft_table_rows() const noexcept {
    return speculative::kDraftVocabExtraRows;
  }
  /// The on-demand extension groups of the draft table
  /// (ModelTraits::DraftExtension): their token IDs and draft_source() rows,
  /// contiguous on the device in group order and shared by every extended
  /// table. Group g is entries [offsets[g], offsets[g + 1]). The rows have
  /// `type`: Q4_K for a Q8_0 head, as draft_output(), else the head's.
  struct DraftExtensionRows {
    std::uint8_t* rows{nullptr};
    const std::int32_t* ids{nullptr};
    std::uint32_t count{0};
    std::vector<std::uint32_t> offsets{0};
    core::GgmlType type{};
    std::size_t row_bytes{0};
  };
  const DraftExtensionRows& draft_extension() const noexcept {
    return draft_extension_;
  }
  /// Rows a draft table with every extension group scores.
  std::uint32_t draft_table_capacity() const noexcept {
    return draft_table_rows() + draft_extension_.count;
  }
  /// The head draft tables copy rows from: output(), or the GGUF copy a
  /// weight source provided (UseDraftSource).
  const DeviceTensor& draft_source() const noexcept {
    return draft_source_.empty() ? output_ : draft_source_;
  }
  /// Bytes of one draft_source() row.
  std::size_t output_row_bytes() const noexcept {
    if (!draft_source_.empty())
      return draft_source_bytes_ / draft_source_.rows;
    return output_.rows == 0 ? 0 : output_bytes_ / output_.rows;
  }
  /// Drafts copy rows of `head` (a GGUF matrix equal to output(), owned by
  /// the caller) instead of output(). Before SetDraftVocab.
  [[nodiscard]] bool UseDraftSource(const DeviceTensor& head,
                                    std::string* error_msg);
  /// Drafts score output() rows [0, prefix_rows) plus a per-session table
  /// that starts with `specials` and may take each of the disjoint
  /// `extension` groups on demand. The rows
  /// of a Q8_0 head are requantized to Q4_K once, here; the table keeps the
  /// head's format. Draft proposals only steer speculation: the target still
  /// verifies every token, so greedy text is unchanged. Sampled text can
  /// differ: a smaller head changes acceptance, and so the later random
  /// draws.
  [[nodiscard]] bool SetDraftVocab(
      std::uint32_t prefix_rows, std::vector<std::int32_t> specials,
      std::vector<std::vector<std::int32_t>> extension, std::string* error_msg);
  /// The target_head() can become planar: a Q8_0 one
  /// (qwen4exp_mmq_q8_0p_convert) that the executor projects through the
  /// Q8_0 routes (not one its decode rows read as stored), whose scales leave
  /// the layout its codes; or a Q6_K one (qwen4exp_mmq_q6_Kp_convert).
  /// Untied, on one rank.
  /// False on a HIP failure too (error_msg set).
  [[nodiscard]] bool PlanarHeadEligible(std::string* error_msg) const;
  /// Rewrites an eligible target_head() in place as a planar head, which
  /// every head projection then reads (Executor::Dense), and adds the sketch
  /// its screen scans. After every load-time copy of its rows.
  [[nodiscard]] bool MakeHeadPlanar(std::string* error_msg);
  [[nodiscard]] bool head_planar() const noexcept { return head_planar_; }
  /// The planar head's two-bit sketch, which its screen scans; null when the
  /// head has none.
  [[nodiscard]] const void* head_sketch() const noexcept {
    return head_sketch_;
  }
  /// Whether decode rows read a trunk projection or the head as the file
  /// stores it (DeviceTensor::stored).
  [[nodiscard]] bool stored_rows() const noexcept { return stored_rows_; }
  const DeviceMixer& hc_head() const noexcept { return hc_head_; }
  const std::vector<DeviceLayer>& layers() const noexcept { return layers_; }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  const DeviceLayer& mtp() const noexcept { return mtp_; }
  /// The heads of every trunk layer; the session state of the trunk's GDN and
  /// attention layers has this geometry.
  const MixerHeads& trunk_heads() const noexcept { return trunk_heads_; }
  /// This rank and the ranks the split weights are divided across; one rank
  /// holds every weight.
  [[nodiscard]] std::uint32_t tp_rank() const noexcept { return tp_rank_; }
  [[nodiscard]] std::uint32_t tp_world_size() const noexcept {
    return tp_world_size_;
  }
  /// The heads of the draft KV: the MTP block's, or the trunk's when the
  /// drafter (DFlash2) has no MTP block.
  const MixerHeads& draft_heads() const noexcept {
    return has_mtp_ ? mtp_.heads : trunk_heads_;
  }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  /// The GPU memory they take, with the runtime's rounding.
  [[nodiscard]] std::size_t held_bytes() const noexcept { return held_bytes_; }
  /// What a planned model's weights take in managed memory; 0 when they go to
  /// the device heap. The upload uses the same decision.
  [[nodiscard]] std::size_t planned_managed_bytes() const noexcept {
    return planned_managed_bytes_;
  }
  /// Widest K among the BF16/F16 matrices (activation staging for hipBLAS).
  [[nodiscard]] std::size_t max_half_cols() const noexcept {
    return max_half_cols_;
  }
  /// Widest K among the Q8_0 matrices (decode activation quantization).
  [[nodiscard]] std::size_t max_q8_cols() const noexcept {
    return max_q8_cols_;
  }

private:
  friend struct DeviceModelTestAccess;  // synthetic models in GPU tests
  DeviceModel() = default;
  /// Uploads the trunk and the optional MTP block from `shards` (the trunk's
  /// first `trunk_shards`, then the draft block's).
  static std::unique_ptr<DeviceModel> UploadShards(
      const ModelWeights& weights, const MtpWeights* mtp,
      std::vector<core::GgufMappedRegion> shards, std::uint32_t trunk_shards,
      ext::qwen::qwen4exp::WeightSource* source, std::string* error_msg,
      const distributed::TpPartition* partition, const MeasuredFn& on_measured);

  Config config_;
  DeviceTensor token_embd_;
  DeviceTensor output_;
  DeviceTensor output_q6k_;
  std::size_t output_bytes_{0};
  DeviceTensor draft_output_;
  DraftSketch draft_sketch_;
  bool head_planar_{false};
  void* head_sketch_{nullptr};
  bool stored_rows_{false};
  DeviceTensor draft_source_;
  std::size_t draft_source_bytes_{0};
  std::vector<std::int32_t> draft_specials_;
  DraftExtensionRows draft_extension_;
  DeviceMixer hc_head_;
  std::vector<DeviceLayer> layers_;
  DeviceLayer mtp_;
  bool has_mtp_{false};
  MixerHeads trunk_heads_;
  std::uint32_t tp_rank_{0};
  std::uint32_t tp_world_size_{1};
  std::vector<void*> allocations_;
  /// Allocates storage the model keeps and counts its bytes; a planned model
  /// only counts them.
  [[nodiscard]] bool Keep(void** pointer, std::size_t bytes);
  [[nodiscard]] bool FillDraftExtension(
      const std::vector<std::int32_t>& ids_host, void* rows, void* ids,
      std::string* error_msg) const;
  /// The shapes of the output head a planned model would have.
  void PlanHead(const ModelWeights& w, bool mtp);
  /// The model MeasuredFn receives: sizes and shapes, never storage.
  bool planned_{false};
  bool planned_tied_head_{false};
  std::size_t planned_managed_bytes_{0};
  std::size_t bytes_{0};
  std::size_t held_bytes_{0};
  std::size_t max_half_cols_{1};
  std::size_t max_q8_cols_{32};
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DEVICE_MODEL_HPP_
