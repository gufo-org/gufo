#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <deque>
#include <filesystem>
#include <optional>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

/// The default source: a GGUF trunk (all its shards) and the optional MTP
/// sidecar, bound from their headers and uploaded from their mappings.
class GgufWeightSource final : public WeightSource {
public:
  explicit GgufWeightSource(std::string fallback_name)
      : fallback_name_(std::move(fallback_name)) {}

  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    std::error_code ec;
    return std::filesystem::is_regular_file(model_path, ec);
  }

  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    same_file_mtp_ = false;
    mtp_reader_.reset();
    reader_ = core::GgufReader::OpenFile(model_path, error);
    if (!reader_)
      return false;
    if (!mtp_path.empty()) {
      std::error_code ec;
      if (mtp_path == model_path ||
          (std::filesystem::equivalent(model_path, mtp_path, ec) && !ec)) {
        same_file_mtp_ = true;
      } else {
        mtp_reader_ = core::GgufReader::OpenFile(mtp_path, error);
        if (!mtp_reader_)
          return false;
      }
    }
    return true;
  }

  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    auto bound = ModelWeights::Bind(*reader_, error);
    if (!bound)
      return false;
    *weights = std::move(*bound);
    return TagI4rExperts(*weights, i4r_, error);
  }

  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    const core::GgufReader* mtp_src =
        same_file_mtp_ ? reader_.get() : mtp_reader_.get();
    if (!mtp_src)
      return false;
    auto bound = MtpWeights::Bind(*mtp_src, trunk, error);
    if (!bound)
      return false;
    *mtp = std::move(*bound);
    return true;
  }

  std::unique_ptr<tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    (void)config;
    return tokenization::QwenTokenizer::CreateFromGguf(*reader_, error);
  }

  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    const auto& t = weights.ple_table;
    return NgramTable::Open(
        reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, weights.config.ple_head_dim, t.type, error);
  }

  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions(
      bool mtp) const override {
    if (mtp) {
      const core::GgufReader* mtp_src =
          same_file_mtp_ ? reader_.get() : mtp_reader_.get();
      return mtp_src ? mtp_src->GetMappedRegions()
                     : std::span<const core::GgufMappedRegion>{};
    }
    return reader_->GetMappedRegions();
  }

  Tensor Upload(const TensorRef& tensor, const UploadHint& hint,
                UploadContext& upload) override {
    (void)hint;
    return UploadI4rExperts(tensor, upload);
  }
  [[nodiscard]] std::string ModelName() const override {
    return std::string(
        reader_->GetMetadataString("general.name").value_or(fallback_name_));
  }

private:
  std::string fallback_name_;
  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<core::GgufReader> mtp_reader_;
  std::deque<I4rExperts> i4r_;
  bool same_file_mtp_{false};
};

}  // namespace

std::unique_ptr<WeightSource> CreateGgufWeightSource(
    std::string fallback_name) {
  return std::make_unique<GgufWeightSource>(std::move(fallback_name));
}

}  // namespace gufo::ext::qwen::qwen4exp
