#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <filesystem>
#include <optional>
#include <utility>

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
  GgufWeightSource(std::string fallback_name, std::string architecture,
                   bool output_head)
      : fallback_name_(std::move(fallback_name)),
        architecture_(std::move(architecture)),
        output_head_(output_head) {}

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
    auto bound = ModelWeights::Bind(*reader_, error, architecture_);
    if (!bound)
      return false;
    *weights = std::move(*bound);
    // As in a file with tied embeddings, which has no second matrix to load.
    if (!output_head_)
      weights->output = weights->token_embd;
    return true;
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

  [[nodiscard]] std::string ModelName() const override {
    return std::string(
        reader_->GetMetadataString("general.name").value_or(fallback_name_));
  }

private:
  std::string fallback_name_;
  std::string architecture_;
  bool output_head_;
  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<core::GgufReader> mtp_reader_;
  bool same_file_mtp_{false};
};

}  // namespace

std::unique_ptr<WeightSource> CreateGgufWeightSource(std::string fallback_name,
                                                     std::string architecture,
                                                     bool output_head) {
  return std::make_unique<GgufWeightSource>(
      std::move(fallback_name), std::move(architecture), output_head);
}

}  // namespace gufo::ext::qwen::qwen4exp
