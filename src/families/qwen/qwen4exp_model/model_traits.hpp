#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_MODEL_TRAITS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_MODEL_TRAITS_HPP_

// What distinguishes one `qwen4exp` model from another at runtime. The family
// code is the shared default; each model extension (src/models/<model>/)
// derives once, overrides only what it must, and passes the result to the
// shared code. Called at load, per request or per cache capture, never per
// token or per launch: per-launch differences are compile-time Geometry
// instantiations, not virtual calls.

#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/chat_template.hpp"

namespace gufo::models::qwen4exp {

class ModelTraits {
public:
  ModelTraits() = default;
  ModelTraits(const ModelTraits&) = delete;
  ModelTraits& operator=(const ModelTraits&) = delete;
  virtual ~ModelTraits() = default;

  /// The kernel geometry this model runs (a kKnownGeometries entry).
  [[nodiscard]] virtual const Geometry& geometry() const noexcept = 0;
  /// Display name for errors and for an artifact without `general.name`.
  [[nodiscard]] virtual std::string_view display_name() const noexcept = 0;
  /// Version tag of the session state the continuation cache stores; a
  /// change invalidates every stored state of this model.
  [[nodiscard]] virtual std::string_view state_abi() const noexcept = 0;
  /// The chat template dialect of the model's official template.
  [[nodiscard]] virtual tokenization::QwenChatDialect chat_dialect()
      const noexcept = 0;

  /// Accepts a validated trunk or draft Config. Default: its geometry is
  /// geometry(). Config::FromGguf admits every known geometry; this is
  /// where a model refuses another model's artifact.
  [[nodiscard]] virtual bool AcceptsConfig(const Config& config,
                                           std::string* error) const;

  /// Accepts the bound trunk and, when present, the MTP block. Default:
  /// every format ModelWeights::Bind and MtpWeights::Bind accept. A model
  /// whose engine uploads or runs fewer formats narrows it here.
  [[nodiscard]] virtual bool AcceptsWeights(const ModelWeights& trunk,
                                            const MtpWeights* mtp,
                                            std::string* error) const;
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_MODEL_TRAITS_HPP_
