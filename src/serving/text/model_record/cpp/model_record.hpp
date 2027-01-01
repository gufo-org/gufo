#ifndef GUFO_SERVER_MODEL_RECORD_HPP_
#define GUFO_SERVER_MODEL_RECORD_HPP_

#include <gufo/model_record.h>

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/model/reasoning.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace gufo::server {

/// A reference to one version of the served model's record, which Rust keeps
/// (gufo/model_record.h). A version never changes, so its readers need no
/// lock.
class ModelRecord {
public:
  struct Facts {
    /// At least one; the first is the model's own.
    std::vector<std::string> names;
    std::string path;
    std::string version;
    std::string ftype;
    std::size_t context{0};
    bool images{false};
    std::size_t lora_count{0};
    /// Zero means no limit.
    std::size_t max_tokens{0};
    ReasoningOptions reasoning;
    /// What a request without sampling options gets, with thinking not set,
    /// off and on.
    std::array<sampling::SamplingConfig, 3> sampling;
  };

  /// Throws when `facts` have no name or memory runs out.
  explicit ModelRecord(const Facts& facts);

  [[nodiscard]] std::string_view name() const;
  /// Whether a request may ask for `name`.
  [[nodiscard]] bool Serves(std::string_view name) const;
  [[nodiscard]] const GufoModelSettings& settings() const;

  /// A reference for Rust, which gives it back.
  [[nodiscard]] const GufoModelRecord* Share() const;

private:
  std::shared_ptr<const GufoModelRecord> record_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_MODEL_RECORD_HPP_
