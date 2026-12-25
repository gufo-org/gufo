#ifndef GUFO_CORE_JSON_SCHEMA_WORK_HPP_
#define GUFO_CORE_JSON_SCHEMA_WORK_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint_limits.hpp"

namespace gufo::sampling {

// The work budget of one schema. A schema is untrusted input: whatever loops
// over or copies a part of it takes the cost here first, so that references,
// which name the same part many times, cannot multiply it. The cost depends on
// the schema alone, never on time, addresses or caches: all ranks of a model
// must agree on which schemas they accept.
class JsonSchemaWork {
public:
  explicit JsonSchemaWork(std::uint64_t budget = detail::kMaxSchemaWork)
      : left(budget), budget_(budget) {}
  [[nodiscard]] std::uint64_t Used() const { return budget_ - left; }

  void Charge(std::uint64_t units) {
    if (units > left) {
      left = 0;
      throw std::invalid_argument("JSON Schema: " + std::string(refusal));
    }
    left -= units;
  }
  // For looking up keywords in, or going once over the members of, an object
  // or the items of an array.
  void Search(const json::Value& value) {
    Charge(detail::kSearchWork + detail::kMemberWork * value.size());
  }
  // For copying `value`, or for reading all of it.
  void Copy(const json::Value& value) {
    Charge(detail::kCopyWork + detail::kByteWork * value.str().size());
    for (const auto& item : value.items())
      Copy(item);
    for (const auto& [key, item] : value.members()) {
      Charge(detail::kByteWork * key.size());
      Copy(item);
    }
  }
  static constexpr std::string_view kRefusal = "schema exceeds its work budget";
  std::uint64_t left;
  std::string_view refusal{kRefusal};

private:
  std::uint64_t budget_;
};

}  // namespace gufo::sampling
#endif
