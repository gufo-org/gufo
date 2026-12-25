#ifndef GUFO_RUNTIME_CONSTRAINT_JSON_TOOL_TAGS_HPP_
#define GUFO_RUNTIME_CONSTRAINT_JSON_TOOL_TAGS_HPP_

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling {

/// Throws std::invalid_argument for tags the tool grammars cannot use.
void CheckTaggedArguments(const JsonConstraint::TaggedArguments& tags);

/// `schema` may be a string, as llama.cpp's common_chat_schema::may_be_string
/// (common/json-schema.cpp at 1579b025) classifies it: a string type, a
/// string const, an enum listing a string, a union with such an alternative,
/// or an intersection whose constraining parts all are. An unconstrained
/// schema and a reference cycle are not.
[[nodiscard]] bool MayBeString(const json::Value& root,
                               const json::Value& schema, JsonSchemaWork& work);

/// How a typed value is spelled with TaggedArguments::xml_item, as
/// llama.cpp's MiniMax-M3 grammar builds it (common/parsers/minimax-m3.cpp,
/// value_of): the tool grammar compiler turns this tree into rules.
struct XmlValue {
  enum class Kind {
    kText,      // raw text up to the closer
    kJson,      // a JSON value of `schema`; any value when it is null
    kChoice,    // one of `children`
    kElements,  // `children` as tagged elements: an object's members or an
                // array's item
  };
  Kind kind{Kind::kJson};
  const json::Value* schema{nullptr};
  // As an element: its tag, and whether it must be written once, in order;
  // the others are written any number of times in any order after those.
  std::string tag;
  bool required{false};
  std::vector<XmlValue> children;
};

/// Keeps a derived schema (one alternative of a type list) for as long as
/// the schemas the plan points to are used.
using XmlSchemaStore = std::function<const json::Value&(json::Value)>;

/// The spelling of a value of `schema` within the tool schema `root`.
[[nodiscard]] XmlValue PlanXmlValue(const json::Value& root,
                                    const json::Value& schema,
                                    std::string_view item,
                                    const XmlSchemaStore& store,
                                    JsonSchemaWork& work);

}  // namespace gufo::sampling

#endif  // GUFO_RUNTIME_CONSTRAINT_JSON_TOOL_TAGS_HPP_
