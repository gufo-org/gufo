#ifndef GUFO_TESTS_RUNTIME_CONSTRAINT_TYPED_TAGGED_SYNTAX_HPP_
#define GUFO_TESTS_RUNTIME_CONSTRAINT_TYPED_TAGGED_SYNTAX_HPP_

#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling::test {

// The block-and-typed-tag shape of llama.cpp's deepseek.cpp parser, which the
// former built-in DeepSeek descriptor had: parallel calls share one block that
// block_close ends, and each parameter tag says whether its value is raw text
// (string="true") or JSON (string="false"). Provider dialects of this shape
// (DeepSeek V4.1) reach the same grammar machinery through ToolSyntax.
inline const JsonConstraint::ToolSyntax& TypedTaggedBlockSyntax() {
  static const JsonConstraint::ToolSyntax syntax{
      .open = "<｜DSML｜tool_calls>",
      .name_prefix = "\n<｜DSML｜invoke name=\"",
      .name_suffix = "\">\n",
      .close = "</｜DSML｜invoke>",
      .block_close = "\n</｜DSML｜tool_calls>",
      .tagged =
          JsonConstraint::TaggedArguments{
              .parameter_open = "<｜DSML｜parameter name=\"",
              .raw_value_open = "\" string=\"true\">",
              .typed_value_open = "\" string=\"false\">",
              .value_close = "</｜DSML｜parameter>",
              .parameter_separator = "\n",
          },
      .reasoning_header = true,
  };
  return syntax;
}

// A tool dialect under test. kJson and kQwen run through the ToolFormat
// overloads; kTypedTagged runs TypedTaggedBlockSyntax() through the ToolSyntax
// overloads.
enum class Dialect { kJson, kQwen, kTypedTagged };

inline JsonConstraint::ToolFormat BuiltinFormat(Dialect dialect) {
  return dialect == Dialect::kQwen ? JsonConstraint::ToolFormat::kQwen
                                   : JsonConstraint::ToolFormat::kJson;
}

inline const JsonConstraint::ToolSyntax& Syntax(Dialect dialect) {
  return dialect == Dialect::kTypedTagged
             ? TypedTaggedBlockSyntax()
             : JsonConstraint::Syntax(BuiltinFormat(dialect));
}

inline std::shared_ptr<const JsonConstraint> ToolParameters(
    const json::Value& schema, bool strict, Dialect dialect) {
  return dialect == Dialect::kTypedTagged
             ? JsonConstraint::ToolParameters(schema, strict,
                                              TypedTaggedBlockSyntax())
             : JsonConstraint::ToolParameters(schema, strict,
                                              BuiltinFormat(dialect));
}

inline std::shared_ptr<const JsonConstraint> OpenToolParameters(
    Dialect dialect) {
  return dialect == Dialect::kTypedTagged
             ? JsonConstraint::OpenToolParameters(TypedTaggedBlockSyntax())
             : JsonConstraint::OpenToolParameters(BuiltinFormat(dialect));
}

inline std::shared_ptr<const JsonConstraint> WithTools(
    std::shared_ptr<const JsonConstraint> answer,
    std::vector<JsonConstraint::Tool> tools, bool required, bool parallel,
    Dialect dialect) {
  return dialect == Dialect::kTypedTagged
             ? JsonConstraint::WithTools(std::move(answer), std::move(tools),
                                         required, parallel,
                                         TypedTaggedBlockSyntax())
             : JsonConstraint::WithTools(std::move(answer), std::move(tools),
                                         required, parallel,
                                         BuiltinFormat(dialect));
}

inline std::shared_ptr<const JsonConstraint> WithoutTools(
    Dialect dialect, std::string_view end = {}) {
  return dialect == Dialect::kTypedTagged
             ? JsonConstraint::WithoutTools(TypedTaggedBlockSyntax(), end)
             : JsonConstraint::WithoutTools(BuiltinFormat(dialect), end);
}

}  // namespace gufo::sampling::test

#endif  // GUFO_TESTS_RUNTIME_CONSTRAINT_TYPED_TAGGED_SYNTAX_HPP_
