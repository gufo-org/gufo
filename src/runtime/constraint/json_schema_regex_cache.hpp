#ifndef GUFO_CORE_JSON_SCHEMA_REGEX_CACHE_HPP_
#define GUFO_CORE_JSON_SCHEMA_REGEX_CACHE_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/runtime/constraint/json_schema_lexeme.hpp"
#include "src/runtime/constraint/json_schema_work.hpp"

namespace gufo::sampling {

class JsonSchemaRegex;

// One immutable DFA and the work left for the schema, shared by a compiler
// and its temporary probes.
struct JsonSchemaRegexCache {
  std::shared_ptr<const JsonSchemaRegex> regex;
  std::vector<std::string> patterns;
  std::uint32_t maximum{0};
  JsonSchemaWork work;

  std::shared_ptr<const JsonSchemaLexeme> String(const json::Value& schema);
  std::shared_ptr<const JsonSchemaLexeme> RawString(const json::Value& schema,
                                                    std::string delimiter);
  std::shared_ptr<const JsonSchemaLexeme> Number(const json::Value& schema,
                                                 bool integer);
};

}  // namespace gufo::sampling
#endif
