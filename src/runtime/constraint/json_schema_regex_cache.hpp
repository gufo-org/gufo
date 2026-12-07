#ifndef GUFO_CORE_JSON_SCHEMA_REGEX_CACHE_HPP_
#define GUFO_CORE_JSON_SCHEMA_REGEX_CACHE_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/runtime/constraint/json_schema_lexeme.hpp"

namespace gufo::sampling {

class JsonSchemaRegex;

// One immutable DFA, shared by a compiler and its temporary probes.
struct JsonSchemaRegexCache {
  std::shared_ptr<const JsonSchemaRegex> regex;
  std::vector<std::string> patterns;
  std::uint32_t maximum{0};

  std::shared_ptr<const JsonSchemaLexeme> String(const json::Value& schema);
  std::shared_ptr<const JsonSchemaLexeme> RawString(const json::Value& schema,
                                                    std::string delimiter);
};

}  // namespace gufo::sampling
#endif
