#ifndef GUFO_RUNTIME_CONSTRAINT_JSON_UNICODE_SETS_HPP_
#define GUFO_RUNTIME_CONSTRAINT_JSON_UNICODE_SETS_HPP_

#include <gufo/json_grammar.h>

#include <string_view>

namespace gufo::sampling::detail {

// Resolves Unicode properties and \s in schema patterns with ICU, so their
// names, aliases and Unicode version stay those of the pinned ICU. Throws
// std::bad_alloc.
GufoJsonSet ResolveUnicodeSet(std::string_view pattern, GufoJsonRangeFn add,
                              GufoJsonStringFn add_string, void* sink);

}  // namespace gufo::sampling::detail

#endif
