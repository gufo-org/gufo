#include "src/runtime/constraint/json_unicode_sets.hpp"

#include <unicode/uniset.h>
#include <unicode/unistr.h>
#include <unicode/usetiter.h>

#include <cstdint>
#include <new>
#include <vector>

namespace gufo::sampling::detail {

GufoJsonSet ResolveUnicodeSet(std::string_view pattern, GufoJsonRangeFn add,
                              GufoJsonStringFn add_string, void* sink) {
  UErrorCode status = U_ZERO_ERROR;
  const icu::UnicodeSet set(icu::UnicodeString::fromUTF8(pattern), 0, nullptr,
                            status);
  if (status == U_MEMORY_ALLOCATION_ERROR)
    throw std::bad_alloc();
  if (U_FAILURE(status))
    return GUFO_JSON_SET_REJECTED;
  for (int32_t i = 0; i < set.getRangeCount(); ++i)
    add(sink, static_cast<std::uint32_t>(set.getRangeStart(i)),
        static_cast<std::uint32_t>(set.getRangeEnd(i)));
  if (!set.hasStrings())
    return GUFO_JSON_SET_RESOLVED;
  icu::UnicodeSetIterator strings(set);
  strings.skipToStrings();
  std::vector<std::uint32_t> codepoints;
  while (strings.next()) {
    const auto& string = strings.getString();
    codepoints.clear();
    for (int32_t i = 0; i < string.length(); i = string.moveIndex32(i, 1))
      codepoints.push_back(static_cast<std::uint32_t>(string.char32At(i)));
    add_string(sink, codepoints.data(), codepoints.size());
  }
  return GUFO_JSON_SET_RESOLVED;
}

}  // namespace gufo::sampling::detail
