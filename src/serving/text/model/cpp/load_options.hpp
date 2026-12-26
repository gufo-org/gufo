#ifndef GUFO_SERVER_LOAD_OPTIONS_HPP_
#define GUFO_SERVER_LOAD_OPTIONS_HPP_

#include <string_view>

#include "gufo/ext/text.hpp"

namespace gufo::server {

using TextSpeculativeBackend = ext::TextSpeculativeBackend;
using TextDFlashDraftPolicy = ext::TextDFlashDraftPolicy;
using TextSpeculativeConfig = ext::TextSpeculativeConfig;
using TextDiskCacheConfig = ext::TextDiskCacheConfig;

namespace speculative {
using ext::ParseTextDFlashDraftPolicy;
using ext::TextDFlashDraftPolicyName;
[[nodiscard]] inline ext::TextDFlashDraftPolicy ParseDFlashDraftPolicy(
    std::string_view value) {
  return ext::ParseTextDFlashDraftPolicy(value);
}
[[nodiscard]] inline std::string_view DFlashDraftPolicyName(
    ext::TextDFlashDraftPolicy policy) {
  return ext::TextDFlashDraftPolicyName(policy);
}
}  // namespace speculative

}  // namespace gufo::server

#endif  // GUFO_SERVER_LOAD_OPTIONS_HPP_
