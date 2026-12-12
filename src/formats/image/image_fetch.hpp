#ifndef GUFO_CORE_IMAGE_FETCH_HPP_
#define GUFO_CORE_IMAGE_FETCH_HPP_
// The HTTPS fetch behind ReadImageUrl, ReadAudioUrl and ReadVideoUrl.
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "src/formats/image/image.hpp"

namespace gufo::core {

using AddressFilter = bool (*)(std::span<const std::uint8_t>) noexcept;
/// Downloads `url` within `budget`, connecting only to addresses `allow`
/// accepts; ReadImageUrl passes IsPublicImageAddress, tests a loopback filter.
[[nodiscard]] std::vector<std::uint8_t> FetchMediaUrl(std::string_view url,
                                                      ImageReadBudget& budget,
                                                      AddressFilter allow);

}  // namespace gufo::core
#endif
