// Frozen copy of the curl image download src/core/image.cpp replaced in
// #1510, with the address filter as a parameter; the parity test compares
// the Rust client against it.
#ifndef GUFO_TESTS_QUALITY_IMAGE_URL_REFERENCE_HPP_
#define GUFO_TESTS_QUALITY_IMAGE_URL_REFERENCE_HPP_

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "src/core/image_fetch.hpp"

namespace gufo::core::reference {

[[nodiscard]] std::vector<std::uint8_t> FetchMediaUrl(std::string_view url,
                                                      ImageReadBudget& budget,
                                                      AddressFilter allow);

}  // namespace gufo::core::reference

#endif  // GUFO_TESTS_QUALITY_IMAGE_URL_REFERENCE_HPP_
