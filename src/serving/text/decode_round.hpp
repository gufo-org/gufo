#pragma once

#include <algorithm>
#include <cstddef>
#include <deque>
#include <stdexcept>
#include <vector>

namespace gufo::server::detail {

// Remove cancelled rows without moving the boundary between unserved rows
// and their successors. A yielded pass polls only its outstanding prefix.
template<class Row, class Stopped>
void RetireStoppedDecoders(std::deque<Row>& rows, std::size_t& remaining,
                           std::size_t scan, Stopped stopped) {
  const auto prefix = remaining;
  std::size_t index = 0;
  auto end = rows.begin() + static_cast<std::ptrdiff_t>(scan);
  const auto tail = std::remove_if(rows.begin(), end, [&](const Row& row) {
    const bool unserved = index++ < prefix;
    if (!stopped(row))
      return false;
    if (unserved && remaining)
      --remaining;
    return true;
  });
  rows.erase(tail, end);
}

// Surviving decoders rejoin at the back. Keep each ordinary or yield round
// within its unserved prefix, even when a compatible survivor is next to it.
template<class Row, class Eligible, class Compatible, class Width>
void TakeCompatibleDecoders(std::deque<Row>& rows, std::size_t& remaining,
                            std::size_t limit, std::vector<Row>& batch,
                            Eligible eligible, Compatible compatible,
                            Width width) {
  if (!remaining)
    remaining = rows.size();
  const auto boundary = rows.begin() + static_cast<std::ptrdiff_t>(remaining);
  auto end = boundary;
  auto first = std::find_if(rows.begin(), end, eligible);
  const bool unserved = first != end;
  if (!unserved) {
    // A newly due arrival may run before a previously eligible row. Its
    // turn does not consume the outstanding prefix.
    end = rows.end();
    first = std::find_if(boundary, end, eligible);
    if (first == end)
      throw std::logic_error("decode work has no eligible row");
  }
  const Row anchor = *first;
  auto matches = [&](const Row& r) {
    return eligible(r) && compatible(anchor, r);
  };
  const auto count =
      static_cast<std::size_t>(std::count_if(first, end, matches));
  const auto capacity = std::min({limit, count, width(count)});
  batch.reserve(capacity);
  const auto tail = std::remove_if(first, end, [&](const Row& r) {
    if (batch.size() == capacity || !matches(r))
      return false;
    batch.push_back(r);
    return true;
  });
  rows.erase(tail, end);
  if (unserved)
    remaining -= batch.size();
}
}  // namespace gufo::server::detail
