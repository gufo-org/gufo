#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "src/runtime/cache/expert_cache.hpp"

/// An expert cache without a store behind it, as an extension brings its own:
/// it records what serving asks for and hands back what it was asked.
class FakeExpertCache final : public gufo::cache::ExpertCache {
public:
  std::uint64_t cached{}, available{}, floor{};
  bool in_device_memory{};
  std::uint64_t released{};
  std::vector<std::uint64_t> grants, releases;
  std::size_t restores{};

  bool Fit(std::uint64_t grant_bytes) override {
    grants.push_back(grant_bytes);
    cached = grant_bytes;
    return true;
  }
  std::uint64_t Release(std::uint64_t bytes) override {
    releases.push_back(bytes);
    released += bytes;
    cached -= bytes;
    return bytes;
  }
  std::uint64_t Restore() override {
    if (released)
      ++restores;
    cached += released;
    return std::exchange(released, 0);
  }
  std::uint64_t ReleasedBytes() const override { return released; }
  std::uint64_t CacheBytes() const override { return cached; }
  std::uint64_t AvailableBytes(std::uint64_t) const override {
    return available;
  }
  std::uint64_t FloorBytes() const override { return floor; }
  bool InDeviceMemory() const override { return in_device_memory; }
};
