#pragma once

#include <memory>

// Internal: UTF-8 on a Windows console. Not part of the extension API.
namespace gufo::platform {

/// While one lives, `std::cin`, `std::cout` and `std::cerr` read and write
/// UTF-8 where they are a Windows console, whatever its code pages are.
/// Files, pipes and other systems get the same bytes as without it.
class Utf8Console {
public:
  Utf8Console();
  ~Utf8Console();
  Utf8Console(const Utf8Console&) = delete;
  Utf8Console& operator=(const Utf8Console&) = delete;

private:
  struct Streams;
  std::unique_ptr<Streams> streams_;
};

}  // namespace gufo::platform
