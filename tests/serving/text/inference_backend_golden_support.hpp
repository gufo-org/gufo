#pragma once

// Recorded outputs of whole requests, for the inference_backend_test sources.
// `inference_backend_test --record` writes the files anew; review their diff.

#include <algorithm>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>

#include "src/runtime/logging/logging.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/test_main.hpp"

namespace {

/// Compares `actual` with the file `name` beside the tests, line by line.
inline void CheckGolden(const std::string& name, const std::string& actual) {
  const std::string path = GUFO_TEXT_GOLDENS "/" + name;
  if (std::ranges::any_of(gufo::test::Arguments(), [](const char* argument) {
        return std::string_view(argument) == "--record";
      })) {
    std::ofstream(path, std::ios::binary) << actual;
    return;
  }
  std::ifstream file(path, std::ios::binary);
  REQUIRE_MESSAGE(file.is_open(), path);
  std::istringstream got_lines(actual);
  for (int number = 1;; ++number) {
    std::string want;
    std::string got;
    const bool more_want = static_cast<bool>(std::getline(file, want));
    const bool more_got = static_cast<bool>(std::getline(got_lines, got));
    if (!more_want && !more_got)
      return;
    // A Windows checkout may end the lines with CRLF.
    if (want.ends_with('\r'))
      want.pop_back();
    CAPTURE(name);
    CAPTURE(number);
    REQUIRE(more_got == more_want);
    CHECK(got == want);
  }
}

/// The server's log while this lives. Its threads write as a test reads.
class CapturedLog {
public:
  CapturedLog()
      : level_(gufo::server::Logger::Level()), clog_(std::clog.rdbuf(&text_)) {
    gufo::server::Logger::SetLevel(gufo::server::LogLevel::kInfo);
  }
  ~CapturedLog() {
    std::clog.rdbuf(clog_);
    gufo::server::Logger::SetLevel(level_);
  }
  CapturedLog(const CapturedLog&) = delete;
  CapturedLog& operator=(const CapturedLog&) = delete;

  [[nodiscard]] std::string text() const { return text_.Text(); }

private:
  class Buffer final : public std::streambuf {
  public:
    [[nodiscard]] std::string Text() const {
      const std::lock_guard lock(mutex_);
      return text_;
    }

  protected:
    int_type overflow(int_type byte) override {
      const std::lock_guard lock(mutex_);
      if (byte != traits_type::eof())
        text_.push_back(static_cast<char>(byte));
      return 0;
    }
    std::streamsize xsputn(const char* bytes, std::streamsize count) override {
      const std::lock_guard lock(mutex_);
      text_.append(bytes, static_cast<std::size_t>(count));
      return count;
    }

  private:
    mutable std::mutex mutex_;
    std::string text_;
  };

  const gufo::server::LogLevel level_;
  Buffer text_;
  std::streambuf* clog_;
};

}  // namespace
