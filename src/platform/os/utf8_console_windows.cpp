#include "src/platform/os/utf8_console.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <optional>
#include <streambuf>
#include <string>
#include <string_view>

namespace gufo::platform {
namespace {

constexpr std::size_t kConsoleUnits = 8192;  // UTF-16 units of one call.
constexpr wchar_t kEndOfInput = 0x1A;        // Ctrl-Z

std::wstring Decode(std::string_view text) {
  const int size = static_cast<int>(text.size());
  std::wstring wide(text.size(), L'\0');  // Never more units than bytes.
  wide.resize(static_cast<std::size_t>(
      MultiByteToWideChar(CP_UTF8, 0, text.data(), size, wide.data(), size)));
  return wide;
}

std::string Encode(std::wstring_view wide) {
  std::string text(wide.size() * 3, '\0');  // Never more bytes for a unit.
  text.resize(static_cast<std::size_t>(WideCharToMultiByte(
      CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), text.data(),
      static_cast<int>(text.size()), nullptr, nullptr)));
  return text;
}

/// The bytes of `text` before a character at its end that is not complete.
std::size_t WholeCharacters(std::string_view text) {
  for (std::size_t tail = 1; tail <= std::min<std::size_t>(text.size(), 3);
       ++tail) {
    const auto byte = static_cast<unsigned char>(text[text.size() - tail]);
    if ((byte & 0xC0U) != 0x80U) {
      const std::size_t length = byte >= 0xF0U   ? 4
                                 : byte >= 0xE0U ? 3
                                 : byte >= 0xC0U ? 2
                                                 : 1;
      return length > tail ? text.size() - tail : text.size();
    }
  }
  return text.size();
}

bool IsHighSurrogate(wchar_t unit) {
  return unit >= 0xD800 && unit < 0xDC00;
}

/// Writes text to a console. A character may arrive in parts, as from a model
/// that writes it with several tokens.
class ConsoleOutput : public std::streambuf {
public:
  explicit ConsoleOutput(HANDLE console) : console_(console) {}
  ~ConsoleOutput() override { DropPart(); }

protected:
  int_type overflow(int_type byte) override {
    if (traits_type::eq_int_type(byte, traits_type::eof())) {
      return traits_type::not_eof(byte);
    }
    const char text = traits_type::to_char_type(byte);
    return Write({&text, 1}) ? byte : traits_type::eof();
  }

  std::streamsize xsputn(const char* text, std::streamsize size) override {
    return Write({text, static_cast<std::size_t>(size)}) ? size : 0;
  }

private:
  bool Write(std::string_view text) {
    if (text.empty()) {
      return true;
    }
    const std::lock_guard lock(mutex_);
    if ((static_cast<unsigned char>(text.front()) & 0xC0U) != 0x80U) {
      DropPart();
    }
    part_ += text;
    const std::string whole = part_.substr(0, WholeCharacters(part_));
    part_.erase(0, whole.size());
    return Print(Decode(whole));
  }

  /// Shows a character whose rest did not follow as U+FFFD.
  void DropPart() {
    if (!part_.empty()) {
      Print(L"\xFFFD");
      part_.clear();
    }
  }

  bool Print(std::wstring_view text) {
    std::wstring lines;
    lines.reserve(text.size() + 1);
    for (const wchar_t unit : text) {
      if (unit == L'\n') {
        lines += L'\r';
      }
      lines += unit;
    }
    std::wstring_view rest = lines;
    while (!rest.empty()) {
      std::size_t units = std::min(rest.size(), kConsoleUnits);
      if (units < rest.size() && IsHighSurrogate(rest[units - 1])) {
        --units;
      }
      DWORD written = 0;
      if (!WriteConsoleW(console_, rest.data(), static_cast<DWORD>(units),
                         &written, nullptr) ||
          written == 0) {
        return false;
      }
      rest.remove_prefix(written);
    }
    return true;
  }

  HANDLE console_;
  std::mutex mutex_;
  std::string part_;
};

/// Reads the lines typed at a console.
class ConsoleInput : public std::streambuf {
public:
  explicit ConsoleInput(HANDLE console) : console_(console) {}

protected:
  int_type underflow() override {
    if (gptr() != egptr()) {
      return traits_type::to_int_type(*gptr());
    }
    do {
      std::wstring wide(kConsoleUnits, L'\0');
      DWORD units = 0;
      // Ctrl-C interrupts it without text.
      if (!ReadConsoleW(console_, wide.data(), static_cast<DWORD>(wide.size()),
                        &units, nullptr) ||
          units == 0 || wide.front() == kEndOfInput) {
        return traits_type::eof();
      }
      wide.resize(units);
      std::erase(wide, L'\r');
      // A long line can end within a surrogate pair.
      wide.insert(0, part_);
      part_.clear();
      if (!wide.empty() && IsHighSurrogate(wide.back())) {
        part_ = wide.back();
        wide.pop_back();
      }
      line_ = Encode(wide);
    } while (line_.empty());
    setg(line_.data(), line_.data(), line_.data() + line_.size());
    return traits_type::to_int_type(line_.front());
  }

private:
  HANDLE console_;
  std::string line_;
  std::wstring part_;
};

/// Null unless the standard handle is a console.
HANDLE Console(DWORD standard) {
  const HANDLE handle = GetStdHandle(standard);
  DWORD mode = 0;
  return GetConsoleMode(handle, &mode) ? handle : nullptr;
}

/// Gives `stream` another buffer until it is destroyed.
class Redirect {
public:
  Redirect(std::ios& stream, std::streambuf* buffer)
      : stream_(stream), previous_(stream.rdbuf(buffer)) {}
  ~Redirect() { stream_.rdbuf(previous_); }
  Redirect(const Redirect&) = delete;
  Redirect& operator=(const Redirect&) = delete;

private:
  std::ios& stream_;
  std::streambuf* previous_;
};

}  // namespace

struct Utf8Console::Streams {
  std::optional<ConsoleInput> input;
  std::optional<ConsoleOutput> output;
  std::optional<ConsoleOutput> error;
  // Destroyed before the buffers.
  std::optional<Redirect> cin;
  std::optional<Redirect> cout;
  std::optional<Redirect> cerr;
};

Utf8Console::Utf8Console() : streams_(std::make_unique<Streams>()) {
  std::cout.flush();
  std::fflush(stdout);
  if (const HANDLE console = Console(STD_INPUT_HANDLE)) {
    streams_->cin.emplace(std::cin, &streams_->input.emplace(console));
  }
  if (const HANDLE console = Console(STD_OUTPUT_HANDLE)) {
    streams_->cout.emplace(std::cout, &streams_->output.emplace(console));
  }
  if (const HANDLE console = Console(STD_ERROR_HANDLE)) {
    streams_->cerr.emplace(std::cerr, &streams_->error.emplace(console));
  }
}

Utf8Console::~Utf8Console() = default;

}  // namespace gufo::platform
