#include "src/cli/banner.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string_view>

#include "src/platform/os/os_info.hpp"

namespace gufo::cli {

namespace {

// glibc folds the codeset's case and skips punctuation.
bool CodesetIsUtf8(std::string_view codeset) {
  std::string_view expected = "utf8";
  for (const unsigned char byte : codeset) {
    if (std::isalnum(byte) == 0)
      continue;
    if (expected.empty() || std::tolower(byte) != expected.front())
      return false;
    expected.remove_prefix(1);
  }
  return expected.empty();
}

/// True when the environment advertises a UTF-8 locale, so the banner can use
/// the rounded eyes and the middle dot without risking mojibake.
bool SupportsUnicode() {
  for (const char* name : {"LC_ALL", "LC_CTYPE", "LANG"}) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0')
      continue;
    // The codeset field is what the C library resolves, between '.' and the
    // optional '@modifier'; a name without one advertises no codeset.
    const std::string_view locale(value);
    const std::size_t dot = locale.find('.');
    if (dot == std::string_view::npos)
      return false;
    std::string_view codeset = locale.substr(dot + 1);
    const std::size_t modifier = codeset.find('@');
    if (modifier != std::string_view::npos)
      codeset = codeset.substr(0, modifier);
    return CodesetIsUtf8(codeset);
  }
  return false;
}

/// True for invocations whose output should stay unadorned: `--json` keeps
/// structured output machine-readable, and help pages read better without the
/// banner above them.
bool SuppressesBanner(std::span<const char* const> options) {
  return std::ranges::any_of(options, [](const char* option) {
    const std::string_view value(option);
    return value == "--json" || value == "--help" || value == "-h";
  });
}

}  // namespace

void PrintStartupBanner(std::string_view version,
                        std::span<const char* const> options) {
  static bool printed = false;
  if (printed)
    return;
  printed = true;

  if (!platform::StderrIsTerminal() || SuppressesBanner(options))
    return;

  const bool color = std::getenv("NO_COLOR") == nullptr;
  const bool unicode = SupportsUnicode();
  const char* eyes = unicode ? "(◉,◉)" : "(o,o)";
  const char* separator = unicode ? " · " : " - ";
  // Logo orange, matching the eyes in assets/gufo-logo.jpg.
  const char* tint = color ? "\033[38;2;232;140;42m" : "";
  const char* bold = color ? "\033[1m" : "";
  const char* reset = color ? "\033[0m" : "";

  // No device query here: serve prints this before it exports
  // GPU_MAX_HW_QUEUES, which HIP reads once when it starts.
  std::clog << "  " << tint << ",___," << reset << "   " << bold << "gufo"
            << reset << ' ' << version << '\n'
            << "  " << tint << eyes << reset << "   Fast LLM & DiT inference"
            << separator << "RDNA 3.5\n"
            << std::flush;
}

}  // namespace gufo::cli
