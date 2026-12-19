#pragma once

#include <filesystem>
#include <optional>
#include <string_view>

// Internal: locating the running program and its installed data. Not part of
// the extension API.
namespace gufo::platform {

/// The program a process image runs: `image` itself, or `invocation` (the
/// program's argv[0], which the loader sets to the program it starts) when
/// `image` is an ELF loader run directly
/// (`ld-linux-x86-64.so.2 --library-path ... program`). A relative
/// invocation resolves against the working directory.
std::filesystem::path ProgramPath(const std::filesystem::path& image,
                                  std::string_view invocation);

/// `<prefix>/share/gufo/<relative>` when it is a regular file, for the
/// prefix two levels above `executable`: `<prefix>/bin/gufo` in an install,
/// `bin/libexec/gufo` (prefix `bin/`) in the portable Linux archive.
std::optional<std::filesystem::path> InstalledData(
    const std::filesystem::path& executable, std::string_view relative);

}  // namespace gufo::platform
