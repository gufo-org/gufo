#pragma once

// A frozen copy of the C++ `gufo extension` that src/ext/extension_manager
// replaced: src/cli/extension/{registry,store,extension}.{hpp,cpp} at
// 1e91c0de (gufo-org/gufo#1513), with HostExtensions, HostBuildId and
// ModuleBuildId from modules.cpp.
// tests/ext/extension_manager/extension_manager_test.cpp compares the crate
// with it. The only edits:
//   - everything is under gufo::cli::extension_reference;
//   - FetchMetadata and its Git helper are left out (they stay C++);
//   - the built-in extensions are SetBuiltins()'s list;
//   - Download keeps its HTTPS check, then serves SetDownloads()'s bodies
//     instead of curl;
//   - Confirm sees no terminal, and RunExtension does not call Disable();
//   - CheckConflicts, CheckDependencies and Verify throw: the grids stop
//     before a build.
// Expected-result tests replace it after the release that ships the crate.

#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::cli::extension_reference {
void SetBuiltins(std::vector<std::pair<std::string, std::string>> builtins);
void SetDownloads(std::map<std::string, std::string> bodies);
int RunExtension(std::span<const char* const> args);

namespace extension_modules {
std::string_view HostBuildId();
std::string ModuleBuildId(const json::Value& manifest);
void CheckBuiltinConflicts(const json::Value& manifest,
                           std::string_view ignore);
void CheckConflicts(const json::Value& manifest, const json::Value& other);
void CheckDependencies(const json::Value& manifest,
                       const std::vector<std::string>& available,
                       const std::string& unavailable = {});
void Verify(const std::filesystem::path& module);
}  // namespace extension_modules

namespace extension_registry {
struct Release {
  std::string name;
  std::string version;
  std::string source;    // HTTPS Git URL
  std::string revision;  // reviewed commit
  std::string digest;    // tree SHA-256, as the store records it
};

// The registry index: $GUFO_EXTENSION_REGISTRY (a URL or a local file), else
// the official one. Throws when it cannot be read or parsed.
json::Value FetchIndex();
std::string IndexLocation();

// The newest release of `name` (or exactly `version`) that this gufo can
// build: listed for this platform, and its api_version within the host's
// compatibility series and revision. Empty when none qualifies; `why` says
// what ruled the releases out.
std::optional<Release> Resolve(const json::Value& index, std::string_view name,
                               std::string_view version, std::string* why);

// One registry extension as `gufo extension list --available` shows it.
struct Listing {
  std::string name;
  std::string description;
  std::optional<Release> release;  // newest release this gufo supports
  std::string reason;              // why none qualifies
};
// Every extension of the registry index, in index order. Throws when the
// index cannot be read or parsed, as FetchIndex does.
std::vector<Listing> List();

// MAJOR.MINOR.PATCH ordering; malformed versions order first.
bool Newer(std::string_view candidate, std::string_view installed);
}  // namespace extension_registry

namespace extension_store {
struct Source {
  std::string kind;  // "path" or "git"
  std::string location;
  std::string revision;  // git commit; empty for a path
};

struct Installed {
  std::string name;
  std::string version;
  Source source;
  std::string digest;  // SHA-256 over the pinned source tree
  bool replace_builtin = false;
};

std::filesystem::path StoreDirectory();
std::vector<Installed> Read(const std::filesystem::path& store);
// What installed.json records in the store. `directory` is set to the store
// directory before installed.json is read, so it survives a failed read.
// Throws when the directory cannot be determined or installed.json cannot be
// read.
std::vector<Installed> ReadStore(std::filesystem::path& directory);
void Write(const std::filesystem::path& store,
           const std::vector<Installed>& installed);
std::filesystem::path SourceDirectory(const std::filesystem::path& store,
                                      std::string_view name);
std::filesystem::path ModulePath(const std::filesystem::path& store,
                                 std::string_view name,
                                 std::string_view build_id);
// The pinned manifest; throws when the source is missing or malformed.
json::Value Manifest(const std::filesystem::path& source);
// The module path of installed extension `name` for this executable, from its
// pinned manifest; throws when the source is missing or malformed.
std::filesystem::path InstalledModulePath(const std::filesystem::path& store,
                                          std::string_view name);

// The SDK installed with this executable, or staged beside it in a build tree.
struct Sdk {
  std::filesystem::path root;
  json::Value description;  // sdk.json
};
// Throws when no SDK belongs to this executable.
Sdk LocateSdk();
}  // namespace extension_store
}  // namespace gufo::cli::extension_reference
