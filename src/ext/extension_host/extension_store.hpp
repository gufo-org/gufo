#pragma once

// Installed extension modules (gufo-org/gufo#1075). The store lives in
// $GUFO_EXTENSIONS_DIR, else <user data>/gufo/extensions:
//
//   installed.json                 state, replaced by a rename
//   <name>/source/                 pinned extension source
//   <name>/modules/<build-id><ext> module built for one gufo build identity
//
// A gufo executable loads the module matching its own build identity; any
// other build needs `gufo extension update`.

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::ext::extension_store {
struct Source {
  std::string kind;  // "path", "git" or "registry"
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

// What installed.json records in the store, read by the Rust extension
// manager. `directory` is set to the store directory before installed.json is
// read, so it survives a failed read. Throws when the directory cannot be
// determined or installed.json cannot be read.
std::vector<Installed> ReadStore(std::filesystem::path& directory);
// The layout src/ext/extension_manager/src/store.rs writes.
std::filesystem::path SourceDirectory(const std::filesystem::path& store,
                                      std::string_view name);
// The pinned manifest; throws when the source is missing or malformed.
json::Value Manifest(const std::filesystem::path& source);
// The module path of installed extension `name` for this executable, from its
// pinned manifest; throws when the source is missing or malformed.
std::filesystem::path InstalledModulePath(const std::filesystem::path& store,
                                          std::string_view name);
}  // namespace gufo::ext::extension_store
