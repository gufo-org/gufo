#pragma once

// The reviewed extension registry (https://github.com/gufo-org/gufo-extension):
// one index.json listing extensions and their reviewed releases.

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

namespace gufo::cli::extension_registry {
struct Release {
  std::string name;
  std::string version;
  std::string source;    // HTTPS Git URL
  std::string revision;  // reviewed commit
  std::string digest;    // tree SHA-256, as the store records it
};

// One registry extension as `gufo extension list --available` shows it.
struct Listing {
  std::string name;
  std::string description;
  std::optional<Release> release;  // newest release this gufo supports
  std::string reason;              // why none qualifies
};
// Every extension of the registry index ($GUFO_EXTENSION_REGISTRY, a URL or
// a local file, else the official one), in index order, with the newest
// release this gufo can build: listed for this platform, and its api_version
// within the host's compatibility series and revision. The Rust extension
// manager reads it. Throws when the index cannot be read or parsed.
std::vector<Listing> List();

// What a release offers, read from its reviewed commit without building it:
// extension.json, and models.lock.json (an empty object when absent). Git
// fetches only that commit's tree and these two files. Commits are
// immutable, so `cache` keeps each result; an unwritable cache is skipped.
struct Metadata {
  json::Value manifest;
  json::Value lock;
};
Metadata FetchMetadata(const Release& release,
                       const std::filesystem::path& cache);

}  // namespace gufo::cli::extension_registry
