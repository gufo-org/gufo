#pragma once

// The reviewed extension registry (https://github.com/gufo-org/gufo-extension):
// one index.json listing extensions and their reviewed releases.

#include <filesystem>
#include <string>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::cli::extension_registry {
struct Release {
  std::string name;
  std::string version;
  std::string source;    // HTTPS Git URL
  std::string revision;  // reviewed commit
  std::string digest;    // tree SHA-256, as the store records it
};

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
