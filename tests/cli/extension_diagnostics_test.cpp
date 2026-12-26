#include "src/serving/program/model/cpp/extension_diagnostics.hpp"

#include <algorithm>
#include <cstddef>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <iostream>
#include <string_view>
#include <vector>

#include "gufo/cli.h"

// Stand in for the generated registry: three text providers and two embedding
// providers declare shared keys, across extensions and capabilities.
void gufo::ext::RegisterBuiltExtensions(gufo::ext::Registry& registry) {
  registry.BeginExtension({.name = "first", .version = "1", .source = ""});
  registry.AddProvider({
      .id = "first-text",
      .keys = {"gguf:shared", "gguf:first-only"},
  });
  registry.AddTextProvider({.id = "first-text"});
  registry.AddProvider({
      .id = "first-embedding",
      .capability = Capability::kEmbeddings,
      .keys = {"gguf:shared", "safetensors:pair"},
  });
  registry.BeginExtension({.name = "second",
                           .version = "2",
                           .source = "out/second",
                           .revision = "abc",
                           .dirty = true});
  registry.AddProvider({
      .id = "second-text",
      .keys = {"gguf:shared"},
  });
  registry.AddTextProvider(
      {.id = "second-text", .accepts_unsized_tensors = true});
  registry.AddProvider({
      .id = "second-gpu-text",
      .keys = {"gguf:shared"},
      .available = false,
      .unavailable_reason = "requires hip",
  });
  registry.AddProvider({
      .id = "second-embedding",
      .capability = Capability::kEmbeddings,
      .keys = {"safetensors:pair"},
  });
  registry.AddExcluded(
      {.extension = {.name = "third", .version = "3", .source = ""},
       .keys = {"gguf:a", "gguf:b"},
       .model_ids = {},
       .options = {},
       .reason = "metadata only"});
}
std::string_view gufo::ext::ExtensionSelectionMode() {
  return "explicit";
}

namespace {

int failures = 0;

void Require(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}

std::string_view View(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

void Check(void* context, const GufoCliExtensionListing* listing) {
  *static_cast<bool*>(context) = true;
  Require(View(listing->selection_mode) == "explicit", "the selection mode");
  Require(!View(listing->api_version).empty(), "the API version");
  Require(listing->built_count == 2 && listing->excluded_count == 1,
          "two extensions are built and one is excluded");
  if (listing->built_count == 2) {
    const auto& second = listing->built[1];
    Require(View(second.name) == "second" && View(second.version) == "2" &&
                View(second.source) == "out/second" &&
                View(second.revision) == "abc" && second.dirty,
            "an extension reports its version, source and revision");
    Require(View(listing->built[0].revision).empty(),
            "an extension without a revision reports none");
  }
  if (listing->excluded_count == 1) {
    const auto& third = listing->excluded[0];
    Require(View(third.name) == "third" &&
                View(third.reason) == "metadata only" && third.key_count == 2 &&
                View(third.keys[1]) == "gguf:b",
            "an excluded extension reports its reason and keys");
  }
  struct Expected {
    std::string_view id, extension;
    GufoCliCapability capability;
    bool available, unsized;
    std::vector<std::string_view> keys;
  };
  const std::vector<Expected> expected = {
      {"first-text",
       "first",
       GUFO_CLI_TEXT_GENERATION_CAPABILITY,
       true,
       false,
       {"gguf:shared", "gguf:first-only"}},
      {"first-embedding",
       "first",
       GUFO_CLI_EMBEDDINGS_CAPABILITY,
       true,
       false,
       {"gguf:shared", "safetensors:pair"}},
      {"second-text",
       "second",
       GUFO_CLI_TEXT_GENERATION_CAPABILITY,
       true,
       true,
       {"gguf:shared"}},
      {"second-gpu-text",
       "second",
       GUFO_CLI_TEXT_GENERATION_CAPABILITY,
       false,
       false,
       {"gguf:shared"}},
      {"second-embedding",
       "second",
       GUFO_CLI_EMBEDDINGS_CAPABILITY,
       true,
       false,
       {"safetensors:pair"}},
  };
  Require(listing->provider_count == expected.size(), "every provider");
  for (std::size_t i = 0;
       i < std::min(listing->provider_count, expected.size()); ++i) {
    const auto& provider = listing->providers[i];
    std::vector<std::string_view> keys;
    for (std::size_t k = 0; k < provider.key_count; ++k)
      keys.push_back(View(provider.keys[k]));
    Require(View(provider.id) == expected[i].id &&
                View(provider.extension) == expected[i].extension &&
                provider.capability == expected[i].capability &&
                provider.available == expected[i].available &&
                provider.accepts_unsized_tensors == expected[i].unsized &&
                View(provider.unavailable_reason) ==
                    (expected[i].available ? "" : "requires hip") &&
                keys == expected[i].keys,
            expected[i].id);
  }
}

}  // namespace

int main() {
  bool called = false;
  gufo::cli::ListExtensions(&called, Check);
  Require(called, "the listing is reported");
  if (failures != 0)
    return 1;
  std::cout << "PASS: the listing has every extension and provider in "
               "registration order\n";
  return 0;
}
