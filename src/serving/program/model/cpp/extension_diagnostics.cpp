#include "src/serving/program/model/cpp/extension_diagnostics.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "gufo/ext/version.hpp"

namespace gufo::cli {
namespace {
GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

GufoCliExtension View(const ext::ExtensionInfo& extension) {
  return {.name = Bytes(extension.name),
          .version = Bytes(extension.version),
          .source = Bytes(extension.source),
          .revision = Bytes(extension.revision),
          .dirty = extension.dirty};
}
}  // namespace

void ListExtensions(void* context, GufoCliExtensionListingFn result) noexcept {
  ext::Registry registry;
  ext::RegisterBuiltExtensions(registry);
  // A deque keeps the lists in place while it grows.
  std::deque<std::vector<GufoCliBytes>> key_lists;
  const auto keys_of = [&](const std::vector<std::string>& keys)
      -> const std::vector<GufoCliBytes>& {
    auto& list = key_lists.emplace_back();
    for (const auto& key : keys)
      list.push_back(Bytes(key));
    return list;
  };
  std::vector<GufoCliExtension> built;
  for (const auto& extension : registry.Extensions())
    built.push_back(View(extension));
  std::vector<GufoCliExtension> excluded;
  for (const auto& extension : registry.Excluded()) {
    const auto& keys = keys_of(extension.keys);
    auto& view = excluded.emplace_back(View(extension.extension));
    view.reason = Bytes(extension.reason);
    view.keys = keys.data();
    view.key_count = keys.size();
  }
  std::vector<GufoCliProvider> providers;
  for (const auto& provider : registry.Providers()) {
    const auto& keys = keys_of(provider.keys);
    const auto* text = provider.capability == ext::Capability::kTextGeneration
                           ? ext::FindTextProvider(provider.id)
                           : nullptr;
    providers.push_back({
        .id = Bytes(provider.id),
        .extension = Bytes(provider.extension),
        .capability = static_cast<GufoCliCapability>(provider.capability),
        .available = provider.available,
        .unavailable_reason = Bytes(provider.unavailable_reason),
        .accepts_unsized_tensors =
            text != nullptr && text->accepts_unsized_tensors,
        .keys = keys.data(),
        .key_count = keys.size(),
    });
  }
  const GufoCliExtensionListing listing{
      .api_version = Bytes(ext::RuntimeApiVersion()),
      .selection_mode = Bytes(ext::ExtensionSelectionMode()),
      .built = built.data(),
      .built_count = built.size(),
      .excluded = excluded.data(),
      .excluded_count = excluded.size(),
      .providers = providers.data(),
      .provider_count = providers.size(),
  };
  // Rust writes to the same streams after this.
  std::cout.flush();
  std::cerr.flush();
  result(context, &listing);
}
}  // namespace gufo::cli
