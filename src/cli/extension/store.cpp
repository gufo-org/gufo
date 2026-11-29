#include "src/cli/extension/store.hpp"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gufo/extension_manager.h"
#include "src/cli/extension/host.hpp"
#include "src/cli/extension/modules.hpp"
#include "src/core/platform/module.hpp"
#include "src/core/rust/callback.hpp"

namespace gufo::cli::extension_store {
namespace {
std::string ReadText(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}

struct Reader {
  std::filesystem::path* directory;
  std::vector<Installed> installed;
  std::string message;
  core::ffi::CallbackFailure failure;
};

Reader& Of(void* context) {
  return *static_cast<Reader*>(context);
}
}  // namespace

std::vector<Installed> ReadStore(std::filesystem::path& directory) {
  using extension_host::Text;
  const extension_host::Config config;
  Reader reader{&directory, {}, {}, {}};
  const auto status = gufo_extension_store_read(
      config.get(),
      [](void* context, GufoExtensionBytes path) noexcept -> int {
        auto& reader = Of(context);
        return reader.failure.Guard(1, [&] {
          *reader.directory = extension_host::PathOf(Text(path));
          return 0;
        });
      },
      [](void* context, const GufoExtensionInstalled* entry) noexcept -> int {
        auto& reader = Of(context);
        return reader.failure.Guard(1, [&] {
          reader.installed.push_back({std::string(Text(entry->name)),
                                      std::string(Text(entry->version)),
                                      {std::string(Text(entry->kind)),
                                       std::string(Text(entry->location)),
                                       std::string(Text(entry->revision))},
                                      std::string(Text(entry->digest)),
                                      entry->replace_builtin != 0});
          return 0;
        });
      },
      [](void* context, const std::uint8_t* data, std::size_t len) noexcept {
        auto& reader = Of(context);
        reader.failure.Guard([&] { reader.message = Text({data, len}); });
      },
      &reader);
  reader.failure.Rethrow();
  extension_host::Check(status, reader.message);
  return std::move(reader.installed);
}

std::filesystem::path SourceDirectory(const std::filesystem::path& store,
                                      std::string_view name) {
  return store / std::string(name) / "source";
}

json::Value Manifest(const std::filesystem::path& source) {
  return json::parse(ReadText(source / "extension.json"));
}

std::filesystem::path InstalledModulePath(const std::filesystem::path& store,
                                          std::string_view name) {
  return store / std::string(name) / "modules" /
         (extension_modules::ModuleBuildId(
              Manifest(SourceDirectory(store, name))) +
          std::string(platform::ModuleFileSuffix()));
}
}  // namespace gufo::cli::extension_store
