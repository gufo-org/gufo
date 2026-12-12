#include "src/ext/extension_host/extension_store.hpp"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gufo/extension_manager.h"
#include "src/ext/extension_host/extension_host.hpp"
#include "src/ext/extension_host/extension_modules.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/module.hpp"

namespace gufo::ext::extension_store {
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

}  // namespace

std::vector<Installed> ReadStore(std::filesystem::path& directory) {
  using extension_host::Text;
  const extension_host::Config config;
  Reader reader{&directory, {}, {}, {}};
  const auto status = gufo_extension_store_read(
      config.get(),
      [](void* context, GufoExtensionBytes path) noexcept -> int {
        return core::ffi::Call<Reader>(context, 1, [&](Reader& reader) {
          *reader.directory = extension_host::PathOf(Text(path));
          return 0;
        });
      },
      [](void* context, const GufoExtensionInstalled* entry) noexcept -> int {
        return core::ffi::Call<Reader>(context, 1, [&](Reader& reader) {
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
        core::ffi::Call<Reader>(context, [&](Reader& reader) {
          reader.message = Text({data, len});
        });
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
}  // namespace gufo::ext::extension_store
