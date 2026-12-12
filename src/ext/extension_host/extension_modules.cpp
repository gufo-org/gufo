#include "src/ext/extension_host/extension_modules.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/ext/extension_host/extension_store.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/module.hpp"

namespace gufo::ext::extension_modules {
namespace {
using BuildIdFn = const char* (*)();
using ManifestFn = const char* (*)();
using RegisterFn = void (*)(ext::Registry*, const char*);

std::atomic<bool> g_disabled{false};

// The in-tree extensions built into this executable that a module may list in
// `depends`, each with the identity its dependents are built against ("" for
// one that exports nothing). Empty where modules cannot have dependencies.
const std::vector<std::pair<std::string, std::string>>& HostExtensions() {
  // `name=identity` pairs joined by commas (gufo_extension_host_identities).
  static const auto extensions = [] {
    std::vector<std::pair<std::string, std::string>> parsed;
    std::string_view text = GUFO_EXTENSION_HOST_EXTENSIONS;
    while (!text.empty()) {
      const auto comma = text.find(',');
      const auto pair = text.substr(0, comma);
      const auto equals = pair.find('=');
      parsed.emplace_back(std::string(pair.substr(0, equals)),
                          std::string(pair.substr(equals + 1)));
      text = comma == std::string_view::npos ? std::string_view{}
                                             : text.substr(comma + 1);
    }
    return parsed;
  }();
  return extensions;
}

struct Module {
  std::string name;
  std::string source;
  json::Value manifest;
  RegisterFn register_extension = nullptr;
  bool replace_builtin = false;
};

ext::Capability ParseCapability(const std::string& name) {
  static const std::map<std::string, ext::Capability, std::less<>>
      kCapabilities = {
          {"text_generation", ext::Capability::kTextGeneration},
          {"embeddings", ext::Capability::kEmbeddings},
          {"speech_recognition", ext::Capability::kSpeechRecognition},
          {"speech_synthesis", ext::Capability::kSpeechSynthesis},
          {"image_generation", ext::Capability::kImageGeneration},
          {"video_generation", ext::Capability::kVideoGeneration},
          {"decision", ext::Capability::kDecision},
          {"rerank", ext::Capability::kRerank},
          {"audio_generation", ext::Capability::kAudioGeneration},
          {"frame_postprocess", ext::Capability::kFramePostprocess},
          {"object_generation", ext::Capability::kObjectGeneration},
      };
  const auto found = kCapabilities.find(name);
  if (found == kCapabilities.end())
    throw std::runtime_error("unknown capability " + name);
  return found->second;
}

std::vector<std::string> Strings(const json::Value& object,
                                 const std::string& key) {
  std::vector<std::string> values;
  if (const auto* array = object.find(key); array && array->is_array()) {
    for (const auto& value : array->items())
      values.push_back(value.get_str());
  }
  return values;
}

// The providers a manifest declares, in the registry's terms.
std::vector<ext::ProviderInfo> Providers(const json::Value& manifest) {
  std::vector<ext::ProviderInfo> providers;
  const auto* declared = manifest.find("providers");
  if (!declared || !declared->is_array())
    throw std::runtime_error("manifest has no providers");
  for (const auto& provider : declared->items()) {
    ext::ProviderInfo info;
    info.id = provider.member_str("id");
    info.capability = ParseCapability(provider.member_str("capability"));
    info.keys = Strings(provider, "keys");
    info.model_ids = Strings(provider, "model_ids");
    info.extension = manifest.member_str("name");
    providers.push_back(std::move(info));
  }
  return providers;
}

bool Shares(const std::vector<std::string>& left,
            const std::vector<std::string>& right) {
  return std::ranges::any_of(left, [&](const auto& value) {
    return std::ranges::find(right, value) != right.end();
  });
}

void CheckProviders(const std::vector<ext::ProviderInfo>& existing,
                    const json::Value& manifest, std::string_view ignore) {
  for (const auto& provider : Providers(manifest)) {
    for (const auto& other : existing) {
      if (!ignore.empty() && other.extension == ignore)
        continue;
      if (other.id == provider.id)
        throw std::runtime_error("provider " + provider.id +
                                 " is already registered by " +
                                 other.extension);
      if (other.capability != provider.capability)
        continue;
      if (Shares(other.keys, provider.keys))
        throw std::runtime_error("provider " + provider.id +
                                 " shares an artifact key with provider " +
                                 other.id + " of " + other.extension);
      if (Shares(other.model_ids, provider.model_ids))
        throw std::runtime_error("provider " + provider.id +
                                 " shares a model ID with provider " +
                                 other.id + " of " + other.extension);
    }
  }
}

Module Load(const std::filesystem::path& path) {
  Module module;
  module.source = "module:" + std::filesystem::absolute(path).string();
  void* handle = platform::LoadModule(path);
  const auto symbol = [&](const char* name) {
    void* address = platform::ModuleSymbol(handle, name);
    if (!address)
      throw std::runtime_error(path.string() + " does not export " + name);
    return address;
  };
  const std::string_view build_id =
      reinterpret_cast<BuildIdFn>(symbol("gufo_ext_module_build_id_v1"))();
  module.manifest = json::parse(
      reinterpret_cast<ManifestFn>(symbol("gufo_ext_module_manifest_v1"))());
  const auto expected = ModuleBuildId(module.manifest);
  if (build_id != expected)
    throw std::runtime_error(path.string() + " was built for build identity " +
                             std::string(build_id) + ", this gufo expects " +
                             expected);
  module.name = module.manifest.member_str("name");
  module.register_extension =
      reinterpret_cast<RegisterFn>(symbol("gufo_ext_module_register_v1"));
  return module;
}

void Warn(const std::string& message) {
  std::cerr << "Warning: " << message << "\n";
}

const std::vector<Module>& Modules() {
  // Loaded once per process; every Registry instance registers the same set.
  static std::once_flag once;
  static std::vector<Module> modules;
  std::call_once(once, [] {
    if (g_disabled)
      return;
    if (!platform::ModulesBindToExecutable(GUFO_EXECUTABLE_FILE_NAME)) {
      Warn(std::string("extension modules load only into ") +
           GUFO_EXECUTABLE_FILE_NAME);
      return;
    }
    try {
      std::filesystem::path store;
      for (const auto& installed : extension_store::ReadStore(store)) {
        std::filesystem::path path;
        try {
          // Checked before loading: a module whose dependency this gufo
          // lacks would not resolve its symbols.
          const auto manifest = extension_store::Manifest(
              extension_store::SourceDirectory(store, installed.name));
          CheckDependencies(manifest, HostExtensionNames());
          path = extension_store::InstalledModulePath(store, installed.name);
        } catch (const std::exception& error) {
          Warn("skipping extension " + installed.name + ": " + error.what());
          continue;
        }
        if (!std::filesystem::exists(path)) {
          Warn("extension " + installed.name +
               " is not built for this gufo; run 'gufo extension update " +
               installed.name + "'");
          continue;
        }
        try {
          auto module = Load(path);
          if (module.name != installed.name)
            throw std::runtime_error("module declares extension " +
                                     module.name);
          module.replace_builtin = installed.replace_builtin;
          modules.push_back(std::move(module));
        } catch (const std::exception& error) {
          Warn("skipping extension " + installed.name + ": " + error.what());
        }
      }
    } catch (const std::exception& error) {
      Warn(std::string("skipping installed extensions: ") + error.what());
    }
  });
  return modules;
}
}  // namespace

std::string_view HostBuildId() {
  return GUFO_EXTENSION_BUILD_ID;
}

std::string ModuleBuildId(const json::Value& manifest) {
  std::vector<std::string> depends;
  if (const auto* array = manifest.find("depends");
      array && array->is_array()) {
    for (const auto& value : array->items())
      depends.push_back(value.get_str());
  }
  std::ranges::sort(depends);
  std::string lines;
  for (const auto& dependency : depends) {
    for (const auto& [name, identity] : HostExtensions()) {
      if (name == dependency && !identity.empty())
        lines += "host_extension=" + name + ":" + identity + "\n";
    }
  }
  const std::string base(HostBuildId());
  if (lines.empty())
    return base;
  const auto material = base + "\n" + lines;
  return crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(material.data()), material.size()));
}

void Disable() {
  g_disabled = true;
}

void CheckConflicts(const ext::Registry& registry, const json::Value& manifest,
                    std::string_view ignore) {
  const auto name = manifest.member_str("name");
  if (name != ignore &&
      std::ranges::any_of(registry.Extensions(),
                          [&](const auto& e) { return e.name == name; }))
    throw std::runtime_error("extension " + name + " is already registered");
  const auto providers = registry.Providers();
  CheckProviders({providers.begin(), providers.end()}, manifest, ignore);
}

void CheckConflicts(const json::Value& manifest, const json::Value& other) {
  if (manifest.member_str("name") == other.member_str("name"))
    throw std::runtime_error("extension " + other.member_str("name") +
                             " is already installed");
  CheckProviders(Providers(other), manifest, {});
}

std::vector<std::string> HostExtensionNames() {
  std::vector<std::string> names;
  for (const auto& [name, identity] : HostExtensions())
    names.push_back(name);
  return names;
}

void CheckDependencies(const json::Value& manifest,
                       const std::vector<std::string>& available,
                       const std::string& unavailable) {
  for (const auto& dependency : Strings(manifest, "depends")) {
    if (!unavailable.empty())
      throw std::runtime_error("extension " + manifest.member_str("name") +
                               " depends on " + dependency + ": " +
                               unavailable);
    if (std::ranges::find(available, dependency) == available.end())
      throw std::runtime_error(
          "extension " + manifest.member_str("name") + " depends on " +
          dependency +
          ", which this gufo does not build in; a module may depend only on "
          "an in-tree extension built into gufo");
  }
}

void Verify(const std::filesystem::path& module_path) {
  const auto module = Load(module_path);
  ext::Registry registry;
  module.register_extension(&registry, module.source.c_str());
}
}  // namespace gufo::ext::extension_modules

namespace gufo::ext {
bool ExtensionModuleShadows(std::string_view name) {
  return std::ranges::any_of(
      extension_modules::Modules(), [&](const auto& module) {
        return module.replace_builtin && module.name == name;
      });
}

void RegisterExtensionModules(Registry& registry) {
  // A module depends only on the in-tree extensions built into this
  // executable, whose code it links; a replaced built-in keeps that code.
  const auto hosts = extension_modules::HostExtensionNames();
  for (const auto& module : extension_modules::Modules()) {
    try {
      extension_modules::CheckDependencies(module.manifest, hosts);
      extension_modules::CheckConflicts(registry, module.manifest);
      module.register_extension(&registry, module.source.c_str());
    } catch (const std::exception& error) {
      extension_modules::Warn("skipping extension " + module.name + ": " +
                              error.what());
    }
  }
}
}  // namespace gufo::ext
