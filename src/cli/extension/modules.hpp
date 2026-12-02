#pragma once

// Loading of installed extension modules (gufo-org/gufo#1075).

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::ext {
class Registry;
// Called by the generated registry of the gufo executable: whether an
// installed module replaces the built-in extension `name`, and registering
// every loadable module after the built-in extensions. A module that is
// stale, unloadable or conflicting is skipped with a warning, so a broken
// module never keeps `gufo extension` from repairing the store.
bool ExtensionModuleShadows(std::string_view name);
void RegisterExtensionModules(Registry& registry);
}  // namespace gufo::ext

namespace gufo::cli::extension_modules {
// This executable's extension build identity.
std::string_view HostBuildId();
// The build identity of the module `manifest` describes: HostBuildId(), plus
// the identities of the host extensions it depends on that export anything,
// as cmake/GufoExtension.cmake's _gufo_module_build_id computes it.
std::string ModuleBuildId(const json::Value& manifest);
// `gufo extension` manages the store without loading it.
void Disable();
// Throws when `manifest` claims an extension, provider, artifact key or model
// ID registered in `registry` by an extension other than `ignore`.
void CheckConflicts(const ext::Registry& registry, const json::Value& manifest,
                    std::string_view ignore = {});
// Throws when `other` (another installed manifest) conflicts with `manifest`.
void CheckConflicts(const json::Value& manifest, const json::Value& other);
// Throws unless every extension `manifest` lists in `depends` is one of
// `available`, the extensions built into this gufo that modules can use, or
// with `unavailable` as the reason when modules cannot have dependencies.
void CheckDependencies(const json::Value& manifest,
                       const std::vector<std::string>& available,
                       const std::string& unavailable = {});
// The in-tree extensions built into this executable that modules may depend on.
std::vector<std::string> HostExtensionNames();
// Loads `module` like gufo would, checks its build identity and exports, and
// runs its registration entry in an empty registry.
void Verify(const std::filesystem::path& module);
}  // namespace gufo::cli::extension_modules
