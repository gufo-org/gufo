// The frozen C++ `gufo extension`; see extension_manager_reference.hpp for
// its origin and the only edits. Do not change it to match the Rust crate.
// NOLINTBEGIN
#include "tests/ext/extension_manager/extension_manager_reference.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "gufo/ext/version.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/module.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/process.hpp"
#include "src/platform/os/publish.hpp"

namespace gufo::cli::extension_reference {
namespace {
std::vector<std::pair<std::string, std::string>>& Builtins() {
  static std::vector<std::pair<std::string, std::string>> builtins;
  return builtins;
}

std::map<std::string, std::string>& Downloads() {
  static std::map<std::string, std::string> bodies;
  return bodies;
}
}  // namespace

void SetBuiltins(std::vector<std::pair<std::string, std::string>> builtins) {
  Builtins() = std::move(builtins);
}

void SetDownloads(std::map<std::string, std::string> bodies) {
  Downloads() = std::move(bodies);
}

namespace extension_modules {
namespace {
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

void CheckBuiltinConflicts(const json::Value&, std::string_view) {
  throw std::logic_error("reference: the grids stop before a build");
}

void CheckConflicts(const json::Value&, const json::Value&) {
  throw std::logic_error("reference: the grids stop before a build");
}

void CheckDependencies(const json::Value&, const std::vector<std::string>&,
                       const std::string&) {
  throw std::logic_error("reference: the grids stop before a build");
}

void Verify(const std::filesystem::path&) {
  throw std::logic_error("reference: the grids stop before a build");
}
}  // namespace extension_modules

namespace extension_registry {
namespace {
constexpr std::string_view kOfficialIndex =
    "https://raw.githubusercontent.com/gufo-org/gufo-extension/main/"
    "index.json";

std::string Download(const std::string& url) {
  if (!url.starts_with("https://"))
    throw std::runtime_error(
        "the extension registry must be served over "
        "HTTPS: " +
        url);
  const auto found = Downloads().find(url);
  if (found == Downloads().end())
    throw std::runtime_error("cannot fetch the extension registry " + url +
                             ": not served");
  return found->second;
}

struct ApiVersion {
  int major = -1;
  int minor = -1;
  int revision = -1;
};

ApiVersion ParseVersion(std::string_view text) {
  ApiVersion version;
  int* parts[] = {&version.major, &version.minor, &version.revision};
  std::size_t index = 0;
  int value = -1;
  for (const char c : text) {
    if (std::isdigit(static_cast<unsigned char>(c))) {
      value = (value < 0 ? 0 : value * 10) + (c - '0');
    } else if (c == '.' && value >= 0 && index < 2) {
      *parts[index++] = value;
      value = -1;
    } else {
      return {};
    }
  }
  if (index != 2 || value < 0)
    return {};
  *parts[2] = value;
  return version;
}

std::string HostPlatform() {
  std::string name = platform::HostOsName();
  for (auto& c : name)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return name;
}

// ">= MAJOR.MINOR.REVISION" against this gufo: same series, revision at most
// the host's.
bool Compatible(std::string_view requirement) {
  if (!requirement.starts_with(">= "))
    return false;
  const auto requested = ParseVersion(requirement.substr(3));
  const auto host = ParseVersion(ext::RuntimeApiVersion());
  return requested.major >= 0 && requested.major == host.major &&
         requested.minor == host.minor && requested.revision <= host.revision;
}
}  // namespace

std::string IndexLocation() {
  if (const char* location = std::getenv("GUFO_EXTENSION_REGISTRY");
      location != nullptr && *location != '\0')
    return location;
  return std::string(kOfficialIndex);
}

json::Value FetchIndex() {
  const auto location = IndexLocation();
  std::string text;
  if (std::filesystem::is_regular_file(location)) {
    std::ifstream input(location, std::ios::binary);
    std::ostringstream content;
    content << input.rdbuf();
    text = content.str();
  } else {
    text = Download(location);
  }
  auto index = json::parse(text);
  if (index.member_size("schema") != 1 || !index.find("extensions") ||
      !index.find("extensions")->is_object())
    throw std::runtime_error("unsupported extension registry index at " +
                             location);
  return index;
}

bool Newer(std::string_view candidate, std::string_view installed) {
  const auto a = ParseVersion(candidate);
  const auto b = ParseVersion(installed);
  return std::tie(a.major, a.minor, a.revision) >
         std::tie(b.major, b.minor, b.revision);
}

std::optional<Release> Resolve(const json::Value& index, std::string_view name,
                               std::string_view version, std::string* why) {
  const auto* entry = index.find("extensions")->find(std::string(name));
  if (!entry) {
    *why = "the extension registry has no extension " + std::string(name);
    std::string names;
    for (const auto& [available, _] : index.find("extensions")->members())
      names += (names.empty() ? "" : ", ") + available;
    if (!names.empty())
      *why += "; it lists " + names;
    return std::nullopt;
  }
  const auto platform = HostPlatform();
  std::optional<Release> best;
  bool listed = false;
  if (const auto* releases = entry->find("releases");
      releases && releases->is_array()) {
    for (const auto& release : releases->items()) {
      const auto candidate = release.member_str("version");
      if (!version.empty() && candidate != version)
        continue;
      listed = true;
      bool on_platform = false;
      if (const auto* platforms = release.find("platforms");
          platforms && platforms->is_array()) {
        for (const auto& item : platforms->items())
          on_platform = on_platform || item.get_str() == platform;
      }
      if (!on_platform || !Compatible(release.member_str("api_version")))
        continue;
      if (best && !Newer(candidate, best->version))
        continue;
      auto digest = release.member_str("digest");
      if (digest.starts_with("sha256:"))
        digest = digest.substr(7);
      best = Release{std::string(name), candidate, entry->member_str("source"),
                     release.member_str("revision"), digest};
    }
  }
  if (!best) {
    *why = !listed ? "the extension registry has no " + std::string(name) +
                         " release " + std::string(version)
                   : "no reviewed " + std::string(name) + " release supports " +
                         platform + " and extension API " +
                         std::string(ext::RuntimeApiVersion());
  }
  return best;
}

std::vector<Listing> List() {
  const auto index = FetchIndex();
  std::vector<Listing> listings;
  for (const auto& [name, entry] : index.find("extensions")->members()) {
    Listing listing{name, entry.member_str("description"), {}, {}};
    listing.release = Resolve(index, name, {}, &listing.reason);
    listings.push_back(std::move(listing));
  }
  return listings;
}
}  // namespace extension_registry

namespace extension_store {
namespace {
std::string ReadText(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}
}  // namespace

std::filesystem::path StoreDirectory() {
  if (const char* override_dir = std::getenv("GUFO_EXTENSIONS_DIR");
      override_dir != nullptr && *override_dir != '\0')
    return override_dir;
  const auto data = platform::UserDataDirectory();
  if (data.empty())
    throw std::runtime_error(
        "cannot determine the user data directory; set GUFO_EXTENSIONS_DIR");
  return data / "gufo" / "extensions";
}

std::vector<Installed> Read(const std::filesystem::path& store) {
  const auto path = store / "installed.json";
  std::vector<Installed> installed;
  if (!std::filesystem::exists(path))
    return installed;
  const auto state = json::parse(ReadText(path));
  if (state.member_size("schema") != 1)
    throw std::runtime_error(path.string() + ": unsupported schema");
  if (const auto* entries = state.find("extensions");
      entries && entries->is_array()) {
    for (const auto& entry : entries->items()) {
      Installed item;
      item.name = entry.member_str("name");
      item.version = entry.member_str("version");
      item.digest = entry.member_str("digest");
      if (const auto* replace = entry.find("replace_builtin");
          replace && replace->is_bool())
        item.replace_builtin = replace->as_bool();
      if (const auto* source = entry.find("source"); source) {
        item.source.kind = source->member_str("kind");
        item.source.location = source->member_str("location");
        item.source.revision = source->member_str("revision");
      }
      installed.push_back(std::move(item));
    }
  }
  return installed;
}

std::vector<Installed> ReadStore(std::filesystem::path& directory) {
  directory = StoreDirectory();
  return Read(directory);
}

void Write(const std::filesystem::path& store,
           const std::vector<Installed>& installed) {
  auto entries = json::Value::array();
  for (const auto& item : installed) {
    auto entry = json::Value::object();
    entry["name"] = item.name;
    entry["version"] = item.version;
    auto source = json::Value::object();
    source["kind"] = item.source.kind;
    source["location"] = item.source.location;
    source["revision"] = item.source.revision;
    entry["source"] = std::move(source);
    entry["digest"] = item.digest;
    entry["replace_builtin"] = item.replace_builtin;
    entries.push_back(std::move(entry));
  }
  auto state = json::Value::object();
  state["schema"] = 1;
  state["extensions"] = std::move(entries);
  std::filesystem::create_directories(store);
  const auto temporary = store / "installed.json.tmp";
  {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    output << state.dump() << "\n";
    if (!output)
      throw std::runtime_error("cannot write " + temporary.string());
  }
  std::filesystem::rename(temporary, store / "installed.json");
}

std::filesystem::path SourceDirectory(const std::filesystem::path& store,
                                      std::string_view name) {
  return store / std::string(name) / "source";
}

std::filesystem::path ModulePath(const std::filesystem::path& store,
                                 std::string_view name,
                                 std::string_view build_id) {
  return store / std::string(name) / "modules" /
         (std::string(build_id) + std::string(platform::ModuleFileSuffix()));
}

json::Value Manifest(const std::filesystem::path& source) {
  return json::parse(ReadText(source / "extension.json"));
}

std::filesystem::path InstalledModulePath(const std::filesystem::path& store,
                                          std::string_view name) {
  return ModulePath(
      store, name,
      extension_modules::ModuleBuildId(Manifest(SourceDirectory(store, name))));
}

Sdk LocateSdk() {
  // GUFO_SDK_DIR names an SDK packaged separately. Installed: <prefix>/bin/gufo
  // and <prefix>/lib/gufo/sdk. Build tree: the SDK is staged beside gufo.
  std::vector<std::filesystem::path> candidates;
  if (const char* override_dir = std::getenv("GUFO_SDK_DIR");
      override_dir != nullptr && *override_dir != '\0') {
    candidates.emplace_back(override_dir);
  } else {
    const auto directory = platform::ExecutablePath().parent_path();
    candidates = {directory.parent_path() / "lib" / "gufo" / "sdk",
                  directory / "sdk"};
  }
  for (const auto& candidate : candidates) {
    if (!std::filesystem::exists(candidate / "sdk.json"))
      continue;
    Sdk sdk{candidate, json::parse(ReadText(candidate / "sdk.json"))};
    if (sdk.description.member_str("build_id") !=
        extension_modules::HostBuildId())
      throw std::runtime_error("the SDK in " + candidate.string() +
                               " belongs to another gufo build");
    return sdk;
  }
  throw std::runtime_error(
      "this gufo has no extension SDK: install it with gufo (lib/gufo/sdk) "
      "or set GUFO_SDK_DIR");
}
}  // namespace extension_store

namespace {
namespace fs = std::filesystem;
namespace store = extension_store;
namespace registry = extension_registry;

constexpr std::string_view kUsage =
    "Usage: gufo extension <COMMAND> [OPTIONS]\n\n"
    "Build extensions as modules for this gufo and manage them. Installed\n"
    "extensions load in every later gufo command; gufo itself is not "
    "rebuilt.\n\n"
    "Commands:\n"
    "  install <SOURCE>     Build and install an extension. SOURCE is a\n"
    "                       reviewed registry release, <name>[@<version>], a\n"
    "                       local directory or <git-url>@<revision>\n"
    "      --replace-builtin  Replace the built-in extension of the same name\n"
    "      --yes            Do not ask before building unvalidated code\n"
    "  list [--json]        List built-in, installed and registry extensions\n"
    "  update [NAME...]     Move registry installs to their newest reviewed\n"
    "                       release and build what this gufo lacks\n"
    "  remove <NAME>        Remove an installed extension\n\n"
    "Installed extensions live in $GUFO_EXTENSIONS_DIR, else\n"
    "$XDG_DATA_HOME/gufo/extensions. The registry index is\n"
    "$GUFO_EXTENSION_REGISTRY, else "
    "https://github.com/gufo-org/gufo-extension.\n";

struct Tools {
  std::string cmake;
  std::string generator;
  std::string make_program;
};

const std::regex& NamePattern() {
  static const std::regex pattern("^[a-z][a-z0-9_]*$");
  return pattern;
}

// Every tool the module build needs, reported together before any work.
Tools Preflight(const store::Sdk& sdk, bool needs_git) {
  std::vector<std::string> missing;
  const auto& description = sdk.description;
  const auto resolve = [&](const std::string& recorded,
                           std::string_view program) -> std::string {
    if (!recorded.empty() && fs::exists(recorded))
      return recorded;
    const auto found = platform::FindExecutable(program);
    return found.empty() ? std::string{} : found.string();
  };
  Tools tools;
  tools.cmake = resolve(description.member_str("cmake"), "cmake");
  if (tools.cmake.empty())
    missing.push_back("CMake (cmake), version 3.27 or newer");
  tools.generator = description.member_str("generator");
  if (tools.generator == "Ninja") {
    tools.make_program =
        resolve(description.member_str("make_program"), "ninja");
    if (tools.make_program.empty())
      missing.push_back("Ninja (ninja)");
  }
  if (const auto* compilers = description.find("compilers");
      compilers && compilers->is_object()) {
    for (const auto& [language, label] :
         {std::pair{"c", "C compiler"}, std::pair{"cxx", "C++ compiler"},
          std::pair{"hip", "HIP compiler"}}) {
      const auto path = compilers->member_str(language);
      if (!path.empty() && !fs::exists(path))
        missing.push_back(std::string(label) + " " + path);
    }
  }
  if (const auto path = description.member_str("hip_device_lib_path");
      !path.empty() && !fs::exists(path))
    missing.push_back("ROCm device libraries " + path);
  if (const auto* dependencies = description.find("dependencies");
      dependencies && dependencies->is_array()) {
    for (const auto& dependency : dependencies->items()) {
      const auto path = dependency.get_str();
      if (!path.empty() && !fs::exists(path))
        missing.push_back("dependency " + path);
    }
  }
  // The build environment of the host, for toolchains that read it.
  if (const auto* environment = description.find("environment");
      environment && environment->is_object()) {
    for (const auto& [name, value] : environment->members()) {
      if (std::getenv(name.c_str()) == nullptr)
        (void)platform::SetEnv(name, value.get_str());
    }
  }
  if (needs_git && platform::FindExecutable("git").empty())
    missing.push_back("Git (git)");
  if (!missing.empty()) {
    std::string message =
        "missing build tooling for extension modules of this gufo:";
    for (const auto& item : missing)
      message += "\n  - " + item;
    message +=
        "\nModules must be built with the exact toolchain and libraries gufo "
        "was built with (" +
        (sdk.root / "profile.cmake").string() +
        "). Use the environment that built gufo, its `nix develop` shell or "
        "the gufo-runtime image.";
    throw std::runtime_error(message);
  }
  return tools;
}

void Run(const Tools& tools, const std::vector<std::string>& arguments,
         const std::string& what) {
  std::string error;
  const int status =
      platform::RunInherited(tools.cmake.c_str(), arguments, &error);
  if (status != 0)
    throw std::runtime_error(what + " failed" +
                             (error.empty() ? "" : ": " + error));
}

// Builds `name` from `source` into `module`, leaving no build tree behind.
void Build(const store::Sdk& sdk, const Tools& tools, const fs::path& source,
           const std::string& name, const fs::path& build,
           const fs::path& module) {
  fs::remove_all(build);
  std::vector<std::string> configure = {
      "-S",
      sdk.root.string(),
      "-B",
      build.string(),
      "-G",
      tools.generator,
      "-C",
      (sdk.root / "profile.cmake").string(),
      "-DGUFO_EXTENSION_DIRS=" + source.string(),
      "-DGUFO_EXTENSION_MODULES=" + name,
  };
  if (!tools.make_program.empty())
    configure.push_back("-DCMAKE_MAKE_PROGRAM=" + tools.make_program);
  Run(tools, configure, "configuring extension " + name);
  Run(tools,
      {"--build", build.string(), "--target", "gufo_ext_module_" + name,
       "--parallel"},
      "building extension " + name);
  const auto built =
      build / "extension-modules" /
      ("gufo-ext-" + name + std::string(platform::ModuleFileSuffix()));
  fs::create_directories(module.parent_path());
  fs::copy_file(built, module, fs::copy_options::overwrite_existing);
  fs::remove_all(build);
}

std::string TreeDigest(const fs::path& root) {
  std::vector<fs::path> files;
  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    // Name a symlink by its own path, as the registry's digest does;
    // fs::relative would name it by its target's.
    if (entry.is_regular_file())
      files.push_back(entry.path().lexically_relative(root));
  }
  std::ranges::sort(files);
  crypto::Sha256Hasher hasher;
  std::vector<char> buffer(1 << 16);
  for (const auto& file : files) {
    const auto name = file.generic_string();
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(name.data()), name.size() + 1});
    std::ifstream input(root / file, std::ios::binary);
    while (input.read(buffer.data(),
                      static_cast<std::streamsize>(buffer.size())) ||
           input.gcount() > 0) {
      hasher.Update({reinterpret_cast<const std::uint8_t*>(buffer.data()),
                     static_cast<std::size_t>(input.gcount())});
    }
  }
  return hasher.FinishHex();
}

void CopySource(const fs::path& from, const fs::path& to) {
  fs::create_directories(to);
  for (auto it = fs::recursive_directory_iterator(from);
       it != fs::recursive_directory_iterator(); ++it) {
    // fs::relative resolves symlinks, which would copy a file symlink over
    // its target.
    const auto relative = it->path().lexically_relative(from);
    if (relative.begin()->string() == ".git") {
      it.disable_recursion_pending();
      continue;
    }
    if (it->is_directory())
      fs::create_directories(to / relative);
    else
      fs::copy(it->path(), to / relative, fs::copy_options::copy_symlinks);
  }
}

struct Request {
  store::Source source;
  bool replace_builtin = false;
  bool yes = false;
  std::string registry_name;     // install <name>[@<version>]
  std::string registry_version;  // empty: the newest compatible release
};

const std::regex& RegistryPattern() {
  static const std::regex pattern(
      "^([a-z][a-z0-9_]*)(@([0-9]+\\.[0-9]+\\.[0-9]+))?$");
  return pattern;
}

Request ParseSource(const std::string& text) {
  Request request;
  std::error_code ec;
  if (fs::is_directory(text, ec)) {
    request.source = {"path", fs::canonical(text).string(), ""};
    return request;
  }
  const bool url = text.starts_with("https://") ||
                   text.starts_with("http://") || text.starts_with("ssh://") ||
                   text.starts_with("file://") || text.starts_with("git@");
  if (url) {
    const auto at = text.rfind('@');
    if (at == std::string::npos || at + 1 == text.size() ||
        (text.starts_with("git@") && at < 4))
      throw std::runtime_error("pin a revision: " + text + "@<commit-or-tag>");
    request.source = {"git", text.substr(0, at), text.substr(at + 1)};
    return request;
  }
  if (text == "list" || text == "update" || text == "remove" ||
      text == "install")
    throw std::runtime_error("'" + text +
                             "' is a command: did you mean 'gufo extension " +
                             text + "'?");
  std::smatch match;
  if (std::regex_match(text, match, RegistryPattern())) {
    request.registry_name = match[1];
    request.registry_version = match[3];
    return request;
  }
  throw std::runtime_error("no such directory, git source or registry name: " +
                           text);
}

bool Confirm(const Request& request) {
  const auto& source = request.source;
  std::cerr
      << "WARNING: " << source.location
      << (source.revision.empty() ? "" : "@" + source.revision)
      << " has not been validated by the Gufo maintainers.\n"
         "It may contain malicious code, which runs while it builds and in "
         "every\ngufo command that loads it. Review the source before "
         "continuing.\n";
  if (request.yes)
    return true;
  if (true)  // the reference never asks
    throw std::runtime_error(
        "pass --yes to install unvalidated code without a terminal");
  std::cerr << "Continue? [y/N] " << std::flush;
  std::string answer;
  std::getline(std::cin, answer);
  return answer == "y" || answer == "Y" || answer == "yes";
}

// Fetches the pinned source into `destination`; returns the exact revision.
// A Git source is cloned into `scratch` and only its tree is copied: on
// Windows, files under a fresh .git can stay locked by Git helpers or
// scanners for a while, so the clone is removed best-effort.
std::string Fetch(const store::Source& source, const fs::path& destination,
                  const fs::path& scratch) {
  if (source.kind == "path") {
    CopySource(source.location, destination);
    return {};
  }
  std::error_code ignored;
  fs::remove_all(scratch, ignored);
  const auto clone_dir = scratch / "clone";
  std::string error;
  // Exact bytes: line-ending conversion would change the reviewed digest.
  const std::vector<std::string> clone = {
      "-c",       "core.autocrlf=false", "clone",         "--quiet",
      "--config", "core.autocrlf=false", source.location, clone_dir.string()};
  const std::vector<std::string> checkout = {"-C",       clone_dir.string(),
                                             "checkout", "--quiet",
                                             "--detach", source.revision};
  if (platform::RunInherited("git", clone, &error) != 0 ||
      platform::RunInherited("git", checkout, &error) != 0)
    throw std::runtime_error("cannot fetch " + source.location + "@" +
                             source.revision +
                             (error.empty() ? "" : ": " + error));
  // Detached: HEAD holds the commit itself.
  std::string commit;
  {
    std::ifstream head(clone_dir / ".git" / "HEAD");
    std::getline(head, commit);
  }
  CopySource(clone_dir, destination);
  fs::remove_all(scratch, ignored);
  return commit;
}

std::vector<std::string> BuiltinNames() {
  std::vector<std::string> names;
  for (const auto& extension : Builtins())
    names.push_back(extension.first);
  return names;
}

platform::FileLock LockStore(const fs::path& directory) {
  fs::create_directories(directory);
  return platform::FileLock::Acquire((directory / ".lock").string());
}

std::string Describe(const store::Installed& installed) {
  if (installed.source.kind == "registry")
    return "reviewed release from the extension registry, " +
           installed.source.location + "@" + installed.source.revision;
  return installed.source.location +
         (installed.source.revision.empty()
              ? ", sha256 " + installed.digest.substr(0, 12)
              : "@" + installed.source.revision);
}

// Refuses, before building, a dependency the SDK's gufo does not build in.
void CheckSdkDependencies(const store::Sdk& sdk, const json::Value& manifest) {
  std::vector<std::string> host_extensions;
  if (const auto* names = sdk.description.find("host_extensions");
      names && names->is_array()) {
    for (const auto& host_extension : names->items())
      host_extensions.push_back(host_extension.get_str());
  }
  std::string unavailable;
  if (const auto* reason = sdk.description.find("host_extensions_unavailable");
      reason && reason->is_string())
    unavailable = reason->get_str();
  extension_modules::CheckDependencies(manifest, host_extensions, unavailable);
}

// Fetches, checks, builds and records one extension; the store is locked.
// A registry release must match its reviewed digest before anything builds.
store::Installed Perform(const fs::path& directory, const store::Sdk& sdk,
                         const Tools& tools, const store::Source& source,
                         bool replace_builtin,
                         const std::string& expected_digest) {
  const auto staging = directory / ".staging";
  fs::remove_all(staging);
  store::Installed installed;
  installed.source = source;
  installed.source.revision =
      Fetch(source, staging / "source", directory / ".fetch");
  const auto manifest = store::Manifest(staging / "source");
  installed.name = manifest.member_str("name");
  installed.version = manifest.member_str("version");
  installed.replace_builtin = replace_builtin;
  if (!std::regex_match(installed.name, NamePattern()))
    throw std::runtime_error("invalid extension name '" + installed.name + "'");
  installed.digest = TreeDigest(staging / "source");
  if (!expected_digest.empty() && installed.digest != expected_digest)
    throw std::runtime_error(
        installed.name + " at " + installed.source.revision +
        " does not match its reviewed release: sha256 " + installed.digest +
        ", the registry lists " + expected_digest);

  const auto names = BuiltinNames();
  const bool builtin = std::ranges::find(names, installed.name) != names.end();
  if (builtin && !replace_builtin)
    throw std::runtime_error(installed.name +
                             " is built into this gufo; pass "
                             "--replace-builtin to replace it");
  if (!builtin && replace_builtin)
    throw std::runtime_error("--replace-builtin: this gufo has no built-in " +
                             installed.name);
  extension_modules::CheckBuiltinConflicts(
      manifest, replace_builtin ? installed.name : "");
  CheckSdkDependencies(sdk, manifest);
  auto all = store::Read(directory);
  for (const auto& other : all) {
    if (other.name != installed.name)
      extension_modules::CheckConflicts(
          manifest,
          store::Manifest(store::SourceDirectory(directory, other.name)));
  }

  const auto module = staging / "modules" /
                      (extension_modules::ModuleBuildId(manifest) +
                       std::string(platform::ModuleFileSuffix()));
  Build(sdk, tools, staging / "source", installed.name, staging / "build",
        module);
  extension_modules::Verify(module);

  fs::remove_all(directory / installed.name);
  fs::rename(staging, directory / installed.name);
  std::erase_if(
      all, [&](const auto& other) { return other.name == installed.name; });
  all.push_back(installed);
  store::Write(directory, all);
  return installed;
}

int Install(Request request) {
  std::string expected_digest;
  if (!request.registry_name.empty()) {
    std::string why;
    const auto release =
        registry::Resolve(registry::FetchIndex(), request.registry_name,
                          request.registry_version, &why);
    if (!release)
      throw std::runtime_error(why);
    request.source = {"registry", release->source, release->revision};
    expected_digest = release->digest;
    std::cerr << "Installing " << release->name << " " << release->version
              << ", reviewed at " << release->revision << ", from "
              << registry::IndexLocation() << "\n";
  }
  const auto sdk = store::LocateSdk();
  const auto tools = Preflight(sdk, request.source.kind != "path");
  if (request.source.kind != "registry" && !Confirm(request)) {
    std::cerr << "Not installed.\n";
    return 1;
  }
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  const auto installed = Perform(directory, sdk, tools, request.source,
                                 request.replace_builtin, expected_digest);
  std::cout << "Installed " << installed.name << " " << installed.version
            << " (" << Describe(installed) << ")\n";
  return 0;
}

// Brings installed extensions up to date: a registry install moves to its
// newest reviewed release this gufo supports, and every extension without a
// module for this gufo's build identity is built from its pinned source.
int Update(std::span<const char* const> names) {
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  const auto all = store::Read(directory);
  std::vector<std::string> selected(names.begin(), names.end());
  for (const auto& name : selected) {
    if (std::ranges::none_of(all,
                             [&](const auto& e) { return e.name == name; }))
      throw std::runtime_error("extension " + name + " is not installed");
  }
  std::optional<json::Value> index;
  std::vector<std::pair<store::Installed, registry::Release>> upgrades;
  std::vector<store::Installed> stale;
  for (const auto& installed : all) {
    if (!selected.empty() &&
        std::ranges::find(selected, installed.name) == selected.end())
      continue;
    if (installed.source.kind == "registry") {
      if (!index)
        index = registry::FetchIndex();
      std::string why;
      const auto release = registry::Resolve(*index, installed.name, {}, &why);
      if (release && registry::Newer(release->version, installed.version)) {
        upgrades.emplace_back(installed, *release);
        continue;
      }
    }
    if (fs::exists(store::InstalledModulePath(directory, installed.name)))
      std::cout << installed.name << " " << installed.version
                << " is up to date\n";
    else
      stale.push_back(installed);
  }
  if (upgrades.empty() && stale.empty())
    return 0;
  const auto sdk = store::LocateSdk();
  const auto tools = Preflight(sdk, !upgrades.empty());
  for (const auto& [installed, release] : upgrades) {
    const auto updated = Perform(directory, sdk, tools,
                                 {"registry", release.source, release.revision},
                                 installed.replace_builtin, release.digest);
    std::cout << "Updated " << installed.name << " " << installed.version
              << " to " << updated.version << " (" << Describe(updated)
              << ")\n";
  }
  for (const auto& installed : stale) {
    CheckSdkDependencies(sdk, store::Manifest(store::SourceDirectory(
                                  directory, installed.name)));
    const auto module = store::InstalledModulePath(directory, installed.name);
    auto pending = module;
    pending += ".new";
    Build(sdk, tools, store::SourceDirectory(directory, installed.name),
          installed.name, directory / installed.name / "build", pending);
    extension_modules::Verify(pending);
    fs::rename(pending, module);
    std::cout << "Updated " << installed.name << " " << installed.version
              << " for this gufo\n";
  }
  return 0;
}

int Remove(const std::string& name) {
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  auto all = store::Read(directory);
  if (std::erase_if(all, [&](const auto& e) { return e.name == name; }) == 0)
    throw std::runtime_error("extension " + name + " is not installed");
  store::Write(directory, all);
  fs::remove_all(directory / name);
  std::cout << "Removed " << name
            << ". Running gufo processes keep it until they exit.\n";
  return 0;
}

// Every extension this gufo knows about, one row per name: built in,
// installed as a module, or offered by the registry. The registry is optional
// here: without it the local extensions are still listed.
int List(bool json_mode) {
  struct Row {
    std::string name;
    std::string version;  // built-in or installed version
    std::string description;
    bool builtin = false;
    const store::Installed* installed = nullptr;
    std::string status;  // installed module: ready or needs update
    std::string newest;  // newest registry release this gufo supports
    std::string reason;  // why no registry release qualifies
  };
  std::vector<Row> rows;
  const auto row = [&](const std::string& name) -> Row& {
    const auto found = std::ranges::find(rows, name, &Row::name);
    if (found != rows.end())
      return *found;
    rows.push_back(Row{name});
    return rows.back();
  };
  for (const auto& extension : Builtins()) {
    auto& item = row(extension.first);
    item.builtin = true;
    item.version = extension.second;
  }
  const auto directory = store::StoreDirectory();
  const auto all = store::Read(directory);
  for (const auto& installed : all) {
    auto& item = row(installed.name);
    item.installed = &installed;
    item.version = installed.version;
    std::error_code missing;
    try {
      item.status =
          fs::exists(store::InstalledModulePath(directory, installed.name),
                     missing)
              ? "ready"
              : "needs update";
    } catch (const std::exception&) {
      item.status = "needs update";
    }
  }
  std::string registry_error;
  try {
    for (const auto& listing : registry::List()) {
      auto& item = row(listing.name);
      item.description = listing.description;
      item.newest = listing.release ? listing.release->version : std::string();
      item.reason = listing.reason;
    }
  } catch (const std::exception& error) {
    registry_error = error.what();
  }
  std::ranges::sort(rows, {}, &Row::name);

  if (json_mode) {
    auto report = json::Value::object();
    report["buildId"] = std::string(extension_modules::HostBuildId());
    report["store"] = directory.string();
    report["registry"] = registry::IndexLocation();
    report["registryError"] = registry_error;
    auto extensions = json::Value::array();
    for (const auto& item : rows) {
      auto entry = json::Value::object();
      entry["name"] = item.name;
      entry["version"] = item.version;
      entry["description"] = item.description;
      entry["builtin"] = item.builtin;
      entry["installed"] = item.installed != nullptr;
      entry["status"] = item.status;
      entry["newest"] = item.newest;
      entry["reason"] = item.reason;
      if (item.installed) {
        entry["sourceKind"] = item.installed->source.kind;
        entry["source"] = item.installed->source.location;
        entry["revision"] = item.installed->source.revision;
        entry["digest"] = item.installed->digest;
        entry["replaceBuiltin"] = item.installed->replace_builtin;
      }
      extensions.push_back(std::move(entry));
    }
    report["extensions"] = std::move(extensions);
    std::cout << report.dump() << "\n";
    return 0;
  }
  if (!registry_error.empty())
    std::cerr << "Warning: " << registry_error << "\n";
  std::cout << "Extensions (installed in " << directory.string() << "):\n";
  for (const auto& item : rows) {
    std::cout << "  " << item.name << " "
              << (item.version.empty() ? item.newest : item.version);
    std::vector<std::string> marks;
    if (item.installed) {
      marks.push_back("installed, " + item.status);
      if (item.installed->replace_builtin)
        marks.push_back("replaces built-in");
    } else if (item.builtin) {
      marks.push_back("built-in");
    }
    if (!item.version.empty() && !item.newest.empty() &&
        registry::Newer(item.newest, item.version))
      marks.push_back(item.newest + " available");
    if (item.version.empty() && item.newest.empty() && !item.reason.empty())
      marks.push_back(item.reason);
    if (!marks.empty()) {
      std::string joined;
      for (const auto& mark : marks)
        joined += (joined.empty() ? "" : "; ") + mark;
      std::cout << "  [" << joined << "]";
    }
    if (!item.description.empty())
      std::cout << "  " << item.description;
    if (item.installed && item.installed->source.kind != "registry")
      std::cout << "  " << item.installed->source.location
                << (item.installed->source.revision.empty()
                        ? ""
                        : "@" + item.installed->source.revision);
    std::cout << "\n";
  }
  return 0;
}
}  // namespace

int RunExtension(std::span<const char* const> args) {
  if (args.empty() || std::string_view(args[0]) == "--help" ||
      std::string_view(args[0]) == "-h") {
    std::cout << kUsage;
    return args.empty() ? 2 : 0;
  }
  const std::string_view command = args[0];
  const auto rest = args.subspan(1);
  try {
    if (command == "install") {
      Request request;
      std::string source;
      for (const std::string_view arg : rest) {
        if (arg == "--replace-builtin")
          request.replace_builtin = true;
        else if (arg == "--yes")
          request.yes = true;
        else if (arg.starts_with("-") || !source.empty())
          throw std::runtime_error("unexpected argument " + std::string(arg));
        else
          source = arg;
      }
      if (source.empty())
        throw std::runtime_error("install needs a SOURCE");
      auto parsed = ParseSource(source);
      parsed.replace_builtin = request.replace_builtin;
      parsed.yes = request.yes;
      return Install(parsed);
    }
    if (command == "list") {
      if (rest.size() > 1 ||
          (rest.size() == 1 && std::string_view(rest[0]) != "--json"))
        throw std::runtime_error("usage: gufo extension list [--json]");
      return List(rest.size() == 1);
    }
    if (command == "update")
      return Update(rest);
    if (command == "remove") {
      if (rest.size() != 1)
        throw std::runtime_error("usage: gufo extension remove <NAME>");
      return Remove(rest[0]);
    }
    throw std::runtime_error("unknown extension command " +
                             std::string(command));
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
}  // namespace gufo::cli::extension_reference
// NOLINTEND
