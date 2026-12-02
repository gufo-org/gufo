// The frozen C++ `gufo model`; see model_manager_reference.hpp for the
// seams, which are defined first.
#include "tests/ext/extension_manager/model_manager_reference.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <optional>
#include <regex>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/publish.hpp"
#include "tests/ext/extension_manager/extension_manager_reference.hpp"

// ---- seams
namespace gufo::cli::model_reference {
Fakes& Fake() {
  static Fakes fakes;
  return fakes;
}

ext::ModelSourceModel FakeResolve(std::string_view repo) {
  const auto found = Fake().resolved.find(std::string(repo));
  if (found == Fake().resolved.end())
    throw std::runtime_error("the fake source cannot resolve " +
                             std::string(repo));
  return found->second;
}

std::string_view BuiltinModelCatalog() {
  return Fake().builtin;
}

namespace model_download {
void Fetch(const std::vector<Item>& items, const std::filesystem::path& store,
           const Options& options) {
  Fake().fetched.push_back("connections " +
                           std::to_string(options.connections));
  std::filesystem::create_directories(store / "blobs");
  for (const auto& item : items) {
    Fake().fetched.push_back(item.repo + "|" + item.revision + "|" + item.path +
                             "|" + std::to_string(item.size) + "|" +
                             item.sha256);
    const auto found = Fake().blobs.find(item.sha256);
    std::ofstream(store / "blobs" / item.sha256, std::ios::binary)
        << (found == Fake().blobs.end() ? "unknown " + item.sha256
                                        : found->second);
  }
}

std::string Get(const std::string& url, std::uint64_t limit) {
  const auto& endpoint = Fake().endpoint;
  const auto key =
      url.starts_with(endpoint) ? url.substr(endpoint.size()) : url;
  Fake().requests.push_back(key + " " + std::to_string(limit));
  const auto found = Fake().hub.find(key);
  if (found == Fake().hub.end())
    throw std::runtime_error("HTTP 404 from " + url);
  if (found->second.size() > limit)
    throw std::runtime_error(url + " is larger than " + std::to_string(limit) +
                             " bytes");
  return found->second;
}

std::string EscapePath(std::string_view path) {
  return std::string(path);
}

std::string Endpoint() {
  return Fake().endpoint;
}
}  // namespace model_download

namespace ext {
std::vector<ProviderInfo> Registry::Providers() const {
  std::vector<ProviderInfo> providers;
  for (const auto& source : Fake().sources)
    providers.push_back({source.provider, source.extension});
  return providers;
}

std::vector<ExtensionInfo> Registry::Extensions() const {
  std::vector<ExtensionInfo> extensions;
  for (const auto& source : Fake().sources)
    extensions.push_back({source.extension, source.version});
  return extensions;
}

void RegisterBuiltExtensions(Registry&) {}

const std::vector<ModelSource>& ModelSources() {
  static std::vector<ModelSource> sources;
  sources.clear();
  for (const auto& fake : Fake().sources) {
    ModelSource source{fake.owner, fake.provider, {}};
    if (fake.resolves)
      source.resolve = [](std::string_view repo, const ModelSourceHub&) {
        return FakeResolve(repo);
      };
    sources.push_back(std::move(source));
  }
  return sources;
}

const ModelSource* FindModelSource(std::string_view owner) {
  for (const auto& source : ModelSources()) {
    if (source.owner == owner)
      return &source;
  }
  return nullptr;
}
}  // namespace ext

namespace extension_registry {
Metadata FetchMetadata(const Release& release, const std::filesystem::path&) {
  const auto found = Fake().metadata.find(release.name);
  if (found == Fake().metadata.end())
    throw std::runtime_error("cannot read " + release.source + "@" +
                             release.revision + ": fake failure");
  return {json::parse(found->second.first), json::parse(found->second.second)};
}
}  // namespace extension_registry
}  // namespace gufo::cli::model_reference

// ---- catalog.cpp

namespace gufo::cli::model_reference::model_catalog {
namespace {
namespace fs = std::filesystem;

const std::regex& IdPattern() {
  static const std::regex pattern("^[a-z0-9][a-z0-9._-]*$");
  return pattern;
}
const std::regex& RolePattern() {
  static const std::regex pattern("^[a-z][a-z0-9_-]*$");
  return pattern;
}
const std::regex& OptionPattern() {
  static const std::regex pattern("^--[a-z][a-z0-9-]*$");
  return pattern;
}
const std::regex& RepoPattern() {
  static const std::regex pattern(
      "^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$");
  return pattern;
}
const std::regex& RevisionPattern() {
  static const std::regex pattern("^[0-9a-f]{40}$");
  return pattern;
}
const std::regex& Sha256Pattern() {
  static const std::regex pattern("^[0-9a-f]{64}$");
  return pattern;
}

std::vector<std::string> Strings(const json::Value& object,
                                 const std::string& key) {
  std::vector<std::string> values;
  const auto* array = object.find(key);
  if (array == nullptr)
    return values;
  if (!array->is_array())
    throw std::runtime_error(key + " must be an array of strings");
  for (const auto& item : array->items()) {
    if (!item.is_string())
      throw std::runtime_error(key + " must be an array of strings");
    values.push_back(item.str());
  }
  return values;
}

Install ParseInstall(const std::string& text) {
  if (text == "required")
    return Install::kRequired;
  if (text == "default")
    return Install::kDefault;
  if (text == "optional")
    return Install::kOptional;
  throw std::runtime_error("install must be required, default or optional");
}

std::string ReadText(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}

Component ParseComponent(const json::Value& declared, const json::Value* lock) {
  Component component;
  component.role = declared.member_str("role");
  if (!std::regex_match(component.role, RolePattern()))
    throw std::runtime_error("invalid component role '" + component.role + "'");
  const auto where = "component " + component.role + ": ";
  component.option = declared.member_str("option");
  if (!std::regex_match(component.option, OptionPattern()))
    throw std::runtime_error(where + "invalid option '" + component.option +
                             "'");
  component.install = ParseInstall(declared.member_str("install"));
  const auto* source = declared.find("source");
  if (source == nullptr || !source->is_object())
    throw std::runtime_error(where + "missing source");
  component.repo = source->member_str("hf");
  component.revision = source->member_str("revision");
  if (!std::regex_match(component.repo, RepoPattern()))
    throw std::runtime_error(where + "source.hf must be <owner>/<name>");
  if (!std::regex_match(component.revision, RevisionPattern()))
    throw std::runtime_error(where + "source.revision must be a 40-hex commit");
  if (lock == nullptr || !lock->is_object())
    throw std::runtime_error(where +
                             "not in models.lock.json; run "
                             "tools/models/lock.py");
  // The lock must describe exactly this source and selection.
  const auto* locked_source = lock->find("source");
  if (locked_source == nullptr ||
      locked_source->member_str("hf") != component.repo ||
      locked_source->member_str("revision") != component.revision ||
      Strings(*lock, "include") != Strings(declared, "include") ||
      Strings(*lock, "exclude") != Strings(declared, "exclude"))
    throw std::runtime_error(where +
                             "models.lock.json is stale; run "
                             "tools/models/lock.py");
  const auto* files = lock->find("files");
  if (files == nullptr || !files->is_array() || files->items().empty())
    throw std::runtime_error(where + "the lock lists no files");
  for (const auto& item : files->items()) {
    File file;
    file.path = item.member_str("path");
    file.sha256 = item.member_str("sha256");
    const auto* size = item.find("size");
    if (!SafeRelativePath(file.path))
      throw std::runtime_error(where + "unsafe file path '" + file.path + "'");
    if (!std::regex_match(file.sha256, Sha256Pattern()))
      throw std::runtime_error(where + file.path + " has no SHA-256");
    if (size == nullptr || !size->is_number() || size->as_double(-1) < 0)
      throw std::runtime_error(where + file.path + " has no size");
    file.size = static_cast<std::uint64_t>(size->as_double());
    component.files.push_back(std::move(file));
  }
  component.entry = declared.member_str("entry");
  if (component.entry.empty()) {
    if (component.files.size() != 1)
      throw std::runtime_error(where +
                               "several files: name the entry, or \".\" for "
                               "the model directory");
    component.entry = component.files.front().path;
  } else if (component.entry != "." &&
             std::ranges::none_of(component.files, [&](const File& file) {
               return file.path == component.entry;
             })) {
    throw std::runtime_error(where + "entry " + component.entry +
                             " is not one of its files");
  }
  return component;
}

Model ParseModel(const json::Value& declared, const json::Value& lock) {
  Model model;
  model.id = declared.member_str("id");
  if (!std::regex_match(model.id, IdPattern()) ||
      model.id.find("..") != std::string::npos)
    throw std::runtime_error("invalid model id '" + model.id + "'");
  model.provider = declared.member_str("provider");
  model.license = declared.member_str("license");
  model.description = declared.member_str("description");
  if (model.provider.empty())
    throw std::runtime_error("model " + model.id + ": missing provider");
  const auto* components = declared.find("components");
  if (components == nullptr || !components->is_array() ||
      components->items().empty())
    throw std::runtime_error("model " + model.id + ": no components");
  const auto* locked = lock.is_object() ? lock.find(model.id) : nullptr;
  int primary = 0;
  for (const auto& item : components->items()) {
    const auto* role_lock = locked != nullptr && locked->is_object()
                                ? locked->find(item.member_str("role"))
                                : nullptr;
    try {
      auto component = ParseComponent(item, role_lock);
      if (model.Find(component.role) != nullptr)
        throw std::runtime_error("duplicate component " + component.role);
      if (component.option == "--model") {
        if (component.install != Install::kRequired)
          throw std::runtime_error("the --model component must be required");
        ++primary;
      }
      model.components.push_back(std::move(component));
    } catch (const std::exception& error) {
      throw std::runtime_error("model " + model.id + ": " + error.what());
    }
  }
  if (primary != 1)
    throw std::runtime_error("model " + model.id +
                             ": exactly one component must fill --model");
  // Components share the model directory: one path, one file.
  std::vector<const File*> seen;
  for (const auto& component : model.components) {
    for (const auto& file : component.files) {
      for (const auto* other : seen) {
        if (other->path == file.path && other->sha256 != file.sha256)
          throw std::runtime_error("model " + model.id + ": two files at " +
                                   file.path);
      }
      seen.push_back(&file);
    }
  }
  return model;
}

// Adds one extension's models; a broken extension becomes a problem.
void Add(Catalog& catalog, const json::Value& models, const json::Value& lock,
         const std::string& extension, const std::string& version,
         const std::string& status = "built-in") {
  try {
    for (auto& model : Parse(models, lock, extension, version)) {
      if (const auto* other = catalog.Find(model.id)) {
        catalog.problems.push_back(extension + ": model " + model.id +
                                   " is already provided by " +
                                   other->extension);
        continue;
      }
      model.extension_status = status;
      catalog.models.push_back(std::move(model));
    }
  } catch (const std::exception& error) {
    catalog.problems.push_back(extension + ": " + error.what());
  }
}
}  // namespace

const Component* Model::Find(std::string_view role) const {
  for (const auto& component : components) {
    if (component.role == role)
      return &component;
  }
  return nullptr;
}

const Component& Model::Primary() const {
  for (const auto& component : components) {
    if (component.option == "--model")
      return component;
  }
  throw std::logic_error("model without a --model component");
}

const Model* Catalog::Find(std::string_view id) const {
  for (const auto& model : models) {
    if (model.id == id)
      return &model;
  }
  return nullptr;
}

std::vector<Model> Parse(const json::Value& models, const json::Value& lock,
                         const std::string& extension,
                         const std::string& version) {
  std::vector<Model> parsed;
  if (!models.is_array())
    throw std::runtime_error("models must be an array");
  for (const auto& item : models.items()) {
    auto model = ParseModel(item, lock);
    if (std::ranges::any_of(
            parsed, [&](const Model& other) { return other.id == model.id; }))
      throw std::runtime_error("duplicate model " + model.id);
    model.extension = extension;
    model.extension_version = version;
    parsed.push_back(std::move(model));
  }
  return parsed;
}

namespace {
std::string Lower(std::string text) {
  for (auto& c : text)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

// Models of reviewed extensions this gufo can install but has neither built
// in nor installed, read from each newest compatible release's commit. Local
// extensions stay authoritative: an installed one gains models through
// `gufo extension update`. Registry failures become problems.
void AddRegistry(Catalog& catalog, const std::vector<std::string>& local,
                 const fs::path& cache) {
  namespace registry = extension_registry;
  std::vector<registry::Listing> listings;
  try {
    listings = registry::List();
  } catch (const std::exception& error) {
    catalog.problems.push_back(std::string("extension registry: ") +
                               error.what());
    return;
  }
  std::vector<registry::Release> releases;
  for (auto& listing : listings) {
    if (std::ranges::find(local, listing.name) != local.end())
      continue;
    if (listing.release)
      releases.push_back(std::move(*listing.release));
  }
  std::vector<std::future<registry::Metadata>> fetched;
  for (const auto& release : releases)
    fetched.push_back(std::async(std::launch::async, [&cache, &release] {
      return registry::FetchMetadata(release, cache);
    }));
  for (std::size_t i = 0; i < releases.size(); ++i) {
    const auto& release = releases[i];
    try {
      const auto metadata = fetched[i].get();
      const auto* models = metadata.manifest.find("models");
      const auto* locked = metadata.lock.find("models");
      for (auto& model : Parse(models ? *models : json::Value::array(),
                               locked ? *locked : json::Value::object(),
                               release.name, release.version)) {
        if (const auto* other = catalog.Find(model.id)) {
          catalog.problems.push_back(release.name + ": model " + model.id +
                                     " is already provided by " +
                                     other->extension);
          continue;
        }
        model.extension_status = "not installed";
        catalog.models.push_back(std::move(model));
      }
      // Extensions without model declarations only name the weights they
      // recognise, often in several spellings: list each name once.
      const auto* providers = metadata.manifest.find("providers");
      if (providers == nullptr || !providers->is_array())
        continue;
      const auto description =
          std::ranges::find(listings, release.name, &registry::Listing::name)
              ->description;
      for (const auto& provider : providers->items()) {
        for (const auto& id : Strings(provider, "model_ids")) {
          if (std::ranges::any_of(catalog.models, [&](const Model& model) {
                return Lower(model.id) == Lower(id);
              }))
            continue;
          Model model;
          model.id = id;
          model.provider = provider.member_str("id");
          model.description = description;
          model.extension = release.name;
          model.extension_version = release.version;
          model.extension_status = "not installed";
          catalog.models.push_back(std::move(model));
        }
      }
    } catch (const std::exception& error) {
      catalog.problems.push_back(release.name + ": " + error.what());
    }
  }
}
}  // namespace

Catalog Load(bool include_registry) {
  Catalog catalog;
  std::vector<extension_store::Installed> installed;
  fs::path store;
  try {
    installed = extension_store::ReadStore(store);
  } catch (const std::exception& error) {
    catalog.problems.push_back(std::string("installed extensions: ") +
                               error.what());
  }
  // Installed extensions first: they replace built-ins of the same name.
  for (const auto& extension : installed) {
    try {
      const auto source =
          extension_store::SourceDirectory(store, extension.name);
      const auto manifest = extension_store::Manifest(source);
      const auto* models = manifest.find("models");
      if (models == nullptr)
        continue;
      const auto lock_path = source / "models.lock.json";
      const auto lock = fs::exists(lock_path) ? json::parse(ReadText(lock_path))
                                              : json::Value::object();
      const auto* locked = lock.find("models");
      Add(catalog, *models, locked ? *locked : json::Value::object(),
          extension.name, extension.version, "installed");
    } catch (const std::exception& error) {
      catalog.problems.push_back(extension.name + ": " + error.what());
    }
  }
  const auto builtin = json::parse(BuiltinModelCatalog());
  for (const auto& entry : builtin.items()) {
    const auto name = entry.member_str("name");
    if (std::ranges::any_of(installed, [&](const auto& extension) {
          return extension.name == name;
        }))
      continue;
    const auto* models = entry.find("models");
    const auto* lock = entry.find("lock");
    const auto* locked =
        lock != nullptr && lock->is_object() ? lock->find("models") : nullptr;
    Add(catalog, models ? *models : json::Value::array(),
        locked ? *locked : json::Value::object(), name,
        entry.member_str("version"));
  }
  if (include_registry) {
    std::vector<std::string> local;
    for (const auto& extension : installed)
      local.push_back(extension.name);
    for (const auto& entry : builtin.items())
      local.push_back(entry.member_str("name"));
    AddRegistry(catalog, local,
                store.empty() ? fs::path() : store / ".registry-metadata");
  }
  std::ranges::sort(catalog.models, {}, &Model::id);
  return catalog;
}

bool SafeRelativePath(std::string_view path) {
  if (path.empty() || path.front() == '/' || path.back() == '/' ||
      path.find('\\') != std::string_view::npos ||
      path.find(':') != std::string_view::npos ||
      path.find('\0') != std::string_view::npos)
    return false;
  std::size_t start = 0;
  while (start <= path.size()) {
    const auto end = std::min(path.find('/', start), path.size());
    const auto segment = path.substr(start, end - start);
    if (segment.empty() || segment == "." || segment == "..")
      return false;
    start = end + 1;
  }
  return true;
}

std::string_view InstallName(Install install) {
  switch (install) {
    case Install::kRequired:
      return "required";
    case Install::kDefault:
      return "default";
    case Install::kOptional:
      return "optional";
  }
  return "optional";
}

}  // namespace gufo::cli::model_reference::model_catalog

// ---- source.cpp
namespace gufo::cli::model_reference::model_source {
namespace {
namespace fs = std::filesystem;
namespace catalog = model_catalog;
namespace download = model_download;

// The built-in extensions' sources, registered once per process.
const ext::Registry& Registry() {
  static const ext::Registry registry = [] {
    ext::Registry built;
    ext::RegisterBuiltExtensions(built);
    return built;
  }();
  return registry;
}

const ext::ModelSource* Find(std::string_view reference) {
  static const std::regex pattern(
      "^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$");
  if (!std::regex_match(reference.begin(), reference.end(), pattern))
    return nullptr;
  (void)Registry();
  return ext::FindModelSource(reference.substr(0, reference.find('/')));
}

std::string Hex(std::span<const unsigned char> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string text;
  for (const auto byte : bytes) {
    text += kHex[byte >> 4];
    text += kHex[byte & 15];
  }
  return text;
}

// The Git object ID of a file's content, as the Hub reports a non-LFS file.
std::string GitBlobId(std::string_view content) {
  const auto header =
      "blob " + std::to_string(content.size()) + std::string(1, '\0');
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int size = 0;
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(
      EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!context || EVP_DigestInit_ex(context.get(), EVP_sha1(), nullptr) != 1 ||
      EVP_DigestUpdate(context.get(), header.data(), header.size()) != 1 ||
      EVP_DigestUpdate(context.get(), content.data(), content.size()) != 1 ||
      EVP_DigestFinal_ex(context.get(), digest.data(), &size) != 1)
    throw std::runtime_error("cannot hash a downloaded file");
  return Hex(std::span(digest.data(), size));
}

bool Match(std::string_view pattern, std::string_view text) {
  if (pattern.empty())
    return text.empty();
  if (pattern.front() == '*') {
    for (std::size_t skip = 0; skip <= text.size(); ++skip) {
      if (skip > 0 && text[skip - 1] == '/')
        return false;
      if (Match(pattern.substr(1), text.substr(skip)))
        return true;
    }
    return false;
  }
  return !text.empty() && pattern.front() == text.front() &&
         Match(pattern.substr(1), text.substr(1));
}

// The component's files at its revision, with their sizes and SHA-256. Small
// files that are not in LFS are downloaded into the store's blobs here.
std::vector<catalog::File> Files(const ext::ModelSourceComponent& component,
                                 const fs::path& store) {
  const auto endpoint = download::Endpoint();
  const auto tree = json::parse(
      download::Get(endpoint + "/api/models/" + component.repo + "/tree/" +
                    component.revision + "?recursive=true"));
  if (!tree.is_array())
    throw std::runtime_error("cannot list " + component.repo);
  std::vector<catalog::File> files;
  for (const auto& entry : tree.items()) {
    if (entry.member_str("type") != "file")
      continue;
    const auto path = entry.member_str("path");
    const bool wanted =
        component.include.empty()
            ? std::ranges::none_of(
                  component.exclude,
                  [&](const auto& pattern) { return Matches(pattern, path); })
            : std::ranges::find(component.include, path) !=
                  component.include.end();
    if (!wanted)
      continue;
    if (!catalog::SafeRelativePath(path))
      throw std::runtime_error(component.repo + " has an invalid path " + path);
    const auto size = static_cast<std::uint64_t>(entry.member_double("size"));
    if (const auto* lfs = entry.find("lfs"); lfs && lfs->is_object()) {
      const auto sha256 = lfs->member_str("oid");
      if (sha256.size() != 64)
        throw std::runtime_error(component.repo + ": no SHA-256 for " + path);
      files.push_back({path, size, sha256});
      continue;
    }
    const auto content =
        download::Get(endpoint + "/" + component.repo + "/resolve/" +
                          component.revision + "/" + download::EscapePath(path),
                      size);
    if (content.size() != size || GitBlobId(content) != entry.member_str("oid"))
      throw std::runtime_error(component.repo + ": " + path +
                               " does not match its Git object ID");
    const auto sha256 = crypto::Sha256Hex(std::span(
        reinterpret_cast<const std::uint8_t*>(content.data()), content.size()));
    const auto blob = model_store::BlobPath(store, sha256);
    std::error_code ec;
    if (!fs::is_regular_file(blob, ec)) {
      fs::create_directories(blob.parent_path());
      auto temporary = blob;
      temporary += ".tmp";
      {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output.write(content.data(),
                     static_cast<std::streamsize>(content.size()));
        if (!output)
          throw std::runtime_error("cannot write " + temporary.string());
      }
      fs::rename(temporary, blob);
    }
    files.push_back({path, size, sha256});
  }
  if (!component.include.empty() && files.size() != component.include.size())
    throw std::runtime_error(component.repo + "@" +
                             component.revision.substr(0, 8) +
                             " lacks files the package names");
  if (files.empty())
    throw std::runtime_error(component.repo + " has no files to install");
  return files;
}

}  // namespace

bool HasSource(std::string_view reference) {
  return Find(reference) != nullptr;
}

std::vector<Source> Sources() {
  const auto& registry = Registry();
  std::vector<Source> sources;
  for (const auto& source : ext::ModelSources()) {
    Source entry{source.owner, {}};
    for (const auto& provider : registry.Providers()) {
      if (provider.id == source.provider)
        entry.extension = provider.extension;
    }
    sources.push_back(std::move(entry));
  }
  std::ranges::sort(sources, {}, &Source::owner);
  return sources;
}

bool Matches(std::string_view pattern, std::string_view path) {
  const auto slash = path.rfind('/');
  return Match(pattern, path) || (slash != std::string_view::npos &&
                                  Match(pattern, path.substr(slash + 1)));
}

catalog::Model Resolve(std::string_view reference, const fs::path& store) {
  const auto* source = Find(reference);
  if (source == nullptr || !source->resolve)
    throw std::runtime_error("no extension resolves " + std::string(reference));
  const auto endpoint = download::Endpoint();
  const ext::ModelSourceHub hub{
      .api =
          [&](std::string_view path) {
            return download::Get(endpoint + "/api/" + std::string(path));
          },
      .file =
          [&](std::string_view repo, std::string_view revision,
              std::string_view path) {
            return download::Get(endpoint + "/" + std::string(repo) +
                                 "/resolve/" + std::string(revision) + "/" +
                                 download::EscapePath(path));
          },
  };
  const auto resolved = source->resolve(reference, hub);
  static const std::regex id_pattern("^[a-z0-9][a-z0-9._-]*$");
  static const std::regex revision_pattern("^[0-9a-f]{40}$");
  if (!std::regex_match(resolved.id, id_pattern))
    throw std::runtime_error(std::string(reference) +
                             " resolved to an invalid ID '" + resolved.id +
                             "'");
  catalog::Model model;
  model.id = resolved.id;
  model.provider = source->provider;
  model.license = resolved.license;
  model.description = resolved.description;
  for (const auto& provider : Registry().Providers()) {
    if (provider.id == source->provider)
      model.extension = provider.extension;
  }
  for (const auto& extension : Registry().Extensions()) {
    if (extension.name == model.extension)
      model.extension_version = extension.version;
  }
  model.extension_status = "built-in";
  std::size_t primary = 0;
  for (const auto& component : resolved.components) {
    if (!std::regex_match(component.revision, revision_pattern) ||
        component.repo.find('/') == std::string::npos ||
        (component.entry != "." && !catalog::SafeRelativePath(component.entry)))
      throw std::runtime_error(std::string(reference) + ": invalid component " +
                               component.role);
    primary += component.option == "--model" ? 1 : 0;
    model.components.push_back({.role = component.role,
                                .option = component.option,
                                .install = catalog::Install::kRequired,
                                .repo = component.repo,
                                .revision = component.revision,
                                .entry = component.entry,
                                .files = Files(component, store)});
  }
  if (primary != 1)
    throw std::runtime_error(std::string(reference) +
                             " must resolve to exactly one --model component");
  return model;
}

}  // namespace gufo::cli::model_reference::model_source

// ---- store.cpp
namespace gufo::cli::model_reference::model_store {
namespace {
namespace fs = std::filesystem;

std::string ReadText(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}

// Links `target` to `blob`; where the file system has no hard link between
// them, a reflink shares the data, and only then is it copied.
void Link(const fs::path& blob, const fs::path& target) {
  fs::create_directories(target.parent_path());
  std::error_code ec;
  fs::create_hard_link(blob, target, ec);
  if (!ec)
    return;
  fs::remove(target, ec);
  if (!platform::CloneFile(blob, target, ec))
    fs::copy_file(blob, target, fs::copy_options::overwrite_existing);
}
}  // namespace

const Component* Installed::Find(std::string_view role) const {
  for (const auto& component : components) {
    if (component.role == role)
      return &component;
  }
  return nullptr;
}

fs::path StoreDirectory() {
  if (const char* override_dir = std::getenv("GUFO_MODELS_DIR");
      override_dir != nullptr && *override_dir != '\0')
    return override_dir;
  const auto data = platform::UserDataDirectory();
  if (data.empty())
    throw std::runtime_error(
        "cannot determine the user data directory; set GUFO_MODELS_DIR");
  return data / "gufo" / "models";
}

std::vector<Installed> Read(const fs::path& store) {
  const auto path = store / "installed.json";
  std::vector<Installed> installed;
  if (!fs::exists(path))
    return installed;
  const auto state = json::parse(ReadText(path));
  if (state.member_size("schema") != 1)
    throw std::runtime_error(path.string() + ": unsupported schema");
  const auto* models = state.find("models");
  if (models == nullptr || !models->is_array())
    return installed;
  for (const auto& entry : models->items()) {
    Installed model;
    model.id = entry.member_str("id");
    model.extension = entry.member_str("extension");
    model.extension_version = entry.member_str("extension_version");
    model.source = entry.member_str("source");
    if (!model_catalog::SafeRelativePath(model.id))
      throw std::runtime_error(path.string() + ": invalid model id");
    if (const auto* components = entry.find("components");
        components && components->is_array()) {
      for (const auto& item : components->items()) {
        Component component;
        component.role = item.member_str("role");
        component.option = item.member_str("option");
        component.repo = item.member_str("repo");
        component.revision = item.member_str("revision");
        component.entry = item.member_str("entry");
        if (const auto* files = item.find("files");
            files && files->is_array()) {
          for (const auto& file : files->items()) {
            component.files.push_back(
                {file.member_str("path"),
                 static_cast<std::uint64_t>(file.member_double("size")),
                 file.member_str("sha256")});
          }
        }
        model.components.push_back(std::move(component));
      }
    }
    installed.push_back(std::move(model));
  }
  return installed;
}

void Write(const fs::path& store, const std::vector<Installed>& installed) {
  auto models = json::Value::array();
  for (const auto& model : installed) {
    auto entry = json::Value::object();
    entry["id"] = model.id;
    entry["extension"] = model.extension;
    entry["extension_version"] = model.extension_version;
    if (!model.source.empty())
      entry["source"] = model.source;
    auto components = json::Value::array();
    for (const auto& component : model.components) {
      auto item = json::Value::object();
      item["role"] = component.role;
      item["option"] = component.option;
      item["repo"] = component.repo;
      item["revision"] = component.revision;
      item["entry"] = component.entry;
      auto files = json::Value::array();
      for (const auto& file : component.files) {
        auto record = json::Value::object();
        record["path"] = file.path;
        record["size"] = file.size;
        record["sha256"] = file.sha256;
        files.push_back(std::move(record));
      }
      item["files"] = std::move(files);
      components.push_back(std::move(item));
    }
    entry["components"] = std::move(components);
    models.push_back(std::move(entry));
  }
  auto state = json::Value::object();
  state["schema"] = 1;
  state["models"] = std::move(models);
  fs::create_directories(store);
  const auto temporary = store / "installed.json.tmp";
  {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    output << state.dump() << "\n";
    if (!output)
      throw std::runtime_error("cannot write " + temporary.string());
  }
  fs::rename(temporary, store / "installed.json");
}

fs::path BlobPath(const fs::path& store, std::string_view sha256) {
  return store / "blobs" / std::string(sha256);
}

fs::path ModelDirectory(const fs::path& store, std::string_view id) {
  return store / std::string(id);
}

fs::path EntryPath(const fs::path& store, const Installed& model,
                   const Component& component) {
  const auto directory = ModelDirectory(store, model.id);
  if (component.entry == ".")
    return directory;
  // Lock paths use '/'; give commands the platform's separator.
  return (directory / fs::path(component.entry)).make_preferred();
}

void Materialize(const fs::path& store, const Installed& model) {
  const auto directory = ModelDirectory(store, model.id);
  auto staging = directory;
  staging += ".staging";
  fs::remove_all(staging);
  for (const auto& component : model.components) {
    for (const auto& file : component.files) {
      const auto target = staging / fs::path(file.path);
      if (!fs::exists(target))
        Link(BlobPath(store, file.sha256), target);
    }
  }
  // Running gufo processes keep the files they opened: replacing the
  // directory never truncates a blob.
  fs::remove_all(directory);
  fs::rename(staging, directory);
}

void CollectGarbage(const fs::path& store,
                    const std::vector<Installed>& installed) {
  std::set<std::string> referenced;
  for (const auto& model : installed) {
    for (const auto& component : model.components) {
      for (const auto& file : component.files)
        referenced.insert(file.sha256);
    }
  }
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(store / "blobs", ec)) {
    if (!referenced.contains(entry.path().filename().string()))
      fs::remove(entry.path(), ec);
  }
}

}  // namespace gufo::cli::model_reference::model_store

// ---- model.cpp
namespace gufo::cli::model_reference {
namespace {
namespace fs = std::filesystem;
namespace catalog = model_catalog;
namespace store = model_store;
namespace download = model_download;

constexpr std::string_view kUsage =
    "Usage: gufo model <COMMAND> [OPTIONS]\n\n"
    "Download and manage the model weights that extensions offer. Each\n"
    "extension pins its files by revision, size and SHA-256.\n\n"
    "Commands:\n"
    "  list [--json]        List every model, the extension that offers it\n"
    "                       and what is installed\n"
    "      --registry         Also list the models of reviewed registry\n"
    "                         extensions that are not installed\n"
    "  install <ID>         Download a model\n"
    "  install <OWNER>/<NAME>\n"
    "                       Download a model by its Hugging Face repository,\n"
    "                         e.g. loom-fun/<NAME> for any Loom package\n"
    "      --component ROLE   Install this optional component as well;\n"
    "                         repeat for several. Without it, the default\n"
    "                         components are installed\n"
    "  update [ID...]       Move installed models to the files their\n"
    "                       extension pins now\n"
    "  remove <ID>          Remove a model and the files no other model uses\n"
    "  verify [ID...]       Check installed files against their SHA-256\n\n"
    "Options for install and update:\n"
    "      --connections N  Parallel connections (default 16)\n\n"
    "A model installed by repository goes by that repository everywhere.\n"
    "Pass an installed model's ID or repository to --model to use it.\n"
    "Models live in\n"
    "$GUFO_MODELS_DIR, else $XDG_DATA_HOME/gufo/models. HF_TOKEN, or the\n"
    "token `hf auth login` saved, is sent to Hugging Face for gated models\n"
    "and higher rate limits; HF_ENDPOINT selects a mirror. Files already in\n"
    "the Hugging Face cache are reused.\n";

std::string Bytes(std::uint64_t bytes) {
  const double value = static_cast<double>(bytes);
  char text[32];
  if (value >= 1e9)
    std::snprintf(text, sizeof text, "%.1f GB", value / 1e9);
  else
    std::snprintf(text, sizeof text, "%.0f MB", value / 1e6);
  return text;
}

std::uint64_t Size(const std::vector<const catalog::Component*>& components) {
  std::uint64_t total = 0;
  for (const auto* component : components) {
    for (const auto& file : component->files)
      total += file.size;
  }
  return total;
}

std::vector<const catalog::Component*> Defaults(const catalog::Model& model) {
  std::vector<const catalog::Component*> selected;
  for (const auto& component : model.components) {
    if (component.install != catalog::Install::kOptional)
      selected.push_back(&component);
  }
  return selected;
}

// Hugging Face repository names ignore case.
bool SameRepository(std::string_view a, std::string_view b) {
  return a.size() == b.size() &&
         std::ranges::equal(a, b, [](unsigned char x, unsigned char y) {
           return std::tolower(x) == std::tolower(y);
         });
}

// What users type for an installed model: the repository it was resolved
// from (`loom-fun/<name>`), else its ID.
const std::string& Name(const store::Installed& model) {
  return model.source.empty() ? model.id : model.source;
}

// The installed model `name` (an ID, or the repository it came from) names.
template<class Models>
auto* FindInstalled(Models& installed, std::string_view name) {
  const auto found = std::ranges::find_if(installed, [&](const auto& model) {
    return model.id == name ||
           (!model.source.empty() && SameRepository(model.source, name));
  });
  return found == installed.end() ? nullptr : &*found;
}

// The store IDs of `names`; throws for one that is not installed.
std::vector<std::string> InstalledIds(
    const std::vector<store::Installed>& installed,
    const std::vector<std::string>& names) {
  std::vector<std::string> ids;
  for (const auto& name : names) {
    const auto* model = FindInstalled(installed, name);
    if (model == nullptr)
      throw std::runtime_error("model " + name + " is not installed");
    ids.push_back(model->id);
  }
  return ids;
}

std::string Roles(const catalog::Model& model) {
  std::string roles;
  for (const auto& component : model.components)
    roles += (roles.empty() ? "" : ", ") + component.role + " (" +
             std::string(catalog::InstallName(component.install)) + ")";
  return roles;
}

const catalog::Model& Require(const catalog::Catalog& models,
                              std::string_view id) {
  if (const auto* model = models.Find(id))
    return *model;
  std::string message = "no extension offers a model '" + std::string(id) +
                        "'; see gufo model list";
  for (const auto& problem : models.problems)
    message += "\n  " + problem;
  throw std::runtime_error(message);
}

// True when the installed files are exactly the ones the extension pins.
bool Current(const store::Installed& installed, const catalog::Model& model) {
  for (const auto& component : installed.components) {
    const auto* pinned = model.Find(component.role);
    if (pinned == nullptr || pinned->entry != component.entry ||
        pinned->option != component.option ||
        pinned->files.size() != component.files.size())
      return false;
    for (std::size_t i = 0; i < pinned->files.size(); ++i) {
      if (pinned->files[i].path != component.files[i].path ||
          pinned->files[i].sha256 != component.files[i].sha256)
        return false;
    }
  }
  const auto primary = model.Primary().role;
  return std::ranges::any_of(installed.components,
                             [&](const auto& c) { return c.role == primary; });
}

// Downloads `components` of `model` and records them; the store is locked.
void Apply(const fs::path& directory, const catalog::Model& model,
           const std::vector<const catalog::Component*>& components,
           std::vector<store::Installed>& installed,
           const download::Options& options, const std::string& source = {}) {
  std::vector<download::Item> items;
  for (const auto* component : components) {
    for (const auto& file : component->files) {
      if (std::ranges::none_of(items, [&](const auto& item) {
            return item.sha256 == file.sha256;
          }))
        items.push_back({component->repo, component->revision, file.path,
                         file.size, file.sha256});
    }
  }
  download::Fetch(items, directory, options);
  store::Installed record;
  record.id = model.id;
  record.extension = model.extension;
  record.extension_version = model.extension_version;
  record.source = source;
  for (const auto* component : components)
    record.components.push_back({component->role, component->option,
                                 component->repo, component->revision,
                                 component->entry, component->files});
  store::Materialize(directory, record);
  std::erase_if(installed, [&](const auto& m) { return m.id == model.id; });
  installed.push_back(std::move(record));
  std::ranges::sort(installed, {}, &store::Installed::id);
  store::Write(directory, installed);
  store::CollectGarbage(directory, installed);
}

void PrintUsage(const fs::path& directory, const store::Installed& model) {
  std::cout << "Use it with --model " << Name(model) << "\n";
  // A resolved model's runner finds its other files in the model directory.
  if (!model.source.empty())
    return;
  for (const auto& component : model.components) {
    if (component.option != "--model")
      std::cout << "  " << component.option << " "
                << store::EntryPath(directory, model, component).string()
                << "\n";
  }
}

platform::FileLock LockStore(const fs::path& directory) {
  fs::create_directories(directory);
  return platform::FileLock::Acquire((directory / ".lock").string());
}

// Installs the model a source resolves `reference` to.
int InstallResolved(const std::string& reference,
                    const std::vector<std::string>& roles,
                    const download::Options& options) {
  if (!roles.empty())
    throw std::runtime_error(
        "--component applies to declared models; a resolved model installs "
        "every component");
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  auto installed = store::Read(directory);
  std::cout << "Resolving " << reference << "\n" << std::flush;
  const auto model = model_source::Resolve(reference, directory);
  if (const auto* existing = FindInstalled(installed, model.id);
      existing != nullptr && !SameRepository(existing->source, reference))
    throw std::runtime_error("model " + model.id +
                             " is already installed from another source; "
                             "remove it first");
  std::vector<const catalog::Component*> selected;
  for (const auto& component : model.components)
    selected.push_back(&component);
  std::cout << "Installing " << reference << " (" << model.extension << " "
            << model.extension_version
            << (model.license.empty() ? "" : ", license " + model.license)
            << "): ";
  for (std::size_t i = 0; i < selected.size(); ++i)
    std::cout << (i == 0 ? "" : ", ") << selected[i]->role << " "
              << selected[i]->repo << "@" << selected[i]->revision.substr(0, 8);
  std::cout << " (" << Bytes(Size(selected)) << ")\n" << std::flush;
  Apply(directory, model, selected, installed, options, reference);
  std::cout << "Installed " << reference << " in "
            << store::ModelDirectory(directory, model.id).string() << "\n";
  PrintUsage(directory, *FindInstalled(installed, model.id));
  return 0;
}

int Install(const std::string& id, const std::vector<std::string>& roles,
            const download::Options& options) {
  const auto models = catalog::Load();
  if (models.Find(id) == nullptr && model_source::HasSource(id))
    return InstallResolved(id, roles, options);
  const auto& model = Require(models, id);
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  auto installed = store::Read(directory);
  std::vector<const catalog::Component*> selected;
  for (const auto& component : model.components) {
    const bool asked = std::ranges::find(roles, component.role) != roles.end();
    const auto* existing = FindInstalled(installed, id);
    const bool kept = existing != nullptr && existing->Find(component.role);
    if (component.install == catalog::Install::kRequired || asked || kept ||
        (roles.empty() && component.install == catalog::Install::kDefault))
      selected.push_back(&component);
  }
  for (const auto& role : roles) {
    if (model.Find(role) == nullptr)
      throw std::runtime_error(id + " has no component " + role + "; it has " +
                               Roles(model));
  }
  std::cout << "Installing " << model.id << " from " << model.extension << " "
            << model.extension_version
            << (model.license.empty() ? "" : ", license " + model.license)
            << ": ";
  for (std::size_t i = 0; i < selected.size(); ++i)
    std::cout << (i == 0 ? "" : ", ") << selected[i]->role;
  std::cout << " (" << Bytes(Size(selected)) << ")\n" << std::flush;
  Apply(directory, model, selected, installed, options);
  std::cout << "Installed " << model.id << " in "
            << store::ModelDirectory(directory, model.id).string() << "\n";
  PrintUsage(directory, *FindInstalled(installed, id));
  return 0;
}

int Update(const std::vector<std::string>& names,
           const download::Options& options) {
  const auto models = catalog::Load();
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  auto installed = store::Read(directory);
  const auto ids = InstalledIds(installed, names);
  int status = 0;
  const auto snapshot = installed;
  for (const auto& current : snapshot) {
    if (!ids.empty() && std::ranges::find(ids, current.id) == ids.end())
      continue;
    if (!current.source.empty()) {
      // Like a declared model no extension offers any more, a repository that
      // cannot be resolved keeps its files while the others update.
      catalog::Model resolved;
      try {
        resolved = model_source::Resolve(current.source, directory);
      } catch (const std::exception& error) {
        std::cerr << current.source << ": " << error.what()
                  << "; keeping the installed files\n";
        status = 1;
        continue;
      }
      if (Current(current, resolved)) {
        std::cout << current.source << " is up to date\n";
        continue;
      }
      // The repository's card may now name another ID; it must not take over
      // a model installed from elsewhere.
      if (const auto* existing = FindInstalled(installed, resolved.id);
          resolved.id != current.id && existing != nullptr) {
        std::cerr << current.source << " now resolves to " << resolved.id
                  << ", which is already installed; keeping the installed "
                     "files\n";
        status = 1;
        continue;
      }
      std::vector<const catalog::Component*> selected;
      for (const auto& component : resolved.components)
        selected.push_back(&component);
      std::cout << "Updating " << current.source << "\n" << std::flush;
      Apply(directory, resolved, selected, installed, options, current.source);
      if (resolved.id != current.id) {
        // Apply recorded the new ID; the old record would shadow it.
        std::erase_if(installed,
                      [&](const auto& m) { return m.id == current.id; });
        store::Write(directory, installed);
        fs::remove_all(store::ModelDirectory(directory, current.id));
        store::CollectGarbage(directory, installed);
      }
      std::cout << "Updated " << current.source << "\n";
      continue;
    }
    const auto* model = models.Find(current.id);
    if (model == nullptr) {
      std::cerr << current.id << ": no loaded extension offers it any more ("
                << current.extension << " " << current.extension_version
                << "); keeping the installed files\n";
      status = 1;
      continue;
    }
    if (Current(current, *model)) {
      std::cout << current.id << " is up to date\n";
      continue;
    }
    std::vector<const catalog::Component*> selected;
    for (const auto& component : model->components) {
      if (component.install == catalog::Install::kRequired ||
          current.Find(component.role) != nullptr)
        selected.push_back(&component);
    }
    std::cout << "Updating " << current.id << " to " << model->extension << " "
              << model->extension_version << "\n"
              << std::flush;
    Apply(directory, *model, selected, installed, options);
    std::cout << "Updated " << current.id << "\n";
  }
  return status;
}

int Remove(const std::string& name) {
  const auto directory = store::StoreDirectory();
  const auto lock = LockStore(directory);
  auto installed = store::Read(directory);
  const auto* named = FindInstalled(installed, name);
  const std::string id = named != nullptr ? named->id : name;
  // Partial downloads of this model go too.
  std::size_t partials = 0;
  const auto models = catalog::Load();
  if (const auto* model = models.Find(id)) {
    std::error_code ec;
    for (const auto& component : model->components) {
      for (const auto& file : component.files) {
        for (const auto* suffix : {".part", ".progress"})
          partials +=
              fs::remove(directory / "downloads" / (file.sha256 + suffix), ec)
                  ? 1
                  : 0;
      }
    }
  }
  if (std::erase_if(installed, [&](const auto& m) { return m.id == id; }) ==
      0) {
    if (partials == 0)
      throw std::runtime_error("model " + id + " is not installed");
    std::cout << "Removed the partial download of " << id << "\n";
    return 0;
  }
  store::Write(directory, installed);
  fs::remove_all(store::ModelDirectory(directory, id));
  store::CollectGarbage(directory, installed);
  std::cout << "Removed " << name
            << ". Running gufo processes keep its files until they exit.\n";
  return 0;
}

int Verify(const std::vector<std::string>& names) {
  const auto directory = store::StoreDirectory();
  auto installed = store::Read(directory);
  const auto ids = InstalledIds(installed, names);
  int status = 0;
  for (const auto& model : installed) {
    if (!ids.empty() && std::ranges::find(ids, model.id) == ids.end())
      continue;
    std::size_t bad = 0;
    for (const auto& component : model.components) {
      for (const auto& file : component.files) {
        const auto path =
            store::ModelDirectory(directory, model.id) / fs::path(file.path);
        std::error_code ec;
        std::string problem;
        if (!fs::is_regular_file(path, ec))
          problem = "missing";
        else if (fs::file_size(path, ec) != file.size)
          problem = "wrong size";
        else if (crypto::Sha256FileHex(path) != file.sha256)
          problem = "SHA-256 mismatch";
        if (!problem.empty()) {
          std::cout << Name(model) << ": " << file.path << ": " << problem
                    << "\n";
          // Install trusts the blobs it finds: drop the damaged one.
          fs::remove(store::BlobPath(directory, file.sha256), ec);
          ++bad;
        }
      }
    }
    if (bad == 0)
      std::cout << Name(model) << ": ok\n";
    else
      status = 1;
  }
  if (status != 0)
    std::cout << "Run gufo model install <ID> again to repair a model.\n";
  return status;
}

int List(bool json_mode, bool registry) {
  const auto models = catalog::Load(registry);
  const auto directory = store::StoreDirectory();
  const auto installed = store::Read(directory);
  struct Row {
    std::string id;
    std::string extension;
    std::string description;
    std::uint64_t size = 0;
    std::string status;
    const catalog::Model* model = nullptr;
    const store::Installed* installed = nullptr;
  };
  std::vector<Row> rows;
  for (const auto& model : models.models) {
    Row row{model.id,          model.extension,
            model.description, Size(Defaults(model)),
            "available",       &model};
    if (model.extension_status == "not installed")
      row.status = "extension not installed";
    const auto found =
        std::ranges::find(installed, model.id, &store::Installed::id);
    if (found != installed.end()) {
      row.installed = &*found;
      row.status = model.components.empty() || Current(*found, model)
                       ? "installed"
                       : "update available";
    }
    rows.push_back(std::move(row));
  }
  for (const auto& model : installed) {
    if (models.Find(model.id) != nullptr)
      continue;
    if (!model.source.empty())
      rows.push_back(
          {model.source, model.extension, "", 0, "installed", nullptr, &model});
    else
      rows.push_back({model.id, model.extension, "", 0,
                      "installed, no loaded extension offers it", nullptr,
                      &model});
  }
  std::ranges::sort(rows, {}, &Row::id);

  if (json_mode) {
    auto report = json::Value::object();
    report["store"] = directory.string();
    auto problems = json::Value::array();
    for (const auto& problem : models.problems)
      problems.push_back(problem);
    report["problems"] = std::move(problems);
    auto entries = json::Value::array();
    for (const auto& row : rows) {
      auto entry = json::Value::object();
      entry["id"] = row.id;
      entry["extension"] = row.extension;
      entry["description"] = row.description;
      entry["status"] = row.status;
      entry["downloadable"] =
          row.model != nullptr && !row.model->components.empty();
      entry["extensionStatus"] =
          row.model != nullptr ? row.model->extension_status : "not installed";
      if (row.model != nullptr) {
        entry["extensionVersion"] = row.model->extension_version;
        entry["provider"] = row.model->provider;
        entry["license"] = row.model->license;
        entry["defaultBytes"] = row.size;
        auto components = json::Value::array();
        for (const auto& component : row.model->components) {
          auto item = json::Value::object();
          item["role"] = component.role;
          item["option"] = component.option;
          item["install"] =
              std::string(catalog::InstallName(component.install));
          item["source"] = component.repo + "@" + component.revision;
          item["bytes"] = Size({&component});
          item["installed"] = row.installed != nullptr &&
                              row.installed->Find(component.role) != nullptr;
          components.push_back(std::move(item));
        }
        entry["components"] = std::move(components);
      }
      if (row.installed != nullptr) {
        for (const auto& component : row.installed->components) {
          if (component.option == "--model")
            entry["path"] =
                store::EntryPath(directory, *row.installed, component).string();
        }
      }
      entries.push_back(std::move(entry));
    }
    report["models"] = std::move(entries);
    auto sources = json::Value::array();
    for (const auto& source : model_source::Sources()) {
      auto entry = json::Value::object();
      entry["owner"] = source.owner;
      entry["extension"] = source.extension;
      sources.push_back(std::move(entry));
    }
    report["sources"] = std::move(sources);
    std::cout << report.dump() << "\n";
    return 0;
  }
  for (const auto& problem : models.problems)
    std::cerr << "Warning: " << problem << "\n";
  std::cout << "Models (installed in " << directory.string() << "):\n";
  for (auto& row : rows) {
    if (row.installed != nullptr && row.model != nullptr) {
      std::string roles;
      for (const auto& component : row.installed->components)
        roles += (roles.empty() ? "" : ", ") + component.role;
      row.status += " (" + roles + ")";
    }
  }
  std::size_t id_width = 2;
  std::size_t extension_width = 9;
  std::size_t status_width = 6;
  for (const auto& row : rows) {
    id_width = std::max(id_width, row.id.size());
    extension_width = std::max(extension_width, row.extension.size());
    status_width = std::max(status_width, row.status.size());
  }
  const auto pad = [](const std::string& text, std::size_t width) {
    return text + std::string(width - std::min(width, text.size()) + 2, ' ');
  };
  std::cout << "  " << pad("ID", id_width) << pad("EXTENSION", extension_width)
            << pad("SIZE", 8) << pad("STATUS", status_width) << "DESCRIPTION\n";
  for (const auto& row : rows) {
    std::cout << "  " << pad(row.id, id_width)
              << pad(row.extension, extension_width)
              << pad(row.size > 0 ? Bytes(row.size) : "", 8)
              << pad(row.status, status_width) << row.description << "\n";
  }
  if (std::ranges::any_of(rows, [](const Row& row) {
        return row.model != nullptr &&
               row.model->extension_status == "not installed";
      }))
    std::cout << "\nInstall an extension with gufo extension install "
                 "<extension>. Models\nwithout a size pin no download; pass "
                 "their weights to --model.\n";
  for (const auto& source : model_source::Sources())
    std::cout << "\nAny " << source.extension << " model installs by its "
              << "repository: gufo model install " << source.owner
              << "/<NAME>\n(https://huggingface.co/" << source.owner << ")\n";
  return 0;
}

std::size_t ParseConnections(std::string_view text) {
  std::size_t value = 0;
  for (const char c : text) {
    if (c < '0' || c > '9' || value > 1000)
      throw std::runtime_error("--connections takes a number from 1 to 64");
    value = value * 10 + static_cast<std::size_t>(c - '0');
  }
  if (value < 1 || value > 64)
    throw std::runtime_error("--connections takes a number from 1 to 64");
  return value;
}
}  // namespace

int RunModel(std::span<const char* const> args) {
  if (args.empty() || std::string_view(args[0]) == "--help" ||
      std::string_view(args[0]) == "-h") {
    std::cout << kUsage;
    return args.empty() ? 2 : 0;
  }
  const std::string_view command = args[0];
  const auto rest = args.subspan(1);
  try {
    download::Options options;
    std::vector<std::string> positional;
    std::vector<std::string> roles;
    bool json_mode = false;
    bool registry = false;
    for (std::size_t i = 0; i < rest.size(); ++i) {
      const std::string_view arg = rest[i];
      const bool has_value = i + 1 < rest.size();
      if (arg == "--json" && command == "list")
        json_mode = true;
      else if (arg == "--registry" && command == "list")
        registry = true;
      else if (arg == "--component" && command == "install" && has_value)
        roles.emplace_back(rest[++i]);
      else if (arg == "--connections" &&
               (command == "install" || command == "update") && has_value)
        options.connections = ParseConnections(rest[++i]);
      else if (arg.starts_with("-"))
        throw std::runtime_error("unexpected argument " + std::string(arg) +
                                 "; see gufo model --help");
      else
        positional.emplace_back(arg);
    }
    if (command == "list") {
      if (!positional.empty())
        throw std::runtime_error(
            "usage: gufo model list [--json] [--registry]");
      return List(json_mode, registry);
    }
    if (command == "install") {
      if (positional.size() != 1)
        throw std::runtime_error("usage: gufo model install <ID>");
      return Install(positional[0], roles, options);
    }
    if (command == "update")
      return Update(positional, options);
    if (command == "remove") {
      if (positional.size() != 1)
        throw std::runtime_error("usage: gufo model remove <ID>");
      return Remove(positional[0]);
    }
    if (command == "verify")
      return Verify(positional);
    throw std::runtime_error("unknown model command " + std::string(command));
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}

std::vector<std::string> ResolveModelArguments(
    std::span<const char* const> args) {
  std::vector<std::string> resolved(args.begin(), args.end());
  if (resolved.size() < 3 || resolved[1] == "model" ||
      resolved[1] == "extension" || resolved[1] == "help")
    return resolved;
  static const std::regex id_pattern("^[a-z0-9][a-z0-9._-]*$");
  std::optional<std::vector<store::Installed>> installed;
  std::optional<fs::path> directory;
  for (std::size_t i = 2; i < resolved.size(); ++i) {
    std::string* value = nullptr;
    std::string prefix;
    if ((resolved[i] == "--model" || resolved[i] == "-m") &&
        i + 1 < resolved.size()) {
      value = &resolved[++i];
    } else if (resolved[i].starts_with("--model=")) {
      prefix = "--model=";
      value = &resolved[i];
    } else {
      continue;
    }
    auto id = value->substr(prefix.size());
    std::error_code ec;
    if (fs::exists(id, ec))
      continue;
    const bool reference =
        id.find('/') != std::string::npos && model_source::HasSource(id);
    if (!reference && !std::regex_match(id, id_pattern))
      continue;
    if (!installed) {
      try {
        directory = store::StoreDirectory();
        installed = store::Read(*directory);
      } catch (const std::exception&) {
        installed.emplace();
      }
    }
    const auto* found = FindInstalled(*installed, id);
    if (found != nullptr) {
      for (const auto& component : found->components) {
        if (component.option == "--model")
          *value =
              prefix + store::EntryPath(*directory, *found, component).string();
      }
      continue;
    }
    if (reference || catalog::Load().Find(id) != nullptr)
      throw std::runtime_error(
          "model " + id + " is not installed; run gufo model install " + id);
  }
  return resolved;
}

}  // namespace gufo::cli::model_reference
