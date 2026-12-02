#pragma once

// A frozen copy of the C++ `gufo model` that src/ext/extension_manager
// replaced: src/cli/model/{catalog,source,store,model}.{hpp,cpp} at cdd2b298
// (gufo-org/gufo#1516). tests/ext/extension_manager/model_manager_test.cpp
// compares the crate with it. The only edits (model_manager_reference.cpp
// defines the seams before the frozen code):
//   - everything is under gufo::cli::model_reference;
//   - model_download::Fetch, Get, Endpoint and EscapePath are the fakes
//     below: Fetch writes each blob from Fakes().blobs and records the item;
//     Get records the URL after the endpoint and serves Fakes().hub, failing
//     for an unknown URL or a body over the limit; EscapePath is the
//     identity;
//   - ext::Registry, RegisterBuiltExtensions, ModelSources and
//     FindModelSource serve Fakes().sources, whose resolvers answer from
//     Fakes().resolved;
//   - FetchMetadata serves Fakes().metadata, and BuiltinModelCatalog()
//     Fakes().builtin;
//   - the extension registry listing and store reader are
//     extension_manager_reference's.
// Expected-result tests replace it after the release that ships the crate.

#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/model_source.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "tests/ext/extension_manager/extension_manager_reference.hpp"

namespace gufo::cli::model_reference {
// The deterministic stand-ins both sides of the comparison use.
struct FakeSource {
  std::string owner;
  std::string provider;
  std::string extension;  // the provider's extension
  std::string version;    // that extension's version
  bool resolves = true;   // false: a source without a resolver
};
struct Fakes {
  std::string builtin = "[]";
  std::string endpoint = "https://hub.invalid";
  std::map<std::string, std::string> hub;  // URL after the endpoint
  std::vector<std::string> requests;       // URLs after the endpoint
  std::vector<FakeSource> sources;
  std::map<std::string, ext::ModelSourceModel> resolved;  // by reference
  // release name -> manifest and lock JSON; absent fails
  std::map<std::string, std::pair<std::string, std::string>> metadata;
  std::map<std::string, std::string> blobs;  // sha256 -> content
  std::vector<std::string> fetched;          // repo|revision|path|size|sha
};
Fakes& Fake();
// The resolver of the fake sources.
ext::ModelSourceModel FakeResolve(std::string_view repo);
std::string_view BuiltinModelCatalog();

namespace model_download {
struct Item {
  std::string repo;
  std::string revision;
  std::string path;
  std::uint64_t size = 0;
  std::string sha256;
};
struct Options {
  std::size_t connections = 16;
  std::uint64_t chunk_bytes = 64ULL << 20U;
};
void Fetch(const std::vector<Item>& items, const std::filesystem::path& store,
           const Options& options);
std::string Get(const std::string& url, std::uint64_t limit = 64ULL << 20U);
std::string EscapePath(std::string_view path);
std::string Endpoint();
}  // namespace model_download

namespace ext {
using gufo::ext::ModelSource;
using gufo::ext::ModelSourceComponent;
using gufo::ext::ModelSourceHub;
using gufo::ext::ModelSourceModel;
struct ProviderInfo {
  std::string id;
  std::string extension;
};
struct ExtensionInfo {
  std::string name;
  std::string version;
};
struct Registry {
  std::vector<ProviderInfo> Providers() const;
  std::vector<ExtensionInfo> Extensions() const;
};
void RegisterBuiltExtensions(Registry& registry);
const std::vector<ModelSource>& ModelSources();
const ModelSource* FindModelSource(std::string_view owner);
}  // namespace ext

namespace extension_registry {
using extension_reference::extension_registry::List;
using extension_reference::extension_registry::Listing;
using extension_reference::extension_registry::Release;
struct Metadata {
  json::Value manifest;
  json::Value lock;
};
Metadata FetchMetadata(const Release& release,
                       const std::filesystem::path& cache);
}  // namespace extension_registry

namespace extension_store {
using extension_reference::extension_store::Installed;
using extension_reference::extension_store::Manifest;
using extension_reference::extension_store::ReadStore;
using extension_reference::extension_store::SourceDirectory;
}  // namespace extension_store

int RunModel(std::span<const char* const> args);
std::vector<std::string> ResolveModelArguments(
    std::span<const char* const> args);

// The models that extensions offer for download. An extension declares each
// model's components in extension.json ("models") and pins every file's size
// and SHA-256 in models.lock.json beside it (tools/models/lock.py). Built-in
// extensions are embedded in the executable; installed extensions are read
// from their pinned source in the extension store.

namespace model_catalog {

struct File {
  std::string path;  // relative to the repository root, '/'-separated
  std::uint64_t size = 0;
  std::string sha256;
};

enum class Install { kRequired, kDefault, kOptional };

struct Component {
  std::string role;
  std::string option;  // the command option this component's path fills
  Install install = Install::kOptional;
  std::string repo;      // Hugging Face repository, <owner>/<name>
  std::string revision;  // 40-hex commit
  std::string entry;     // path passed to `option`; "." is the model directory
  std::vector<File> files;
};

struct Model {
  std::string id;
  std::string provider;
  std::string license;
  std::string description;
  std::string extension;
  std::string extension_version;
  std::string extension_status = "built-in";
  std::vector<Component> components;

  const Component* Find(std::string_view role) const;
  // The component that `--model` takes.
  const Component& Primary() const;
};

// Validates one extension's models against its lock. Throws
// std::runtime_error naming the first problem.
std::vector<Model> Parse(const json::Value& models, const json::Value& lock,
                         const std::string& extension,
                         const std::string& version);

struct Catalog {
  std::vector<Model> models;
  // Extensions whose models could not be read, with the reason.
  std::vector<std::string> problems;

  const Model* Find(std::string_view id) const;
};

// The models of the built-in extensions and of the installed ones; an
// installed extension replaces a built-in of the same name. With
// `include_registry`, also the models of reviewed registry extensions that
// are not available locally, including recognition IDs without components.
// Registry failures become problems and leave local models available.
Catalog Load(bool include_registry = false);

// True when `path` is a safe relative path inside a model directory.
bool SafeRelativePath(std::string_view path);

std::string_view InstallName(Install install);

}  // namespace model_catalog

// Installed model weights. The store lives in $GUFO_MODELS_DIR, else
// <user data>/gufo/models:
//
//   installed.json        state, written atomically
//   blobs/<sha256>        each file once, named by its content
//   <id>/<path>           the model directory: hard links to blobs, laid out
//                         as in the source repository
//   downloads/            partial downloads, resumed by the next install
//
// Models that share a file share its blob; a blob no installed model lists
// is deleted.

namespace model_store {

struct Component {
  std::string role;
  std::string option;
  std::string repo;
  std::string revision;
  std::string entry;
  std::vector<model_catalog::File> files;
};

struct Installed {
  std::string id;
  std::string extension;
  std::string extension_version;
  // The repository a model source resolved it from (`<owner>/<name>`);
  // empty for a model an extension declares.
  std::string source;
  std::vector<Component> components;

  const Component* Find(std::string_view role) const;
};

std::filesystem::path StoreDirectory();
std::vector<Installed> Read(const std::filesystem::path& store);
void Write(const std::filesystem::path& store,
           const std::vector<Installed>& installed);

std::filesystem::path BlobPath(const std::filesystem::path& store,
                               std::string_view sha256);
std::filesystem::path ModelDirectory(const std::filesystem::path& store,
                                     std::string_view id);
// The path a component's option takes.
std::filesystem::path EntryPath(const std::filesystem::path& store,
                                const Installed& model,
                                const Component& component);

// Lays out the model directory from blobs, replacing the previous one.
void Materialize(const std::filesystem::path& store, const Installed& model);

// Deletes the blobs no installed model lists.
void CollectGarbage(const std::filesystem::path& store,
                    const std::vector<Installed>& installed);

}  // namespace model_store

// Models resolved when they are installed. An extension registers a model
// source for a Hugging Face owner (ext::ModelSource); `gufo model install
// <owner>/<name>` then asks it for the model's components and pins each
// file's size and SHA-256 from the Hub: LFS files by their recorded SHA-256,
// other files by downloading them and checking their Git object ID.

namespace model_source {

// True when `reference` is `<owner>/<name>` and a source is registered for
// the owner.
bool HasSource(std::string_view reference);

struct Source {
  std::string owner;      // Hugging Face owner, e.g. loom-fun
  std::string extension;  // the extension that registered it
};
// Every registered source, by owner.
std::vector<Source> Sources();

// The model `reference` resolves to, with every component required. Files
// that are not in LFS are stored as blobs of `store` while their SHA-256 is
// computed. Throws std::runtime_error.
model_catalog::Model Resolve(std::string_view reference,
                             const std::filesystem::path& store);

// True when `path` (a repository path) or its file name matches `pattern`,
// in which `*` matches any run of characters within one path part.
bool Matches(std::string_view pattern, std::string_view path);

}  // namespace model_source
}  // namespace gufo::cli::model_reference
