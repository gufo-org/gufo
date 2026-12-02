// The Rust `gufo model` (src/ext/extension_manager) against the frozen C++
// it replaced (model_manager_reference.*), in process, through
// gufo_model_run and gufo_model_resolve_arguments. Each case prepares the
// same temporary model store, extension store, registry index and fakes for
// both, then compares stdout, stderr, the exit code, the store tree, the
// fetched items, the Hub requests and the argument replacements. Unknown
// differences fail. The documented difference (a) is asserted on the crate
// alone; (b) and (d) need OS errors or Windows code pages.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "gufo/ext/version.hpp"
#include "gufo/extension_manager.h"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/module.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/publish.hpp"
#include "tests/ext/extension_manager/model_manager_reference.hpp"

namespace {
namespace fs = std::filesystem;
namespace ref = gufo::cli::model_reference;
using ref::Fake;

int g_cases = 0;
int g_failures = 0;

void Fail(const std::string& what) {
  if (++g_failures <= 20)
    std::cerr << "FAIL: " << what << "\n";
}

GufoExtensionBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string Text(GufoExtensionBytes bytes) {
  return bytes.len == 0 ? std::string()
                        : std::string(reinterpret_cast<const char*>(bytes.data),
                                      bytes.len);
}

fs::path PathOf(const std::string& bytes) {
  return fs::path(std::u8string(bytes.begin(), bytes.end()));
}

std::string PathBytes(const fs::path& path) {
  const auto text = path.u8string();
  return {text.begin(), text.end()};
}

void Send(GufoExtensionSink sink, void* context, std::string_view text) {
  sink(context, reinterpret_cast<const std::uint8_t*>(text.data()),
       text.size());
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}

void WriteFile(const fs::path& path, std::string_view text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

std::string Sha(std::string_view content) {
  return gufo::crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(content.data()), content.size()));
}

gufo::json::Value Strings(const std::vector<std::string>& items) {
  auto array = gufo::json::Value::array();
  for (const auto& item : items)
    array.push_back(item);
  return array;
}

// The model callbacks as host.cpp implements them, over the reference's
// fakes; the extension-only callbacks are left null.
struct TestHost {
  gufo::core::ffi::CallbackFailure failure;
  std::string message;
  std::string out;
  std::string err;
  std::vector<gufo::platform::FileLock> locks;
  std::vector<std::unique_ptr<gufo::crypto::Sha256Hasher>> hashers;
  GufoExtensionHost table{};

  template<class F>
  int Call(F&& call) noexcept {
    return failure.Guard(GUFO_EXTENSION_HOST_STOPPED, [&] {
      try {
        call();
        return GUFO_EXTENSION_HOST_OK;
      } catch (const std::exception& error) {
        message = error.what();
        return GUFO_EXTENSION_HOST_FAILED;
      }
    });
  }

  TestHost();
};

TestHost& Of(void* context) {
  return *static_cast<TestHost*>(context);
}

// host.cpp's provider and extension lookups.
std::string ExtensionOf(const std::string& provider) {
  std::string extension;
  for (const auto& info : ref::ext::Registry().Providers()) {
    if (info.id == provider)
      extension = info.extension;
  }
  return extension;
}

std::string Resolve(const std::string& name) {
  const auto* source = ref::ext::FindModelSource(
      std::string_view(name).substr(0, name.find('/')));
  if (source == nullptr || !source->resolve)
    throw std::runtime_error("no extension resolves " + name);
  const gufo::ext::ModelSourceHub hub;
  const auto resolved = source->resolve(name, hub);
  auto model = gufo::json::Value::object();
  model["id"] = resolved.id;
  model["license"] = resolved.license;
  model["description"] = resolved.description;
  model["provider"] = source->provider;
  const auto extension = ExtensionOf(source->provider);
  std::string version;
  for (const auto& built : ref::ext::Registry().Extensions()) {
    if (built.name == extension)
      version = built.version;
  }
  model["extension"] = extension;
  model["extension_version"] = version;
  auto components = gufo::json::Value::array();
  for (const auto& component : resolved.components) {
    auto item = gufo::json::Value::object();
    item["role"] = component.role;
    item["option"] = component.option;
    item["repo"] = component.repo;
    item["revision"] = component.revision;
    item["entry"] = component.entry;
    item["include"] = Strings(component.include);
    item["exclude"] = Strings(component.exclude);
    components.push_back(std::move(item));
  }
  model["components"] = std::move(components);
  return model.dump();
}

TestHost::TestHost() {
  namespace download = ref::model_download;
  table.context = this;
  table.message = [](void* context, GufoExtensionSink sink,
                     void* sink_context) {
    Send(sink, sink_context, Of(context).message);
  };
  table.write = [](void* context, int stream, GufoExtensionBytes text) -> int {
    auto& host = Of(context);
    (stream == 1 ? host.out : host.err) += Text(text);
    return GUFO_EXTENSION_HOST_OK;
  };
  table.lock_store = [](void* context, GufoExtensionBytes directory) -> int {
    auto& host = Of(context);
    return host.Call([&] {
      const auto path = PathOf(Text(directory));
      fs::create_directories(path);
      host.locks.push_back(
          gufo::platform::FileLock::Acquire((path / ".lock").string()));
    });
  };
  table.http_get = [](void* context, GufoExtensionBytes url, GufoExtensionSink,
                      void*) -> int {
    return Of(context).Call([&] {
      // registry.cpp Download's check; the grids serve no index.
      const auto location = Text(url);
      if (!location.starts_with("https://"))
        throw std::runtime_error(
            "the extension registry must be served over HTTPS: " + location);
      throw std::runtime_error("cannot fetch the extension registry " +
                               location + ": no network in this test");
    });
  };
  table.sha256_begin = [](void* context, std::uint64_t* hasher) -> int {
    auto& host = Of(context);
    host.hashers.push_back(std::make_unique<gufo::crypto::Sha256Hasher>());
    *hasher = host.hashers.size() - 1;
    return GUFO_EXTENSION_HOST_OK;
  };
  table.sha256_update = [](void* context, std::uint64_t hasher,
                           GufoExtensionBytes data) -> int {
    Of(context).hashers.at(hasher)->Update(std::span(data.data, data.len));
    return GUFO_EXTENSION_HOST_OK;
  };
  table.sha256_finish = [](void* context, std::uint64_t hasher,
                           GufoExtensionSink sink, void* sink_context) -> int {
    auto& slot = Of(context).hashers.at(hasher);
    Send(sink, sink_context, slot->FinishHex());
    slot.reset();
    return GUFO_EXTENSION_HOST_OK;
  };
  table.hub_api = [](void* context, GufoExtensionBytes path,
                     std::uint64_t limit, GufoExtensionSink sink,
                     void* sink_context) -> int {
    return Of(context).Call([&] {
      Send(sink, sink_context,
           download::Get(download::Endpoint() + "/api/" + Text(path), limit));
    });
  };
  table.hub_file = [](void* context, GufoExtensionBytes repo,
                      GufoExtensionBytes revision, GufoExtensionBytes path,
                      std::uint64_t limit, GufoExtensionSink sink,
                      void* sink_context) -> int {
    return Of(context).Call([&] {
      Send(sink, sink_context,
           download::Get(download::Endpoint() + "/" + Text(repo) + "/resolve/" +
                             Text(revision) + "/" +
                             download::EscapePath(Text(path)),
                         limit));
    });
  };
  table.fetch_models = [](void* context, const GufoModelItem* items,
                          std::size_t count, GufoExtensionBytes store,
                          std::uint32_t connections) -> int {
    return Of(context).Call([&] {
      std::vector<download::Item> list;
      for (const auto& item : std::span(items, count))
        list.push_back({Text(item.repo), Text(item.revision), Text(item.path),
                        item.size, Text(item.sha256)});
      download::Options options;
      options.connections = connections;
      download::Fetch(list, PathOf(Text(store)), options);
    });
  };
  table.clone_file = [](void* context, GufoExtensionBytes from,
                        GufoExtensionBytes to, std::uint8_t* cloned) -> int {
    return Of(context).Call([&] {
      std::error_code ec;
      *cloned =
          gufo::platform::CloneFile(PathOf(Text(from)), PathOf(Text(to)), ec)
              ? 1
              : 0;
    });
  };
  table.model_sources =
      [](void* context,
         int (*each)(void*, GufoExtensionBytes, GufoExtensionBytes),
         void* each_context) -> int {
    return Of(context).Call([&] {
      for (const auto& source : ref::ext::ModelSources()) {
        const auto extension = ExtensionOf(source.provider);
        if (each(each_context, Bytes(source.owner), Bytes(extension)) != 0)
          break;
      }
    });
  };
  table.resolve_model_source = [](void* context, GufoExtensionBytes reference,
                                  GufoExtensionSink sink,
                                  void* sink_context) -> int {
    return Of(context).Call(
        [&] { Send(sink, sink_context, Resolve(Text(reference))); });
  };
  table.registry_metadata =
      [](void* context, const GufoExtensionRelease* releases, std::size_t count,
         GufoExtensionBytes cache,
         int (*each)(void*, std::size_t, int, GufoExtensionBytes,
                     GufoExtensionBytes),
         void* each_context) -> int {
    return Of(context).Call([&] {
      for (std::size_t i = 0; i < count; ++i) {
        const ref::extension_registry::Release release{
            Text(releases[i].name), Text(releases[i].version),
            Text(releases[i].source), Text(releases[i].revision),
            Text(releases[i].digest)};
        int stop = 0;
        try {
          const auto metadata =
              ref::extension_registry::FetchMetadata(release, Text(cache));
          stop = each(each_context, i, 0, Bytes(metadata.manifest.dump()),
                      Bytes(metadata.lock.dump()));
        } catch (const std::exception& error) {
          stop = each(each_context, i, 1, {}, Bytes(error.what()));
        }
        if (stop != 0)
          break;
      }
    });
  };
}

struct Config {
  std::string user_data = PathBytes(gufo::platform::UserDataDirectory());
  GufoExtensionConfig config{
      Bytes("model-manager-test"),
      Bytes(gufo::ext::RuntimeApiVersion()),
      Bytes(gufo::platform::HostOsName()),
      Bytes(gufo::platform::ModuleFileSuffix()),
      Bytes(user_data),
      Bytes(Fake().builtin),
  };
};

struct Outcome {
  int exit = 0;
  std::string out;
  std::string err;
  std::string state;
  std::vector<std::string> fetched;
  std::vector<std::string> requests;
  bool operator==(const Outcome&) const = default;
};

std::ostream& operator<<(std::ostream& out, const Outcome& outcome) {
  out << "exit " << outcome.exit << "\n--- stdout\n"
      << outcome.out << "\n--- stderr\n"
      << outcome.err << "\n--- store\n"
      << outcome.state << "--- fetched\n";
  for (const auto& item : outcome.fetched)
    out << item << "\n";
  out << "--- requests\n";
  for (const auto& item : outcome.requests)
    out << item << "\n";
  return out;
}

// The files and fakes of one case.
struct Files {
  std::string builtin = "[]";
  std::optional<std::string> installed;      // models installed.json
  std::map<std::string, std::string> store;  // other store files
  std::optional<std::string> extensions;     // extension installed.json
  // extension name -> extension.json, models.lock.json (absent if empty)
  std::map<std::string, std::pair<std::string, std::string>> sources;
  std::optional<std::string> index;
  std::map<std::string, std::string> hub;
  std::vector<ref::FakeSource> model_sources;
  std::map<std::string, gufo::ext::ModelSourceModel> resolved;
  std::map<std::string, std::pair<std::string, std::string>> metadata;
};

class Grid {
public:
  explicit Grid(fs::path root)
      : root_(std::move(root)),
        store_(root_ / "models"),
        extensions_(root_ / "extensions") {
    (void)gufo::platform::SetEnv("GUFO_MODELS_DIR", PathBytes(store_));
    (void)gufo::platform::SetEnv("GUFO_EXTENSIONS_DIR", PathBytes(extensions_));
    (void)gufo::platform::SetEnv("GUFO_EXTENSION_REGISTRY",
                                 PathBytes(root_ / "index.json"));
  }

  const fs::path& store() const { return store_; }

  void Prepare(const Files& files) {
    const bool full = !prepared_;
    if (full || store_dirty_ || prepared_store_ != files.store ||
        (!files.installed && files.store.empty())) {
      fs::remove_all(store_);
      if (files.installed)
        WriteFile(store_ / "installed.json", *files.installed);
      for (const auto& [path, text] : files.store)
        WriteFile(store_ / path, text);
      store_dirty_ = false;
    } else if (prepared_installed_ != files.installed) {
      if (files.installed)
        WriteFile(store_ / "installed.json", *files.installed);
      else
        fs::remove(store_ / "installed.json");
    }
    if (full || prepared_sources_ != files.sources ||
        (!files.extensions && files.sources.empty())) {
      fs::remove_all(extensions_);
      if (files.extensions)
        WriteFile(extensions_ / "installed.json", *files.extensions);
      for (const auto& [name, texts] : files.sources) {
        WriteFile(extensions_ / name / "source" / "extension.json",
                  texts.first);
        if (!texts.second.empty())
          WriteFile(extensions_ / name / "source" / "models.lock.json",
                    texts.second);
      }
    } else if (prepared_extensions_ != files.extensions) {
      if (files.extensions)
        WriteFile(extensions_ / "installed.json", *files.extensions);
      else
        fs::remove(extensions_ / "installed.json");
    }
    if (full || prepared_index_ != files.index) {
      if (files.index)
        WriteFile(root_ / "index.json", *files.index);
      else
        fs::remove(root_ / "index.json");
    }
    prepared_ = true;
    prepared_installed_ = files.installed;
    prepared_store_ = files.store;
    prepared_extensions_ = files.extensions;
    prepared_sources_ = files.sources;
    prepared_index_ = files.index;
    auto& fake = Fake();
    fake.builtin = files.builtin;
    fake.hub = files.hub;
    fake.sources = files.model_sources;
    fake.resolved = files.resolved;
    fake.metadata = files.metadata;
    fake.requests.clear();
    fake.fetched.clear();
  }

  std::string State() const {
    std::error_code ec;
    if (!fs::exists(store_, ec))
      return "<no store>\n";
    std::vector<std::string> lines;
    for (const auto& entry : fs::recursive_directory_iterator(store_)) {
      auto line = PathBytes(entry.path().lexically_relative(store_));
      if (entry.is_regular_file())
        line += " = " + ReadFile(entry.path());
      else
        line += "/";
      lines.push_back(line);
    }
    std::ranges::sort(lines);
    std::string state;
    for (const auto& line : lines)
      state += line + "\n";
    return state;
  }

  Outcome Reference(const std::vector<std::string>& args) {
    std::vector<const char*> argv;
    for (const auto& arg : args)
      argv.push_back(arg.c_str());
    std::ostringstream out;
    std::ostringstream err;
    auto* cout = std::cout.rdbuf(out.rdbuf());
    auto* cerr = std::cerr.rdbuf(err.rdbuf());
    Outcome outcome;
    outcome.exit = ref::RunModel(argv);
    std::cout.rdbuf(cout);
    std::cerr.rdbuf(cerr);
    outcome.out = out.str();
    outcome.err = err.str();
    return Finish(std::move(outcome), args.empty() || args[0] != "list");
  }

  Outcome Crate(const std::vector<std::string>& args) {
    std::vector<GufoExtensionBytes> argv;
    for (const auto& arg : args)
      argv.push_back(Bytes(arg));
    Outcome outcome;
    {
      TestHost host;
      const Config config;
      std::int32_t code = -1;
      const auto status = gufo_model_run(argv.data(), argv.size(),
                                         &config.config, &host.table, &code);
      host.failure.Rethrow();
      outcome.exit = status == GUFO_EXTENSION_OK ? code : 100 + status;
      outcome.out = host.out;
      outcome.err = host.err;
    }
    return Finish(std::move(outcome), args.empty() || args[0] != "list");
  }

  std::string ReferenceArguments(const std::vector<std::string>& args) {
    std::vector<const char*> argv;
    for (const auto& arg : args)
      argv.push_back(arg.c_str());
    try {
      std::string text;
      for (const auto& arg : ref::ResolveModelArguments(argv))
        text += "[" + arg + "]";
      return text;
    } catch (const std::exception& error) {
      return std::string("throw ") + error.what();
    }
  }

  std::string CrateArguments(const std::vector<std::string>& args) {
    struct Replacer {
      std::vector<std::string> args;
      std::string message;
    } replacer{args, {}};
    std::vector<GufoExtensionBytes> argv;
    for (const auto& arg : args)
      argv.push_back(Bytes(arg));
    TestHost host;
    const Config config;
    const auto status = gufo_model_resolve_arguments(
        argv.data(), argv.size(), &config.config, &host.table,
        [](void* context, std::size_t index, GufoExtensionBytes value) -> int {
          static_cast<Replacer*>(context)->args.at(index) = Text(value);
          return 0;
        },
        [](void* context, const std::uint8_t* data, std::size_t len) {
          static_cast<Replacer*>(context)->message = Text({data, len});
        },
        &replacer);
    host.failure.Rethrow();
    if (status == GUFO_EXTENSION_REJECTED)
      return "throw " + replacer.message;
    if (status != GUFO_EXTENSION_OK)
      return "status " + std::to_string(status);
    std::string text;
    for (const auto& arg : replacer.args)
      text += "[" + arg + "]";
    return text;
  }

  void Compare(const std::string& label, const Files& files,
               const std::vector<std::string>& args) {
    ++g_cases;
    Prepare(files);
    const auto expected = Reference(args);
    // `list` only reads the stores.
    const bool mutates_store = args.empty() || args[0] != "list";
    if (mutates_store) {
      store_dirty_ = true;
      Prepare(files);
    }
    Fake().requests.clear();
    Fake().fetched.clear();
    const auto actual = Crate(args);
    if (mutates_store)
      store_dirty_ = true;
    if (expected == actual)
      return;
    std::ostringstream what;
    what << label << ": gufo model";
    for (const auto& arg : args)
      what << " [" << arg << "]";
    what << "\n=== C++\n" << expected << "=== Rust\n" << actual;
    Fail(what.str());
  }

  void CompareArguments(const std::string& label, const Files& files,
                        const std::vector<std::string>& args) {
    ++g_cases;
    Prepare(files);
    const auto expected = ReferenceArguments(args);
    const auto requests = Fake().requests;
    Prepare(files);
    const auto actual = CrateArguments(args);
    if (expected != actual || requests != Fake().requests)
      Fail(label + ": arguments\n=== C++\n" + expected + "\n=== Rust\n" +
           actual);
  }

private:
  Outcome Finish(Outcome outcome, bool capture_state) const {
    if (capture_state)
      outcome.state = State();
    outcome.fetched = Fake().fetched;
    outcome.requests = Fake().requests;
    return outcome;
  }

  fs::path root_;
  fs::path store_;
  fs::path extensions_;
  bool prepared_ = false;
  bool store_dirty_ = true;
  std::optional<std::string> prepared_installed_;
  std::map<std::string, std::string> prepared_store_;
  std::optional<std::string> prepared_extensions_;
  std::map<std::string, std::pair<std::string, std::string>> prepared_sources_;
  std::optional<std::string> prepared_index_;
};

// ---- fixtures

const std::string kRevision = "0123456789abcdef0123456789abcdef01234567";
const std::string kOther = "89abcdef0123456789abcdef0123456789abcdef";

struct Blob {
  std::string path;
  std::string content;
};

std::string LockFiles(const std::vector<Blob>& blobs) {
  std::string text;
  for (const auto& blob : blobs) {
    Fake().blobs[Sha(blob.content)] = blob.content;
    text += std::string(text.empty() ? "" : ",") + R"({"path":")" + blob.path +
            R"(","sha256":")" + Sha(blob.content) + R"(","size":)" +
            std::to_string(blob.content.size()) + "}";
  }
  return "[" + text + "]";
}

std::string Source(const std::string& repo, const std::string& revision) {
  return R"({"hf":")" + repo + R"(","revision":")" + revision + R"("})";
}

// One extension's models and lock: model `tiny` with a required, a default
// and an optional component, and model `solo` with one file.
std::pair<std::string, std::string> Declared(const std::string& revision,
                                             const std::string& tag) {
  const auto source = Source("org/tiny", revision);
  const auto models =
      R"([{"id":"tiny","provider":"tiny-provider","license":"mit","description":"A tiny model","components":[)"
      R"({"role":"weights","option":"--model","install":"required","entry":".","source":)" +
      source +
      R"(},{"role":"tokenizer","option":"--tokenizer","install":"default","entry":"tok.json","source":)" +
      source +
      R"(},{"role":"extra","option":"--extra","install":"optional","source":)" +
      source +
      R"(,"exclude":["*.md"]}]},)"
      R"({"id":"solo","provider":"p","components":[{"role":"main","option":"--model","install":"required","source":)" +
      Source("org/solo", kRevision) + "}]}]";
  const auto lock =
      R"({"tiny":{"weights":{"source":)" + source + R"(,"files":)" +
      LockFiles({{"a.bin", "weights " + tag}, {"b/c.json", "config"}}) +
      R"(},"tokenizer":{"source":)" + source + R"(,"files":)" +
      LockFiles({{"tok.json", "tokens " + tag}}) + R"(},"extra":{"source":)" +
      source + R"(,"exclude":["*.md"],"files":)" +
      LockFiles({{"x.bin", "extra"}}) + R"(}},"solo":{"main":{"source":)" +
      Source("org/solo", kRevision) + R"(,"files":)" +
      LockFiles({{"solo.gguf", "solo"}}) + "}}}";
  return {models, lock};
}

std::string Builtin(const std::string& revision = kRevision,
                    const std::string& tag = "1") {
  const auto [models, lock] = Declared(revision, tag);
  return R"([{"name":"alpha","version":"1.0.0","models":)" + models +
         R"(,"lock":{"models":)" + lock +
         R"(}},{"name":"beta","version":"0.2.0","models":[]}])";
}

// A small catalog for the byte grids.
std::string SmallBuiltin() {
  const auto source = Source("o/m", kRevision);
  return R"([{"name":"e","version":"1","models":[{"id":"m","provider":"p","components":[)"
         R"({"role":"w","option":"--model","install":"required","source":)" +
         source + R"(}]}],"lock":{"models":{"m":{"w":{"source":)" + source +
         R"(,"files":)" + LockFiles({{"w.bin", "w"}}) + "}}}}}]";
}

// An installed.json with `tiny`, a resolved package and a model no
// extension offers, as the install wrote them.
std::string InstalledTiny() {
  return std::string(
             R"({"schema":1,"models":[{"id":"tiny","extension":"alpha","extension_version":"1.0.0","components":[)") +
         R"({"role":"weights","option":"--model","repo":"org/tiny","revision":")" +
         kRevision + R"(","entry":".","files":)" +
         LockFiles({{"a.bin", "weights 1"}, {"b/c.json", "config"}}) +
         R"(},{"role":"tokenizer","option":"--tokenizer","repo":"org/tiny","revision":")" +
         kRevision + R"(","entry":"tok.json","files":)" +
         LockFiles({{"tok.json", "tokens 1"}}) +
         R"(}]},{"id":"pkg","extension":"loom","extension_version":"0.2.0","source":"loom-fun/Pkg","components":[{"role":"model","option":"--model","repo":"loom-fun/Pkg","revision":")" +
         kRevision + R"(","entry":".","files":)" +
         LockFiles({{"model.json", "pkg"}}) +
         R"(}]},{"id":"gone","extension":"old","extension_version":"0.1.0","components":[{"role":"main","option":"--model","repo":"o/g","revision":")" +
         kRevision + R"(","entry":"g.bin","files":)" +
         LockFiles({{"g.bin", "gone"}}) + "}]}]}\n";
}

// The store files of InstalledTiny: model directories and blobs.
std::map<std::string, std::string> TinyStore() {
  std::map<std::string, std::string> files;
  for (const auto& [id, path, content] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {"tiny", "a.bin", "weights 1"},
           {"tiny", "b/c.json", "config"},
           {"tiny", "tok.json", "tokens 1"},
           {"pkg", "model.json", "pkg"},
           {"gone", "g.bin", "gone"}}) {
    files[id + "/" + path] = content;
    files["blobs/" + Sha(content)] = content;
  }
  files["blobs/" + std::string(64, 'f')] = "orphan";
  return files;
}

gufo::ext::ModelSourceModel Package(const std::string& id = "pkg") {
  gufo::ext::ModelSourceModel model;
  model.id = id;
  model.license = "apache-2.0";
  model.description = "A package";
  gufo::ext::ModelSourceComponent component;
  component.role = "model";
  component.option = "--model";
  component.repo = "loom-fun/Pkg";
  component.revision = kRevision;
  component.exclude = {"*.md", "docs/*"};
  model.components.push_back(component);
  gufo::ext::ModelSourceComponent origin;
  origin.role = "origin";
  origin.repo = "Qwen/Base";
  origin.revision = kOther;
  origin.entry = "weights";
  origin.include = {"weights/model.safetensors", "weights/config.json"};
  model.components.push_back(origin);
  return model;
}

// The Git object ID of `content` (the reference's own helper is internal).
std::string GitBlobId(const std::string& content);

std::string Tree(const std::vector<std::string>& entries) {
  std::string text;
  for (const auto& entry : entries)
    text += std::string(text.empty() ? "" : ",") + entry;
  return "[" + text + "]";
}

std::string LfsEntry(const std::string& path, const std::string& content) {
  Fake().blobs[Sha(content)] = content;
  return R"({"type":"file","path":")" + path + R"(","size":)" +
         std::to_string(content.size()) + R"(,"lfs":{"oid":")" + Sha(content) +
         R"("}})";
}

std::string GitEntry(const std::string& path, const std::string& content,
                     const std::string& oid = {}) {
  return R"({"type":"file","path":")" + path + R"(","size":)" +
         std::to_string(content.size()) + R"(,"oid":")" +
         (oid.empty() ? GitBlobId(content) : oid) + R"("})";
}

std::string TreeUrl(const std::string& repo, const std::string& revision) {
  return "/api/models/" + repo + "/tree/" + revision + "?recursive=true";
}

std::string FileUrl(const std::string& repo, const std::string& revision,
                    const std::string& path) {
  return "/" + repo + "/resolve/" + revision + "/" + path;
}

Files Resolvable() {
  Files files;
  files.builtin = Builtin();
  files.model_sources = {{"loom-fun", "loom-provider", "loom", "0.2.0", true},
                         {"noresolve", "x-provider", "x", "1.0.0", false}};
  files.resolved["loom-fun/Pkg"] = Package();
  files.hub[TreeUrl("loom-fun/Pkg", kRevision)] =
      Tree({GitEntry("model.json", "pkg"), GitEntry("README.md", "readme"),
            GitEntry("docs/a.txt", "doc"), R"({"type":"directory","path":"d"})",
            LfsEntry("params/p0.bin", "params")});
  files.hub[FileUrl("loom-fun/Pkg", kRevision, "model.json")] = "pkg";
  files.hub[TreeUrl("Qwen/Base", kOther)] =
      Tree({LfsEntry("weights/model.safetensors", "safetensors"),
            GitEntry("weights/config.json", "{}"),
            GitEntry("weights/other.json", "x")});
  files.hub[FileUrl("Qwen/Base", kOther, "weights/config.json")] = "{}";
  return files;
}

// ---- grids

// Every truncation, and at each byte: a flipped bit, a deletion and an
// inserted `"`, `}` or NUL.
std::vector<std::pair<std::string, std::string>> Mutations(
    const std::string& text) {
  std::vector<std::pair<std::string, std::string>> out;
  for (std::size_t end = 0; end < text.size(); ++end)
    out.emplace_back("truncate " + std::to_string(end), text.substr(0, end));
  for (std::size_t at = 0; at < text.size(); ++at) {
    auto flipped = text;
    flipped[at] = static_cast<char>(flipped[at] ^ 0x01);
    out.emplace_back("flip " + std::to_string(at), flipped);
    out.emplace_back("delete " + std::to_string(at),
                     text.substr(0, at) + text.substr(at + 1));
    for (const char c : {'"', '}', '\0'})
      out.emplace_back(
          "insert " + std::to_string(static_cast<int>(c)) + " at " +
              std::to_string(at),
          text.substr(0, at) + std::string(1, c) + text.substr(at));
  }
  return out;
}

void BuiltinGrid(Grid& grid) {
  for (const auto& [label, text] : Mutations(SmallBuiltin())) {
    Files files;
    files.builtin = text;
    grid.Compare("builtin " + label, files, {"list", "--json"});
  }
  const auto builtin = Builtin();
  for (std::size_t end = 0; end < builtin.size(); end += 11) {
    Files files;
    files.builtin = builtin.substr(0, end);
    grid.Compare("builtin truncate " + std::to_string(end), files, {"list"});
  }
}

Files WithExtension(const std::string& manifest, const std::string& lock) {
  Files files;
  files.builtin = Builtin();
  files.extensions =
      R"({"schema":1,"extensions":[{"name":"beta","version":"0.3.0"},{"name":"gamma","version":"2.0.0"},{"name":"nomodels","version":"1.0.0"}]})";
  files.sources["beta"] = {manifest, lock};
  files.sources["gamma"] = {R"({"name":"gamma","models":[]})", ""};
  files.sources["nomodels"] = {R"({"name":"nomodels"})", ""};
  return files;
}

void InstalledExtensionGrid(Grid& grid) {
  const auto [models, lock] = Declared(kOther, "2");
  // beta, installed, offers what alpha already does: tiny and solo collide.
  const auto renamed = std::string(models);
  const auto manifest = R"({"name":"beta","models":)" + renamed + "}";
  const auto locked = R"({"models":)" + lock + "}";
  grid.Compare("installed extension", WithExtension(manifest, locked),
               {"list", "--json"});
  const auto small =
      std::string(
          R"({"name":"beta","models":[{"id":"b","provider":"p","components":[{"role":"w","option":"--model","install":"required","source":)") +
      Source("o/b", kRevision) + "}]}]}";
  const auto small_lock = std::string(R"({"models":{"b":{"w":{"source":)") +
                          Source("o/b", kRevision) + R"(,"files":)" +
                          LockFiles({{"b.bin", "b"}}) + "}}}}";
  for (const auto& [label, text] : Mutations(small))
    grid.Compare("manifest " + label, WithExtension(text, small_lock),
                 {"list", "--json"});
  for (const auto& [label, text] : Mutations(small_lock))
    grid.Compare("lock " + label, WithExtension(small, text),
                 {"list", "--json"});
  grid.Compare("no lock", WithExtension(small, ""), {"list"});
  auto files = WithExtension(small, small_lock);
  files.extensions = "{";
  grid.Compare("broken extension store", files, {"list"});
  files.extensions = R"({"schema":2})";
  grid.Compare("extension store schema", files, {"list", "--registry"});
}

Files Tiny() {
  Files files = Resolvable();
  files.installed = InstalledTiny();
  files.store = TinyStore();
  return files;
}

void InstalledGrid(Grid& grid) {
  const auto installed = InstalledTiny();
  // Every mutation through the reader. Each one it accepts then goes through
  // remove, which rewrites every field, or verify, which hashes the files, in
  // turn; every ninth one it rejects goes through both.
  int at = 0;
  int accepted_at = 0;
  for (const auto& [label, text] : Mutations(installed)) {
    auto files = Tiny();
    files.installed = text;
    grid.Compare("installed " + label, files, {"list", "--json"});
    bool accepted = false;
    try {
      accepted = gufo::json::parse(text).member_size("schema") == 1;
    } catch (const std::exception&) {
    }
    if (!accepted && ++at % 9 != 0)
      continue;
    const bool both = !accepted;
    const bool even = accepted && ++accepted_at % 2 == 0;
    if (both || !even)
      grid.Compare("installed " + label, files, {"verify"});
    if (both || even)
      grid.Compare("installed " + label, files, {"remove", "tiny"});
  }
  for (std::size_t end = 0; end < installed.size(); end += 5) {
    auto files = Tiny();
    files.installed = installed.substr(0, end);
    grid.Compare("installed truncate " + std::to_string(end), files, {"list"});
    grid.Compare("installed truncate " + std::to_string(end), files,
                 {"update"});
    grid.CompareArguments("installed truncate " + std::to_string(end), files,
                          {"gufo", "serve", "--model", "tiny"});
  }
  for (const std::string schema :
       {"1", "1.0", "1e0", "\"1\"", "2", "1.5", "-1", "0", "true", "null",
        "18446744073709551616", ""}) {
    auto files = Tiny();
    const auto member = schema.empty() ? "" : R"("schema":)" + schema + ",";
    files.installed = "{" + member + R"("models":[{"id":"tiny"}]})";
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"list"}, {"verify"}, {"remove", "tiny"}, {"update"}})
      grid.Compare("schema " + schema, files, args);
  }
  for (const std::string id :
       {"..", "a/b", "/abs", "", "a\\\\b", "c:x", "ok"}) {
    auto files = Tiny();
    files.installed = R"({"schema":1,"models":[{"id":")" + id + R"("}]})";
    grid.Compare("installed id " + id, files, {"list"});
  }
}

void CommandGrid(Grid& grid) {
  const std::vector<std::vector<std::string>> commands = {
      {"install", "tiny"},
      {"install", "tiny", "--component", "extra"},
      {"install", "tiny", "--component", "extra", "--component", "tokenizer"},
      {"install", "tiny", "--component", "bogus"},
      {"install", "solo", "--connections", "4"},
      {"install", "missing"},
      {"install", "loom-fun/Pkg"},
      {"install", "LOOM-FUN/Pkg"},
      {"install", "loom-fun/Pkg", "--component", "x"},
      {"install", "noresolve/x"},
      {"install", "unknown/x"},
      {"update"},
      {"update", "tiny"},
      {"update", "loom-fun/pkg"},
      {"update", "gone", "tiny"},
      {"update", "nothing"},
      {"remove", "tiny"},
      {"remove", "LOOM-FUN/PKG"},
      {"remove", "solo"},
      {"remove", "nothing"},
      {"verify"},
      {"verify", "tiny"},
      {"verify", "loom-fun/pkg"},
      {"verify", "nothing"},
      {"list"},
      {"list", "--json"},
  };
  for (const auto& args : commands) {
    Files empty = Resolvable();
    grid.Compare("empty store", empty, args);
    grid.Compare("tiny store", Tiny(), args);
  }
  // The extension now pins other files: update moves the model.
  auto moved = Tiny();
  moved.builtin = Builtin(kOther, "2");
  for (const auto& args : std::vector<std::vector<std::string>>{
           {"update"}, {"update", "tiny"}, {"list"}, {"install", "tiny"}})
    grid.Compare("moved pins", moved, args);
  // Damaged files: verify reports them and drops their blobs.
  auto damaged = Tiny();
  damaged.store["tiny/a.bin"] = "weights X";
  damaged.store.erase("tiny/tok.json");
  damaged.store["tiny/b/c.json"] = "configuration";
  damaged.store["pkg/model.json"] = "pkh";
  grid.Compare("damaged", damaged, {"verify"});
  grid.Compare("damaged", damaged, {"verify", "loom-fun/Pkg"});
  grid.Compare("damaged", damaged, {"install", "tiny"});
  // Partial downloads only.
  auto partial = Resolvable();
  partial.store["downloads/" + Sha("weights 1") + ".part"] = "x";
  partial.store["downloads/" + Sha("x") + ".progress"] = "x";
  grid.Compare("partial", partial, {"remove", "tiny"});
  partial.store["downloads/" + Sha("tokens 1") + ".progress"] = "x";
  grid.Compare("partial progress", partial, {"remove", "tiny"});
  // The resolved package changes.
  auto changed = Tiny();
  changed.hub[TreeUrl("loom-fun/Pkg", kRevision)] =
      Tree({GitEntry("model.json", "pkg2")});
  changed.hub[FileUrl("loom-fun/Pkg", kRevision, "model.json")] = "pkg2";
  grid.Compare("changed package", changed, {"update"});
  changed.resolved["loom-fun/Pkg"] = Package("pkg-two");
  grid.Compare("renamed package", changed, {"update", "loom-fun/pkg"});
  changed.resolved["loom-fun/Pkg"] = Package("tiny");
  grid.Compare("package takes an installed ID", changed, {"update"});
  grid.Compare("package takes an installed ID", changed,
               {"install", "loom-fun/Pkg"});
  changed.resolved.erase("loom-fun/Pkg");
  grid.Compare("unresolvable package", changed, {"update"});
}

void HubGrid(Grid& grid) {
  struct Case {
    std::string label;
    std::string tree;
    std::map<std::string, std::string> files;
  };
  const std::vector<Case> cases = {
      {"not an array", R"({"a":1})", {}},
      {"empty", "[]", {}},
      {"unsafe", Tree({GitEntry("../x", "x")}), {}},
      {"backslash", Tree({GitEntry("a\\\\b", "x")}), {}},
      {"short lfs",
       Tree({R"({"type":"file","path":"w","size":1,"lfs":{"oid":"abc"}})"}),
       {}},
      {"lfs not object",
       Tree({R"({"type":"file","path":"w","size":1,"lfs":"x","oid":"y"})"}),
       {}},
      {"wrong oid",
       Tree({GitEntry("model.json", "pkg", std::string(40, '0'))}),
       {{"model.json", "pkg"}}},
      {"wrong size",
       Tree({R"({"type":"file","path":"model.json","size":9,"oid":")" +
             GitBlobId("pkg") + R"("})"}),
       {{"model.json", "pkg"}}},
      {"too large",
       Tree({R"({"type":"file","path":"model.json","size":2,"oid":")" +
             GitBlobId("pkg") + R"("})"}),
       {{"model.json", "pkg"}}},
      {"missing file", Tree({GitEntry("model.json", "pkg")}), {}},
      {"no size",
       Tree({R"({"type":"file","path":"model.json","oid":")" + GitBlobId("") +
             R"("})"}),
       {{"model.json", ""}}},
      {"fractional size",
       Tree({R"({"type":"file","path":"w","size":2.75,"lfs":{"oid":")" +
             Sha("w") + R"("}})"}),
       {}},
      {"excluded only",
       Tree({GitEntry("README.md", "r"), GitEntry("docs/x", "d")}),
       {}},
      {"nested match",
       Tree({GitEntry("sub/README.md", "r"), LfsEntry("w", "w")}),
       {}},
      {"deep docs",
       Tree({GitEntry("docs/x/a.txt", "doc"), GitEntry("docs/b", "b")}),
       {{"docs/x/a.txt", "doc"}}},
      {"not files",
       Tree({R"({"type":"directory","path":"w"})", R"({"path":"v"})", "1",
             "null"}),
       {}},
  };
  for (const auto& c : cases) {
    auto files = Resolvable();
    files.hub[TreeUrl("loom-fun/Pkg", kRevision)] = c.tree;
    for (const auto& [path, content] : c.files)
      files.hub[FileUrl("loom-fun/Pkg", kRevision, path)] = content;
    grid.Compare("hub " + c.label, files, {"install", "loom-fun/Pkg"});
  }
  auto lacking = Resolvable();
  lacking.hub[TreeUrl("Qwen/Base", kOther)] =
      Tree({LfsEntry("weights/model.safetensors", "safetensors")});
  grid.Compare("include lacks a file", lacking, {"install", "loom-fun/Pkg"});
  lacking.hub.erase(TreeUrl("Qwen/Base", kOther));
  grid.Compare("tree missing", lacking, {"install", "loom-fun/Pkg"});

  // Resolved models the crate validates.
  const auto resolved = [&](const std::string& label, auto&& change) {
    auto files = Resolvable();
    auto model = Package();
    change(model);
    files.resolved["loom-fun/Pkg"] = model;
    grid.Compare("resolved " + label, files, {"install", "loom-fun/Pkg"});
  };
  for (const std::string id :
       {"", "Pkg", "a..b", "-x", "a b", "x/y", "ok.id_-9", "pkg"})
    resolved("id " + id, [&](auto& model) { model.id = id; });
  for (const std::string revision : std::vector<std::string>{
           "", "main", kRevision.substr(1), kRevision + "0",
           "ABCDEF0123456789abcdef0123456789abcdef01"})
    resolved("revision " + revision,
             [&](auto& model) { model.components[0].revision = revision; });
  for (const std::string repo : {"", "noslash", "a/b/c", "/x"})
    resolved("repo " + repo,
             [&](auto& model) { model.components[0].repo = repo; });
  for (const std::string entry :
       {"", ".", "a/../b", "/abs", "model.json", "x:y"})
    resolved("entry " + entry,
             [&](auto& model) { model.components[0].entry = entry; });
  resolved("no --model", [](auto& model) { model.components[0].option = ""; });
  resolved("two --model",
           [](auto& model) { model.components[1].option = "--model"; });
  resolved("no components", [](auto& model) { model.components.clear(); });
  resolved("no license", [](auto& model) { model.license.clear(); });
  resolved("option",
           [](auto& model) { model.components[1].option = "--extra"; });
}

std::string Lower(std::string text) {
  for (auto& c : text)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

std::string Series() {
  const std::string api(gufo::ext::RuntimeApiVersion());
  return api.substr(0, api.rfind('.')) + ".0";
}

std::string Index() {
  const auto platform = Lower(gufo::platform::HostOsName());
  const auto release = [&](const std::string& version,
                           const std::string& revision) {
    return R"({"version":")" + version + R"(","revision":")" + revision +
           R"(","digest":"sha256:d","api_version":">= )" + Series() +
           R"(","platforms":[")" + platform + R"("]})";
  };
  return R"({"schema":1,"extensions":{)"
         R"("delta":{"source":"https://example.invalid/delta.git","description":"Delta \"q\" é","releases":[)" +
         release("0.1.0", "r1") + "," + release("0.2.0", "r2") +
         R"(]},"alpha":{"source":"https://example.invalid/alpha.git","releases":[)" +
         release("9.0.0", "ra") +
         R"(]},"epsilon":{"source":"https://example.invalid/e.git","description":"E","releases":[)" +
         release("1.0.0", "re") +
         R"(]},"broken":{"source":"https://example.invalid/b.git","releases":[)" +
         release("1.0.0", "rb") +
         R"(]},"old":{"releases":[{"version":"1.0.0","api_version":">= 99.0.0","platforms":[")" +
         platform + R"("]}]}}})";
}

Files Registry() {
  Files files = Tiny();
  files.index = Index();
  const auto source = Source("org/delta", kRevision);
  files.metadata["delta"] = {
      R"({"name":"delta","models":[{"id":"delta-model","provider":"dp","description":"declared","components":[{"role":"w","option":"--model","install":"required","source":)" +
          source +
          R"(}]}],"providers":[{"id":"dp","model_ids":["Delta-Model","TINY","Recognised","recognised"]},{"id":"q","model_ids":"x"},{"model_ids":["Plain"]}]})",
      R"({"models":{"delta-model":{"w":{"source":)" + source + R"(,"files":)" +
          LockFiles({{"d.bin", "delta"}}) + "}}}}"};
  files.metadata["epsilon"] = {
      R"({"name":"epsilon","models":{"bad":1},"providers":[{"id":"e","model_ids":["Eps"]}]})",
      "{}"};
  files.metadata["alpha"] = {R"({"name":"alpha"})", "{}"};
  return files;
}

void RegistryGrid(Grid& grid) {
  for (const auto& args :
       std::vector<std::vector<std::string>>{{"list", "--registry"},
                                             {"list", "--registry", "--json"},
                                             {"list", "--json", "--registry"}})
    grid.Compare("registry", Registry(), args);
  auto files = Registry();
  files.index.reset();
  grid.Compare("no index", files, {"list", "--registry"});
  files.index = "{";
  grid.Compare("bad index", files, {"list", "--registry", "--json"});
  // The registry listing's grids, moved from extension_manager_test.
  for (const auto& [label, text] : Mutations(Index())) {
    auto mutated = Registry();
    mutated.store.clear();  // `list` reads installed.json only
    mutated.index = text;
    grid.Compare("index " + label, mutated, {"list", "--registry", "--json"});
  }
  for (const std::string schema :
       {"1", "1.0", "\"1\"", "2", "-1", "null", "18446744073709551616", ""}) {
    auto mutated = Registry();
    const auto member = schema.empty() ? "" : R"("schema":)" + schema + ",";
    mutated.index = "{" + member + R"("extensions":{"delta":{}}})";
    grid.Compare("index schema " + schema, mutated,
                 {"list", "--registry", "--json"});
  }
  for (const auto& [label, manifest] :
       std::vector<std::pair<std::string, std::string>>{
           {"models not array", R"({"models":{}})"},
           {"model_ids not strings", R"({"providers":[{"model_ids":[1]}]})"},
           {"providers object", R"({"providers":{}})"},
           {"bad JSON", "{"},
           {"duplicate", R"({"models":[{"id":"tiny"}]})"}}) {
    auto mutated = Registry();
    mutated.metadata["delta"].first = manifest;
    grid.Compare("metadata " + label, mutated,
                 {"list", "--registry", "--json"});
  }
}

void ArgumentGrid(Grid& grid) {
  const std::vector<std::vector<std::string>> commands = {
      {},
      {"--help"},
      {"-h"},
      {"list", "--help"},
      {"bogus"},
      {"list", "extra"},
      {"list", "--json", "--json"},
      {"list", "--component", "x"},
      {"install"},
      {"install", "a", "b"},
      {"install", "--json"},
      {"install", "tiny", "--component"},
      {"install", "tiny", "--connections"},
      {"update", "--component", "x"},
      {"remove"},
      {"remove", "a", "b"},
      {"verify", "--connections", "4"},
      {"-x"},
  };
  for (const auto& args : commands)
    grid.Compare("arguments", Tiny(), args);
  for (const std::string connections :
       {"0", "1", "16", "64", "65", "064", "1000", "1001", "10000x", "", "-1",
        " 1", "99999999999999999999999"}) {
    grid.Compare("connections " + connections, Tiny(),
                 {"install", "tiny", "--connections", connections});
    grid.Compare("connections " + connections, Tiny(),
                 {"update", "--connections", connections});
  }
  // `--model` for the other commands.
  const auto existing = PathBytes(grid.store() / "installed.json");
  const std::vector<std::vector<std::string>> lines = {
      {"gufo"},
      {"gufo", "serve"},
      {"gufo", "serve", "--model"},
      {"gufo", "serve", "--model", "tiny"},
      {"gufo", "serve", "-m", "tiny", "--model=tiny", "--model", "-m"},
      {"gufo", "chat", "--model=loom-fun/pkg"},
      {"gufo", "chat", "--model", "LOOM-FUN/PKG"},
      {"gufo", "chat", "--model", "solo"},
      {"gufo", "chat", "--model", "loom-fun/other"},
      {"gufo", "chat", "--model", "unknown/other"},
      {"gufo", "chat", "--model", "gone"},
      {"gufo", "chat", "--model", "Tiny"},
      {"gufo", "chat", "--model", "nothing"},
      {"gufo", "chat", "--model", existing},
      {"gufo", "chat", "--model=" + existing},
      {"gufo", "model", "--model", "solo"},
      {"gufo", "extension", "--model", "solo"},
      {"gufo", "help", "--model", "solo"},
      {"gufo", "chat", "--model=", "-m", ""},
      {"gufo", "chat", "--models", "solo"},
  };
  for (const auto& args : lines) {
    grid.CompareArguments("arguments", Tiny(), args);
    grid.CompareArguments("arguments", Resolvable(), args);
  }
  auto broken = Tiny();
  broken.builtin = "{";
  grid.CompareArguments("broken catalog", broken,
                        {"gufo", "chat", "--model", "nothing"});
}

void SizeGrid(Grid& grid) {
  for (const std::uint64_t size :
       {0ULL, 1ULL, 499999ULL, 500000ULL, 1500000ULL, 2500000ULL, 999499999ULL,
        999500000ULL, 999999999ULL, 1000000000ULL, 1049999999ULL, 1050000000ULL,
        1250000000ULL, 1350000000ULL, 4220000000ULL, 9999999999999ULL}) {
    const auto source = Source("o/s", kRevision);
    const auto sha = Sha("size");
    Files files;
    files.builtin =
        R"([{"name":"e","version":"1","models":[{"id":"s","provider":"p","components":[{"role":"w","option":"--model","install":"required","source":)" +
        source + R"(}]}],"lock":{"models":{"s":{"w":{"source":)" + source +
        R"(,"files":[{"path":"s.bin","sha256":")" + sha + R"(","size":)" +
        std::to_string(size) + "}]}}}}}]";
    grid.Compare("size " + std::to_string(size), files, {"list"});
    grid.Compare("size " + std::to_string(size), files, {"install", "s"});
  }
}

template<class F>
void Count(const char* name, F&& run) {
  const int before = g_cases;
  const auto start = std::chrono::steady_clock::now();
  run();
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start);
  std::cout << name << ": " << g_cases - before << " cases, " << ms.count()
            << " ms\n";
}
}  // namespace

namespace {
std::string GitBlobId(const std::string& content) {
  // Git's definition, computed here independently of both implementations.
  std::uint32_t h[5] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476,
                        0xc3d2e1f0};
  std::string message =
      "blob " + std::to_string(content.size()) + std::string(1, '\0') + content;
  const std::uint64_t bits = static_cast<std::uint64_t>(message.size()) * 8;
  message += static_cast<char>(0x80);
  while (message.size() % 64 != 56)
    message += '\0';
  for (int i = 7; i >= 0; --i)
    message += static_cast<char>((bits >> (i * 8)) & 0xff);
  const auto rotate = [](std::uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
  };
  for (std::size_t block = 0; block < message.size(); block += 64) {
    std::uint32_t w[80];
    for (int i = 0; i < 16; ++i)
      w[i] = static_cast<std::uint32_t>(
                 static_cast<unsigned char>(message[block + i * 4]))
                 << 24 |
             static_cast<std::uint32_t>(
                 static_cast<unsigned char>(message[block + i * 4 + 1]))
                 << 16 |
             static_cast<std::uint32_t>(
                 static_cast<unsigned char>(message[block + i * 4 + 2]))
                 << 8 |
             static_cast<unsigned char>(message[block + i * 4 + 3]);
    for (int i = 16; i < 80; ++i)
      w[i] = rotate(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; ++i) {
      std::uint32_t f = 0;
      std::uint32_t k = 0;
      if (i < 20) {
        f = (b & c) | (~b & d);
        k = 0x5a827999;
      } else if (i < 40) {
        f = b ^ c ^ d;
        k = 0x6ed9eba1;
      } else if (i < 60) {
        f = (b & c) | (b & d) | (c & d);
        k = 0x8f1bbcdc;
      } else {
        f = b ^ c ^ d;
        k = 0xca62c1d6;
      }
      const auto t = rotate(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = rotate(b, 30);
      b = a;
      a = t;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex;
  for (const auto word : h) {
    for (int i = 28; i >= 0; i -= 4)
      hex += kHex[(word >> i) & 15];
  }
  return hex;
}
}  // namespace

int main() {
  if (GitBlobId("") != "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391") {
    std::cerr << "FAIL: the test's Git blob ID\n";
    return 1;
  }
  const auto root =
      fs::temp_directory_path() /
      ("gufo-model-manager-test-" +
       std::to_string(std::hash<std::string>{}(PathBytes(fs::current_path()) +
                                               std::to_string(std::rand()))));
  fs::remove_all(root);
  fs::create_directories(root);
  {
    Grid grid(root);
    Count("BuiltinGrid", [&] { BuiltinGrid(grid); });
    Count("InstalledExtensionGrid", [&] { InstalledExtensionGrid(grid); });
    Count("InstalledGrid", [&] { InstalledGrid(grid); });
    Count("CommandGrid", [&] { CommandGrid(grid); });
    Count("HubGrid", [&] { HubGrid(grid); });
    Count("RegistryGrid", [&] { RegistryGrid(grid); });
    Count("ArgumentGrid", [&] { ArgumentGrid(grid); });
    Count("SizeGrid", [&] { SizeGrid(grid); });
  }
  std::error_code ignored;
  fs::remove_all(root, ignored);
  std::cout << g_cases << " cases, " << g_failures << " differences\n";
  if (g_failures != 0)
    return 1;
  std::cout << "PASS: model_manager_test\n";
  return 0;
}
