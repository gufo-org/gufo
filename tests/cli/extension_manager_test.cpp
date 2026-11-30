// The Rust `gufo extension` (src/core/extension_manager) against the frozen
// C++ it replaced (extension_manager_reference.*), in process, through the
// three production exports. Each case prepares the same temporary store,
// index and SDK for both, then compares stdout, stderr, the exit code and the
// store files; the store and registry readers are compared too. Unknown
// differences fail. The documented differences (a) and (d) are asserted on
// the crate alone; (b) and (e) need OS errors or Windows code pages.

#include "gufo/extension_manager.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "gufo/ext/version.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/env.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/platform/module.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/platform/process.hpp"
#include "src/core/platform/publish.hpp"
#include "src/core/rust/callback.hpp"
#include "tests/cli/extension_manager_reference.hpp"

namespace {
namespace fs = std::filesystem;
namespace ref = gufo::cli::extension_reference;
using gufo::json::Value;

const std::vector<std::pair<std::string, std::string>> kBuiltins = {
    {"zeta", "1.0.0"}, {"core", "2.0.0"}, {"alpha", "0.0.1"}};
const char* const kServed = "https://example.invalid/index.json";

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

// The callbacks the grids reach, as host.cpp implements them; the others
// fail, which shows up as a difference.
struct TestHost {
  gufo::core::ffi::CallbackFailure failure;
  std::string message;
  std::string out;
  std::string err;
  std::vector<gufo::platform::FileLock> locks;
  std::vector<std::unique_ptr<gufo::crypto::Sha256Hasher>> hashers;
  const std::map<std::string, std::string>* bodies = nullptr;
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

  int NotReached(const char* name) noexcept {
    message = std::string("test host: ") + name + " is not reached";
    return GUFO_EXTENSION_HOST_FAILED;
  }

  TestHost();
};

TestHost& Of(void* context) {
  return *static_cast<TestHost*>(context);
}

TestHost::TestHost() {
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
  table.ask = [](void*, GufoExtensionBytes, GufoExtensionSink, void*) -> int {
    return GUFO_EXTENSION_HOST_NO_TERMINAL;
  };
  table.set_env = [](void* context, GufoExtensionBytes name,
                     GufoExtensionBytes value) -> int {
    return Of(context).Call([&] {
      const auto key = Text(name);
      if (std::getenv(key.c_str()) == nullptr)
        (void)gufo::platform::SetEnv(key, Text(value));
    });
  };
  table.canonical = [](void* context, GufoExtensionBytes path,
                       GufoExtensionSink sink, void* sink_context) -> int {
    return Of(context).Call([&] {
      Send(sink, sink_context, PathBytes(fs::canonical(PathOf(Text(path)))));
    });
  };
  table.copy_source = [](void* context, GufoExtensionBytes,
                         GufoExtensionBytes) -> int {
    return Of(context).NotReached("copy_source");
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
  table.find_executable = [](void* context, GufoExtensionBytes name,
                             GufoExtensionSink sink,
                             void* sink_context) -> int {
    return Of(context).Call([&] {
      const auto found = gufo::platform::FindExecutable(Text(name));
      if (!found.empty())
        Send(sink, sink_context, PathBytes(found));
    });
  };
  table.run = [](void* context, GufoExtensionBytes, const GufoExtensionBytes*,
                 std::size_t, std::int32_t*, GufoExtensionSink,
                 void*) -> int { return Of(context).NotReached("run"); };
  table.http_get = [](void* context, GufoExtensionBytes url,
                      GufoExtensionSink sink, void* sink_context) -> int {
    auto& host = Of(context);
    return host.Call([&] {
      // registry.cpp Download's check, then the served bodies.
      const auto location = Text(url);
      if (!location.starts_with("https://"))
        throw std::runtime_error(
            "the extension registry must be served over HTTPS: " + location);
      const auto found = host.bodies->find(location);
      if (found == host.bodies->end())
        throw std::runtime_error("cannot fetch the extension registry " +
                                 location + ": not served");
      Send(sink, sink_context, found->second);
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
    Send(sink, sink_context, Of(context).hashers.at(hasher)->FinishHex());
    return GUFO_EXTENSION_HOST_OK;
  };
  table.module_build_id = [](void* context, GufoExtensionBytes manifest,
                             GufoExtensionSink sink,
                             void* sink_context) -> int {
    return Of(context).Call([&] {
      Send(sink, sink_context,
           ref::extension_modules::ModuleBuildId(
               gufo::json::parse(Text(manifest))));
    });
  };
  table.builtin_extensions =
      [](void*, int (*each)(void*, GufoExtensionBytes, GufoExtensionBytes),
         void* each_context) -> int {
    for (const auto& [name, version] : kBuiltins) {
      if (each(each_context, Bytes(name), Bytes(version)) != 0)
        break;
    }
    return GUFO_EXTENSION_HOST_OK;
  };
  table.check_conflicts_builtin = [](void* context, GufoExtensionBytes,
                                     GufoExtensionBytes) -> int {
    return Of(context).NotReached("check_conflicts_builtin");
  };
  table.check_conflicts_installed = [](void* context, GufoExtensionBytes,
                                       GufoExtensionBytes) -> int {
    return Of(context).NotReached("check_conflicts_installed");
  };
  table.check_dependencies = [](void* context, GufoExtensionBytes,
                                const GufoExtensionBytes*, std::size_t,
                                GufoExtensionBytes) -> int {
    return Of(context).NotReached("check_dependencies");
  };
  table.verify_module = [](void* context, GufoExtensionBytes) -> int {
    return Of(context).NotReached("verify_module");
  };
}

struct Config {
  std::string user_data = PathBytes(gufo::platform::UserDataDirectory());
  GufoExtensionConfig config{
      Bytes(ref::extension_modules::HostBuildId()),
      Bytes(gufo::ext::RuntimeApiVersion()),
      Bytes(gufo::platform::HostOsName()),
      Bytes(gufo::platform::ModuleFileSuffix()),
      Bytes(user_data),
  };
};

struct Outcome {
  int exit = 0;
  std::string out;
  std::string err;
  std::string state;
  bool operator==(const Outcome&) const = default;
};

std::ostream& operator<<(std::ostream& out, const Outcome& outcome) {
  return out << "exit " << outcome.exit << "\n--- stdout\n"
             << outcome.out << "\n--- stderr\n"
             << outcome.err << "\n--- store\n"
             << outcome.state << "\n";
}

// The files of one case.
struct Files {
  std::optional<std::string> index;
  std::optional<std::string> installed;
  // name, extension.json, whether a module is built for it
  std::vector<std::tuple<std::string, std::string, bool>> sources;
  std::optional<std::string> sdk;  // sdk.json
};

class Grid {
public:
  explicit Grid(fs::path root)
      : root_(std::move(root)), store_(root_ / "store"), sdk_(root_ / "sdk") {
    downloads_[kServed] = R"({"schema":1,"extensions":{}})";
    ref::SetBuiltins(kBuiltins);
    UseStore(store_);
    (void)gufo::platform::SetEnv("GUFO_SDK_DIR", PathBytes(sdk_));
    UseIndex(PathBytes(root_ / "index.json"));
  }

  const fs::path& root() const { return root_; }
  const fs::path& store() const { return store_; }
  const fs::path& sdk() const { return sdk_; }

  void UseStore(const fs::path& store) {
    store_ = store;
    prepared_.reset();
    store_dirty_ = true;
    (void)gufo::platform::SetEnv("GUFO_EXTENSIONS_DIR", PathBytes(store));
  }

  void UseIndex(const std::string& location) {
    (void)gufo::platform::SetEnv("GUFO_EXTENSION_REGISTRY", location);
  }

  void Serve(const std::string& body) {
    downloads_[kServed] = body;
    ref::SetDownloads(downloads_);
  }

  void Prepare(const Files& files) {
    (void)gufo::platform::UnsetEnv("GUFO_TEST_EXTENSION_ENV");
    const bool full = !prepared_;
    if (full || prepared_->index != files.index) {
      if (files.index)
        WriteFile(root_ / "index.json", *files.index);
      else
        fs::remove(root_ / "index.json");
    }
    if (full || store_dirty_ || prepared_->sources != files.sources ||
        (!files.installed && files.sources.empty())) {
      fs::remove_all(store_);
      if (files.installed)
        WriteFile(store_ / "installed.json", *files.installed);
      for (const auto& [name, manifest, built] : files.sources) {
        WriteFile(store_ / name / "source" / "extension.json", manifest);
        if (built)
          WriteFile(store_ / name / "modules" /
                        (ref::extension_modules::ModuleBuildId(
                             gufo::json::parse(manifest)) +
                         std::string(gufo::platform::ModuleFileSuffix())),
                    "module");
      }
      store_dirty_ = false;
    } else if (prepared_->installed != files.installed) {
      if (files.installed)
        WriteFile(store_ / "installed.json", *files.installed);
      else
        fs::remove(store_ / "installed.json");
    }
    if (full || prepared_->sdk != files.sdk) {
      fs::remove_all(sdk_);
      if (files.sdk)
        WriteFile(sdk_ / "sdk.json", *files.sdk);
    }
    prepared_ = files;
    ref::SetDownloads(downloads_);
  }

  std::string State() const {
    std::string state;
    std::error_code ec;
    if (!fs::exists(store_, ec))
      return "<no store>";
    std::vector<std::string> names;
    for (const auto& entry : fs::directory_iterator(store_))
      names.push_back(PathBytes(entry.path().filename()));
    std::ranges::sort(names);
    for (const auto& name : names)
      state += name + "\n";
    const auto installed = store_ / "installed.json";
    return state + (fs::exists(installed) ? ReadFile(installed) : "");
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
    outcome.exit = ref::RunExtension(argv);
    std::cout.rdbuf(cout);
    std::cerr.rdbuf(cerr);
    outcome.out = out.str();
    outcome.err = err.str();
    outcome.state = State();
    return outcome;
  }

  Outcome Crate(const std::vector<std::string>& args) {
    std::vector<GufoExtensionBytes> argv;
    for (const auto& arg : args)
      argv.push_back(Bytes(arg));
    Outcome outcome;
    {
      TestHost host;
      host.bodies = &downloads_;
      const Config config;
      std::int32_t code = -1;
      const auto status = gufo_extension_run(
          argv.data(), argv.size(), &config.config, &host.table, &code);
      host.failure.Rethrow();
      outcome.exit = status == GUFO_EXTENSION_OK ? code : 100 + status;
      outcome.out = host.out;
      outcome.err = host.err;
    }
    outcome.state = State();
    return outcome;
  }

  // installed.json through both readers.
  std::string ReferenceStore() {
    fs::path directory;
    try {
      const auto installed = ref::extension_store::ReadStore(directory);
      std::string text = PathBytes(directory) + "\n";
      for (const auto& item : installed)
        text += item.name + "|" + item.version + "|" + item.source.kind + "|" +
                item.source.location + "|" + item.source.revision + "|" +
                item.digest + "|" + (item.replace_builtin ? "1" : "0") + "\n";
      return text;
    } catch (const std::exception& error) {
      return PathBytes(directory) + "\nthrow " + error.what();
    }
  }

  std::string CrateStore() {
    struct Reader {
      std::string directory;
      std::string text;
      std::string message;
    } reader;
    const Config config;
    const auto status = gufo_extension_store_read(
        &config.config,
        [](void* context, GufoExtensionBytes path) -> int {
          static_cast<Reader*>(context)->directory = Text(path);
          return 0;
        },
        [](void* context, const GufoExtensionInstalled* item) -> int {
          static_cast<Reader*>(context)->text +=
              Text(item->name) + "|" + Text(item->version) + "|" +
              Text(item->kind) + "|" + Text(item->location) + "|" +
              Text(item->revision) + "|" + Text(item->digest) + "|" +
              (item->replace_builtin ? "1" : "0") + "\n";
          return 0;
        },
        [](void* context, const std::uint8_t* data, std::size_t len) {
          static_cast<Reader*>(context)->message =
              Text(GufoExtensionBytes{data, len});
        },
        &reader);
    if (status == GUFO_EXTENSION_REJECTED)
      return reader.directory + "\nthrow " + reader.message;
    if (status != GUFO_EXTENSION_OK)
      return "status " + std::to_string(status);
    return reader.directory + "\n" + reader.text;
  }

  static std::string Release(const std::string& name,
                             const std::string& version,
                             const std::string& source,
                             const std::string& revision,
                             const std::string& digest) {
    return name + "," + version + "," + source + "," + revision + "," + digest;
  }

  std::string ReferenceRegistry() {
    try {
      std::string text;
      for (const auto& listing : ref::extension_registry::List()) {
        text += listing.name + "|" + listing.description + "|";
        if (const auto& release = listing.release)
          text += Release(release->name, release->version, release->source,
                          release->revision, release->digest);
        text += "|" + listing.reason + "\n";
      }
      return text;
    } catch (const std::exception& error) {
      return std::string("throw ") + error.what();
    }
  }

  std::string CrateRegistry() {
    struct Lister {
      std::string text;
      std::string message;
    } lister;
    TestHost host;
    host.bodies = &downloads_;
    const Config config;
    const auto status = gufo_extension_registry_list(
        &config.config, &host.table,
        [](void* context, const GufoExtensionListing* item) -> int {
          auto& text = static_cast<Lister*>(context)->text;
          text += Text(item->name) + "|" + Text(item->description) + "|";
          if (const auto* release = item->release)
            text += Release(Text(release->name), Text(release->version),
                            Text(release->source), Text(release->revision),
                            Text(release->digest));
          text += "|" + Text(item->reason) + "\n";
          return 0;
        },
        [](void* context, const std::uint8_t* data, std::size_t len) {
          static_cast<Lister*>(context)->message =
              Text(GufoExtensionBytes{data, len});
        },
        &lister);
    host.failure.Rethrow();
    if (status == GUFO_EXTENSION_REJECTED)
      return "throw " + lister.message;
    if (status != GUFO_EXTENSION_OK)
      return "status " + std::to_string(status);
    return lister.text;
  }

  void Compare(const std::string& label, const Files& files,
               const std::vector<std::string>& args) {
    ++g_cases;
    Prepare(files);
    const auto expected = Reference(args);
    // Only remove changes the store the grids prepare.
    const bool mutates_store = !args.empty() && args[0] == "remove";
    if (mutates_store) {
      store_dirty_ = true;
      Prepare(files);
    }
    (void)gufo::platform::UnsetEnv("GUFO_TEST_EXTENSION_ENV");
    const auto actual = Crate(args);
    if (mutates_store)
      store_dirty_ = true;
    if (expected == actual)
      return;
    std::ostringstream what;
    what << label << ": gufo extension";
    for (const auto& arg : args)
      what << " [" << arg << "]";
    what << "\n=== C++\n" << expected << "=== Rust\n" << actual;
    Fail(what.str());
  }

  void CompareStore(const std::string& label, const Files& files) {
    ++g_cases;
    Prepare(files);
    const auto expected = ReferenceStore();
    const auto actual = CrateStore();
    if (expected != actual)
      Fail(label + ": store read\n=== C++\n" + expected + "\n=== Rust\n" +
           actual);
  }

  void CompareRegistry(const std::string& label, const Files& files) {
    ++g_cases;
    Prepare(files);
    const auto expected = ReferenceRegistry();
    const auto actual = CrateRegistry();
    if (expected != actual)
      Fail(label + ": registry list\n=== C++\n" + expected + "\n=== Rust\n" +
           actual);
  }

private:
  fs::path root_;
  fs::path store_;
  fs::path sdk_;
  std::optional<Files> prepared_;
  bool store_dirty_ = true;
  std::map<std::string, std::string> downloads_;
};

std::string Lower(std::string text) {
  for (auto& c : text)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

// The host's series at revision 0: compatible with this gufo.
std::string Series() {
  const std::string api(gufo::ext::RuntimeApiVersion());
  return api.substr(0, api.rfind('.')) + ".0";
}

std::string Index() {
  const auto platform = Lower(gufo::platform::HostOsName());
  const auto api = ">= " + Series();
  return R"({"schema":1,"extensions":{
 "alpha":{"source":"https://example.invalid/alpha.git","description":"Alpha \"quoted\" é","releases":[
  {"version":"0.1.0","revision":"r1","digest":"sha256:d1","api_version":")" +
         api + R"(","platforms":[")" + platform + R"("]},
  {"version":"0.2.0","revision":"r2","digest":"d2","api_version":")" +
         api + R"(","platforms":["other",")" + platform + R"("]},
  {"version":"0.2.0","revision":"r2b","digest":"d2b","api_version":")" +
         api + R"(","platforms":[")" + platform + R"("]}]},
 "beta":{"source":"https://example.invalid/beta.git","releases":[{"version":"1.0.0","api_version":">= 99.0.0","platforms":[")" +
         platform + R"("]}]},
 "gamma":{"description":"no releases"}}})";
}

const char* const kInstalled = R"({"schema":1,"extensions":[
 {"name":"alpha","version":"0.1.0","source":{"kind":"registry","location":"https://example.invalid/alpha.git","revision":"r1"},"digest":"d1","replace_builtin":false},
 {"name":"local","version":"1.2.3","source":{"kind":"path","location":"/src/local","revision":""},"digest":"0123456789abcdef","replace_builtin":true},
 {"name":"core","version":"2.1.0","source":{"kind":"git","location":"https://example.invalid/core.git","revision":"abc"},"digest":"e","replace_builtin":true}]}
)";

Files Fixture() {
  Files files;
  files.index = Index();
  files.installed = kInstalled;
  files.sources = {
      {"alpha", R"({"name":"alpha","version":"0.1.0"})", true},
      {"local", R"({"name":"local","depends":["base"]})", false},
  };
  return files;
}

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

void IndexGrid(Grid& grid) {
  const auto index = Index();
  for (const auto& [label, text] : Mutations(index)) {
    auto files = Fixture();
    files.index = text;
    grid.Compare("index " + label, files, {"list", "--json"});
    grid.Compare("index " + label, files, {"install", "alpha"});
    grid.CompareRegistry("index " + label, files);
  }
  // Text output for the truncations only: it shares the JSON rows.
  for (std::size_t end = 0; end < index.size(); end += 7) {
    auto files = Fixture();
    files.index = index.substr(0, end);
    grid.Compare("index truncate " + std::to_string(end), files, {"list"});
  }
}

void InstalledGrid(Grid& grid) {
  for (const auto& [label, text] : Mutations(kInstalled)) {
    auto files = Fixture();
    files.installed = text;
    grid.Compare("installed " + label, files, {"list", "--json"});
    grid.Compare("installed " + label, files, {"remove", "local"});
    grid.CompareStore("installed " + label, files);
  }
  const std::string installed = kInstalled;
  for (std::size_t end = 0; end < installed.size(); end += 7) {
    auto files = Fixture();
    files.installed = installed.substr(0, end);
    grid.Compare("installed truncate " + std::to_string(end), files, {"list"});
  }
}

void SchemaGrid(Grid& grid) {
  for (const std::string schema :
       {"1", "1.0", "1e0", "\"1\"", "2", "1.5", "-1", "0", "true", "null",
        "18446744073709551616", ""}) {
    const auto member = schema.empty() ? "" : R"("schema":)" + schema + ",";
    auto files = Fixture();
    files.index = "{" + member + R"("extensions":{"alpha":{}}})";
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"list"}, {"list", "--json"}, {"install", "alpha"}})
      grid.Compare("index schema " + schema, files, args);
    grid.CompareRegistry("index schema " + schema, files);
    files = Fixture();
    files.installed = "{" + member + R"("extensions":[{"name":"x"}]})";
    for (const auto& args :
         std::vector<std::vector<std::string>>{{"list"}, {"remove", "x"}})
      grid.Compare("installed schema " + schema, files, args);
    grid.CompareStore("installed schema " + schema, files);
  }
  for (const std::string extensions :
       {R"("extensions":[])", R"("extensions":"x")", R"("extensions":null)",
        "\"other\":{}"}) {
    auto files = Fixture();
    files.index = R"({"schema":1,)" + extensions + "}";
    grid.Compare("index " + extensions, files, {"list", "--json"});
    grid.CompareRegistry("index " + extensions, files);
    files = Fixture();
    files.installed = R"({"schema":1,)" + extensions + "}";
    grid.Compare("installed " + extensions, files, {"list", "--json"});
    grid.CompareStore("installed " + extensions, files);
  }
}

void EntryGrid(Grid& grid) {
  const auto platform = Lower(gufo::platform::HostOsName());
  const auto series = Series();
  const std::string api(gufo::ext::RuntimeApiVersion());
  const auto major = series.substr(0, series.find('.'));
  const auto minor = series.substr(series.find('.') + 1,
                                   series.rfind('.') - series.find('.') - 1);
  const auto release =
      [&](const std::string& version, const std::string& requirement,
          const std::string& platforms, const std::string& extra = {}) {
        return R"({"version":")" + version + R"(","revision":"rev-)" + version +
               R"(","api_version":")" + requirement + R"(","platforms":)" +
               platforms + extra + "}";
      };
  const auto on = "[\"" + platform + "\"]";
  const std::vector<std::string> requirements = {
      ">= " + series,
      ">= " + api,
      ">=" + series,
      ">=  " + series,
      ">= " + major + "." + minor,
      ">= 0" + major + ".0" + minor + ".00",
      ">= " + major + "." + std::to_string(std::stoi(minor) + 1) + ".0",
      ">= " + major + "." + minor + ".999",
      ">= " + std::to_string(std::stoi(major) + 1) + "." + minor + ".0",
      "<= " + series,
      "",
      ">= x.y.z",
  };
  const std::vector<std::string> versions = {
      "1.0.0", "0.10.0", "0.9.9", "01.0.0", "1.0", "1.0.0.0", "", "x", "1.0.0 ",
  };
  const std::vector<std::string> platforms = {
      on,
      "[]",
      "\"" + platform + "\"",
      "null",
      "[1,\"" + platform + "\"]",
      "[\"" + platform + "x\"]",
      "[\"" + Lower(platform) + "\",\"other\"]"};
  std::vector<std::string> entries;
  for (const auto& requirement : requirements)
    entries.push_back(R"({"releases":[)" + release("1.0.0", requirement, on) +
                      "]}");
  for (const auto& version : versions)
    entries.push_back(R"({"source":"https://s","releases":[)" +
                      release(version, ">= " + series, on) + "," +
                      release("0.5.0", ">= " + series, on) + "]}");
  for (const auto& list : platforms)
    entries.push_back(R"({"releases":[)" +
                      release("1.0.0", ">= " + series, list) + "]}");
  for (const std::string digest :
       {"sha256:abc", "abc", "sha256:", "SHA256:abc", "sha256:sha256:abc"})
    entries.push_back(
        R"({"releases":[)" +
        release("1.0.0", ">= " + series, on, R"(,"digest":")" + digest + "\"") +
        "]}");
  for (
      const std::string& other : std::vector<std::string>{
          R"({"releases":{}})", R"({"releases":"x"})",
          R"({"releases":[1,"x",null]})", R"([])", R"("text")", R"(1)",
          R"(null)", R"({})",
          R"({"releases":[{"version":"2.0.0"},{"version":"1.0.0","api_version":">= )" +
              series + R"(","platforms":)" + on + "}]}",
          R"({"description":3,"source":4,"releases":[)" +
              release("1.0.0", ">= " + series, on, R"(,"revision":5)") + "]}"})
    entries.push_back(other);
  int number = 0;
  for (const auto& entry : entries) {
    auto files = Fixture();
    files.index = R"({"schema":1,"extensions":{"x":)" + entry +
                  R"(,"core":{"releases":[]}}})";
    const auto label = "entry " + std::to_string(number++) + " " + entry;
    for (const auto& args :
         std::vector<std::vector<std::string>>{{"list"},
                                               {"list", "--json"},
                                               {"install", "x"},
                                               {"install", "x@1.0.0"},
                                               {"install", "x@0.5.0"},
                                               {"install", "y"}})
      grid.Compare(label, files, args);
    grid.CompareRegistry(label, files);
  }
}

void InstalledEntryGrid(Grid& grid) {
  const std::vector<std::string> strings = {
      "plain",    "quote \\\" here", "tab\\there", "ctl \\u0001 \\u001f",
      "é ü 日本", "back\\\\slash",   "",           "line\\nbreak",
      "\\u007f"};
  const std::vector<std::string> kinds = {"path", "git", "registry", "",
                                          "other"};
  int number = 0;
  for (const auto& text : strings) {
    for (const auto& kind : kinds) {
      for (const std::string revision : {"", "rev"}) {
        auto files = Fixture();
        files.installed =
            R"({"schema":1,"extensions":[{"name":"n )" + text +
            R"(","version":"v )" + text + R"(","source":{"kind":")" + kind +
            R"(","location":"loc )" + text + R"(","revision":")" + revision +
            R"("},"digest":"0123456789abcdef )" + text +
            R"(","replace_builtin":true},{"name":"zeta","version":"9.0.0"}]})";
        const auto label = "installed entry " + std::to_string(number++);
        for (const auto& args : std::vector<std::vector<std::string>>{
                 {"list"}, {"list", "--json"}, {"remove", "zeta"}})
          grid.Compare(label, files, args);
        grid.CompareStore(label, files);
      }
    }
  }
  for (const std::string entry :
       {R"({"name":"a","replace_builtin":1})",
        R"({"name":"a","replace_builtin":"true"})",
        R"({"name":"a","source":"x"})", R"({"name":"a","source":{"kind":1}})",
        R"("a")", R"(null)", R"({"name":"a"},{"name":"a","version":"2.0.0"})",
        R"({"name":"core","version":"3.0.0"})",
        R"({"name":"alpha","version":"0.0.1"})"}) {
    auto files = Fixture();
    files.installed = R"({"schema":1,"extensions":[)" + entry + "]}";
    const auto label = "installed entry " + entry;
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"list"}, {"list", "--json"}, {"remove", "a"}, {"update", "a"}})
      grid.Compare(label, files, args);
    grid.CompareStore(label, files);
  }
}

void ArgumentGrid(Grid& grid) {
  const auto previous = fs::current_path();
  fs::create_directories(grid.root() / "list");
  fs::create_directories(grid.root() / "source dir");
  fs::current_path(grid.root());
  const auto source = PathBytes(grid.root() / "source dir");
  const std::vector<std::vector<std::string>> grid_args = {
      {},
      {"--help"},
      {"-h"},
      {"--help", "x"},
      {"-h", "--json"},
      {""},
      {"bogus"},
      {"LIST"},
      {"install"},
      {"install", ""},
      {"install", "--yes"},
      {"install", "--replace-builtin"},
      {"install", "a", "b"},
      {"install", "-x"},
      {"install", "--yes", "-"},
      {"install", "a", "--bad"},
      {"install", "", "alpha"},
      {"install", "--yes", "alpha"},
      {"install", "alpha", "--yes", "--replace-builtin"},
      {"install", "alpha@0.1.0"},
      {"install", "alpha@0.1"},
      {"install", "alpha@0.1.0.1"},
      {"install", "alpha@9.9.9"},
      {"install", "alpha@"},
      {"install", "alpha@0.1.0\n"},
      {"install", "alpha\n"},
      {"install", "\nalpha"},
      {"install", "missing"},
      {"install", "Alpha"},
      {"install", "_alpha"},
      {"install", "a-b"},
      {"install", "beta"},
      {"install", "gamma"},
      {"install", "list"},
      {"install", "update"},
      {"install", "remove"},
      {"install", "install"},
      {"install", "https://h/r"},
      {"install", "https://h/r@"},
      {"install", "https://h/r@v"},
      {"install", "https://h@x/r@v"},
      {"install", "git@"},
      {"install", "git@h"},
      {"install", "git@@v"},
      {"install", "git@h:r@v"},
      {"install", "gitx@h:r@v"},
      {"install", "ssh://h/r@v"},
      {"install", "file:///r@v"},
      {"install", "http://h@v"},
      {"install", "HTTPS://h/r@v"},
      {"install", source},
      {"install", source, "--replace-builtin"},
      {"install", "source dir"},
      {"install", "@1.2.3"},
      {"install", "a@1.2.3@"},
      {"install", "a@1.2.3", "--yes"},
      {"list"},
      {"list", "x"},
      {"list", "--json", "x"},
      {"list", "--JSON"},
      {"list", "--json", "--json"},
      {"update"},
      {"update", "alpha"},
      {"update", "local"},
      {"update", "core"},
      {"update", "missing"},
      {"update", "alpha", "missing"},
      {"update", "--json"},
      {"remove"},
      {"remove", "a", "b"},
      {"remove", "missing"},
      {"remove", "--yes"},
      {"remove", "alpha"},
      {"remove", "local"},
      {"remove", ""},
  };
  for (const auto& args : grid_args) {
    grid.Compare("arguments", Fixture(), args);
    auto empty = Fixture();
    empty.installed.reset();
    empty.sources.clear();
    grid.Compare("arguments without a store", empty, args);
  }
  fs::current_path(previous);
}

void SdkGrid(Grid& grid) {
  const auto existing = PathBytes(grid.root() / "tool");
  WriteFile(grid.root() / "tool", "");
  fs::create_directories(grid.root() / "source dir");
  const auto source = PathBytes(grid.root() / "source dir");
  const std::string id(ref::extension_modules::HostBuildId());
  const std::vector<std::string> sdks = {
      R"({"build_id":"other"})",
      "{",
      "[]",
      R"({"build_id":")" + id +
          R"(","cmake":"/missing/cmake","generator":"Ninja","make_program":"/missing/ninja","compilers":{"c":"/missing/cc","cxx":"","hip":")" +
          existing +
          R"("},"hip_device_lib_path":"/missing/rocm","dependencies":["/missing/dep","",3,")" +
          existing + R"("],"environment":{"GUFO_TEST_EXTENSION_ENV":"set"}})",
      R"({"build_id":")" + id + R"(","cmake":")" + existing +
          R"(","generator":"Unix Makefiles","compilers":[],"dependencies":{}})",
      R"({"build_id":")" + id + R"(","cmake":")" + existing +
          R"(","generator":"Ninja","make_program":")" + existing + R"("})",
  };
  for (std::size_t number = 0; number < sdks.size(); ++number) {
    auto files = Fixture();
    files.sdk = sdks[number];
    const auto label = "sdk " + std::to_string(number);
    // With every tool present, only Confirm stops a command before it
    // fetches or builds.
    const bool complete = number >= 4;
    std::vector<std::vector<std::string>> commands = {
        {"install", source}, {"install", "https://h/r@v"}};
    if (!complete)
      commands.insert(commands.end(), {{"install", "alpha"},
                                       {"update"},
                                       {"update", "local"},
                                       {"install", source, "--yes"}});
    for (const auto& args : commands)
      grid.Compare(label, files, args);
  }
  auto files = Fixture();
  grid.Compare("no sdk", files, {"install", source});
}

// (a) A version part above 2^31-1 is malformed; C++ overflowed its int.
void Overflow(Grid& grid) {
  const auto platform = Lower(gufo::platform::HostOsName());
  const auto series = Series();
  auto files = Fixture();
  files.index =
      R"({"schema":1,"extensions":{"x":{"releases":[{"version":"1.0.0","api_version":">= )" +
      series.substr(0, series.rfind('.')) + R"(.4294967296","platforms":[")" +
      platform + R"("]}]}}})";
  grid.Prepare(files);
  const auto outcome = grid.Crate({"install", "x"});
  ++g_cases;
  if (outcome.err.find("Error: no reviewed x release supports") != 0)
    Fail("(a) overflowing API revision:\n" + outcome.err);
}

// (d) A non-UTF-8 store path is written with U+FFFD in list --json, and a
// non-UTF-8 local source is refused.
void NonUtf8(Grid& grid) {
  const auto raw = PathBytes(grid.root()) + "/st\xff";
  const fs::path store(raw);
  std::error_code ec;
  fs::create_directories(store, ec);
  if (ec || PathBytes(store) != raw) {
    std::cout << "NOTE: non-UTF-8 paths are not native here; (d) skipped\n";
    return;
  }
  const auto previous = grid.store();
  grid.UseStore(store);
  grid.Prepare({});
  const auto listing = grid.Crate({"list", "--json"});
  ++g_cases;
  const auto replaced = PathBytes(grid.root()) + "/st\xef\xbf\xbd";
  if (listing.out.find("\"store\":\"" + replaced + "\"") == std::string::npos)
    Fail("(d) store path:\n" + listing.out);
  try {
    (void)gufo::json::parse(listing.out);
  } catch (const std::exception& error) {
    Fail(std::string("(d) list --json is not JSON: ") + error.what());
  }
  grid.UseStore(previous);
  const auto source = grid.root() / fs::path(std::string("src\xff"));
  fs::create_directories(source);
  grid.Prepare(Fixture());
  const auto canonical = PathBytes(fs::canonical(source));
  const auto refused = grid.Crate({"install", PathBytes(source)});
  ++g_cases;
  if (refused.err != "Error: cannot install from " + canonical +
                         ": the source is not UTF-8\n" ||
      refused.exit != 1)
    Fail("(d) non-UTF-8 source:\n" + refused.err);
}
}  // namespace

namespace {
template<class F>
void Count(const char* grid, F&& run) {
  const auto before = g_cases;
  run();
  std::cout << grid << ": " << g_cases - before << " cases\n";
}
}  // namespace

int main() {
  const auto root =
      fs::temp_directory_path() /
      ("gufo-extension-manager-test-" + std::to_string(std::random_device()()));
  fs::create_directories(root);
  {
    Grid grid(root);
    // A local index and an HTTPS one, served without a network.
    Count("IndexGrid", [&] { IndexGrid(grid); });
    grid.UseIndex(kServed);
    grid.Serve(Index());
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"list"}, {"list", "--json"}, {"install", "alpha"}})
      grid.Compare("served index", Fixture(), args);
    grid.CompareRegistry("served index", Fixture());
    grid.UseIndex("http://example.invalid/index.json");
    grid.Compare("plain HTTP index", Fixture(), {"list"});
    grid.CompareRegistry("plain HTTP index", Fixture());
    grid.UseIndex(PathBytes(root / "index.json"));
    Count("InstalledGrid", [&] { InstalledGrid(grid); });
    Count("SchemaGrid", [&] { SchemaGrid(grid); });
    Count("EntryGrid", [&] { EntryGrid(grid); });
    Count("InstalledEntryGrid", [&] { InstalledEntryGrid(grid); });
    Count("ArgumentGrid", [&] { ArgumentGrid(grid); });
    Count("SdkGrid", [&] { SdkGrid(grid); });
    Count("Overflow", [&] { Overflow(grid); });
    Count("NonUtf8", [&] { NonUtf8(grid); });
  }
  std::error_code ignored;
  fs::remove_all(root, ignored);
  std::cout << g_cases << " cases, " << g_failures << " differences\n";
  if (g_failures != 0)
    return 1;
  std::cout << "PASS: extension_manager_test\n";
  return 0;
}
