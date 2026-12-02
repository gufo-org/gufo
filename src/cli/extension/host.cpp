#include "src/cli/extension/host.hpp"

#include <gufo/http_client.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gufo/ext/model_source.hpp"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/version.hpp"
#include "src/cli/extension/modules.hpp"
#include "src/cli/extension/registry.hpp"
#include "src/cli/model/download.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json/cpp/json.hpp"
#include "src/core/platform/env.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/platform/module.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/platform/process.hpp"
#include "src/core/platform/publish.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::cli {
std::string_view
BuiltinModelCatalog();  // generated with the extension registry
}

namespace gufo::cli::extension_host {
namespace {
namespace fs = std::filesystem;
namespace download = model_download;

constexpr std::size_t kMaximumIndexBytes = 16U << 20U;

std::string Download(const std::string& url) {
  if (!url.starts_with("https://"))
    throw std::runtime_error(
        "the extension registry must be served over "
        "HTTPS: " +
        url);
  struct State {
    std::string body;
    std::uint16_t status = 0;
  } state;
  GufoHttpRequest request{};
  request.method = GUFO_HTTP_GET;
  request.url = {reinterpret_cast<const std::uint8_t*>(url.data()), url.size()};
  request.connect_timeout_ms = 15000;
  request.total_timeout_ms = 60000;
  request.max_body_bytes = kMaximumIndexBytes;
  request.flags = GUFO_HTTP_HTTPS_ONLY;
  request.max_redirects = 30;
  // Statuses from 400 fail before any body is delivered.
  request.head = [](void* context, const GufoHttpResponse* response) noexcept {
    static_cast<State*>(context)->status = response->status;
    return response->status >= 400 ? 1 : 0;
  };
  const GufoHttpBodySink append = [](void* context, const std::uint8_t* data,
                                     std::size_t len) noexcept {
    try {
      static_cast<State*>(context)->body.append(
          reinterpret_cast<const char*>(data), len);
      return 0;
    } catch (...) {
      return 1;
    }
  };
  std::uint16_t status = 0;
  const char* error = nullptr;
  const auto code = gufo_http_fetch(&request, append, &state, &status, &error);
  if (code != GUFO_HTTP_OK)
    throw std::runtime_error(
        "cannot fetch the extension registry " + url + ": " +
        (code == GUFO_HTTP_FAILED ? std::string(error)
         : state.status >= 400    ? "HTTP " + std::to_string(state.status)
                                  : std::string("out of memory")));
  return std::move(state.body);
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

void Send(GufoExtensionSink sink, void* context, std::string_view text) {
  sink(context, reinterpret_cast<const std::uint8_t*>(text.data()),
       text.size());
}

// The URL of one repository file at a revision, for hub_file and the
// ModelSourceHub file lambda.
std::string HubFileUrl(std::string_view repo, std::string_view revision,
                       std::string_view path) {
  return download::Endpoint() + "/" + std::string(repo) + "/resolve/" +
         std::string(revision) + "/" + download::EscapePath(path);
}

json::Value StringArray(const std::vector<std::string>& items) {
  auto array = json::Value::array();
  for (const auto& item : items)
    array.push_back(item);
  return array;
}
}  // namespace

GufoExtensionBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string_view Text(GufoExtensionBytes bytes) {
  return bytes.len == 0
             ? std::string_view()
             : std::string_view(reinterpret_cast<const char*>(bytes.data),
                                bytes.len);
}

fs::path PathOf(std::string_view bytes) {
  return fs::path(std::u8string(reinterpret_cast<const char8_t*>(bytes.data()),
                                bytes.size()));
}

std::string PathBytes(const fs::path& path) {
  const auto text = path.u8string();
  return {reinterpret_cast<const char*>(text.data()), text.size()};
}

void Check(GufoExtensionStatus status, const std::string& message) {
  switch (status) {
    case GUFO_EXTENSION_OK:
      return;
    case GUFO_EXTENSION_REJECTED:
      throw std::runtime_error(message);
    case GUFO_EXTENSION_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_EXTENSION_STOPPED:
    case GUFO_EXTENSION_INTERNAL:
      break;
  }
  throw std::runtime_error("internal error in gufo extension");
}

Config::Config()
    : user_data_directory_(PathBytes(platform::UserDataDirectory())) {
  config_.build_id = Bytes(extension_modules::HostBuildId());
  config_.api_version = Bytes(ext::RuntimeApiVersion());
  config_.os_name = Bytes(platform::HostOsName());
  config_.module_suffix = Bytes(platform::ModuleFileSuffix());
  config_.user_data_directory = Bytes(user_data_directory_);
  config_.builtin_models = Bytes(BuiltinModelCatalog());
}

struct Host::State {
  core::ffi::CallbackFailure failure;
  std::string message;
  std::vector<platform::FileLock> locks;
  std::vector<std::unique_ptr<crypto::Sha256Hasher>> hashers;
  std::unique_ptr<ext::Registry> builtins;
  GufoExtensionHost table{};

  // A std::exception becomes HOST_FAILED with its text; any other is kept
  // for Rethrow().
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

  const ext::Registry& Builtins() {
    if (!builtins) {
      builtins = std::make_unique<ext::Registry>();
      ext::RegisterBuiltExtensions(*builtins);
    }
    return *builtins;
  }
};

namespace {
using State = Host::State;

State& Of(void* context) {
  return *static_cast<State*>(context);
}

std::vector<std::string> Strings(const GufoExtensionBytes* items,
                                 std::size_t count) {
  std::vector<std::string> strings;
  for (const auto& item : std::span(items, count))
    strings.emplace_back(Text(item));
  return strings;
}

json::Value Parse(GufoExtensionBytes text) {
  return json::parse(Text(text));
}

constexpr GufoExtensionHost kTable{
    .context = nullptr,
    .message =
        [](void* context, GufoExtensionSink sink, void* sink_context) noexcept {
          Send(sink, sink_context, Of(context).message);
        },
    .write = [](void* context, int stream,
                GufoExtensionBytes text) noexcept -> int {
      return Of(context).Call([&] {
        const auto view = Text(text);
        (stream == 1 ? std::cout : std::cerr)
            .write(view.data(), static_cast<std::streamsize>(view.size()));
      });
    },
    .ask = [](void* context, GufoExtensionBytes prompt, GufoExtensionSink sink,
              void* sink_context) noexcept -> int {
      if (!platform::StdinIsTerminal())
        return GUFO_EXTENSION_HOST_NO_TERMINAL;
      return Of(context).Call([&] {
        std::cerr << Text(prompt) << std::flush;
        std::string answer;
        std::getline(std::cin, answer);
        Send(sink, sink_context, answer);
      });
    },
    .set_env = [](void* context, GufoExtensionBytes name,
                  GufoExtensionBytes value) noexcept -> int {
      return Of(context).Call([&] {
        const std::string key(Text(name));
        if (std::getenv(key.c_str()) == nullptr)
          (void)platform::SetEnv(key, Text(value));
      });
    },
    .canonical = [](void* context, GufoExtensionBytes path,
                    GufoExtensionSink sink,
                    void* sink_context) noexcept -> int {
      return Of(context).Call([&] {
        Send(sink, sink_context, PathBytes(fs::canonical(PathOf(Text(path)))));
      });
    },
    .copy_source = [](void* context, GufoExtensionBytes from,
                      GufoExtensionBytes to) noexcept -> int {
      return Of(context).Call(
          [&] { CopySource(PathOf(Text(from)), PathOf(Text(to))); });
    },
    .lock_store = [](void* context,
                     GufoExtensionBytes directory) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        const auto path = PathOf(Text(directory));
        fs::create_directories(path);
        state.locks.push_back(
            platform::FileLock::Acquire((path / ".lock").string()));
      });
    },
    .find_executable = [](void* context, GufoExtensionBytes name,
                          GufoExtensionSink sink,
                          void* sink_context) noexcept -> int {
      return Of(context).Call([&] {
        const auto found = platform::FindExecutable(Text(name));
        if (!found.empty())
          Send(sink, sink_context, PathBytes(found));
      });
    },
    .run = [](void* context, GufoExtensionBytes program,
              const GufoExtensionBytes* args, std::size_t count,
              std::int32_t* status, GufoExtensionSink sink,
              void* sink_context) noexcept -> int {
      return Of(context).Call([&] {
        const std::string name(Text(program));
        const auto arguments = Strings(args, count);
        std::string error;
        *status = platform::RunInherited(name.c_str(), arguments, &error);
        if (!error.empty())
          Send(sink, sink_context, error);
      });
    },
    .http_get = [](void* context, GufoExtensionBytes url,
                   GufoExtensionSink sink, void* sink_context) noexcept -> int {
      return Of(context).Call(
          [&] { Send(sink, sink_context, Download(std::string(Text(url)))); });
    },
    .sha256_begin = [](void* context, std::uint64_t* hasher) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        state.hashers.push_back(std::make_unique<crypto::Sha256Hasher>());
        *hasher = state.hashers.size() - 1;
      });
    },
    .sha256_update = [](void* context, std::uint64_t hasher,
                        GufoExtensionBytes data) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        state.hashers.at(hasher)->Update(std::span(data.data, data.len));
      });
    },
    .sha256_finish = [](void* context, std::uint64_t hasher,
                        GufoExtensionSink sink,
                        void* sink_context) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        auto& slot = state.hashers.at(hasher);
        Send(sink, sink_context, slot->FinishHex());
        slot.reset();
      });
    },
    .module_build_id = [](void* context, GufoExtensionBytes manifest,
                          GufoExtensionSink sink,
                          void* sink_context) noexcept -> int {
      return Of(context).Call([&] {
        Send(sink, sink_context,
             extension_modules::ModuleBuildId(Parse(manifest)));
      });
    },
    .builtin_extensions =
        [](void* context,
           int (*each)(void*, GufoExtensionBytes, GufoExtensionBytes),
           void* each_context) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        for (const auto& extension : state.Builtins().Extensions()) {
          if (each(each_context, Bytes(extension.name),
                   Bytes(extension.version)) != 0)
            break;
        }
      });
    },
    .check_conflicts_builtin = [](void* context, GufoExtensionBytes manifest,
                                  GufoExtensionBytes ignore) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        extension_modules::CheckConflicts(state.Builtins(), Parse(manifest),
                                          Text(ignore));
      });
    },
    .check_conflicts_installed = [](void* context, GufoExtensionBytes manifest,
                                    GufoExtensionBytes other) noexcept -> int {
      return Of(context).Call([&] {
        const auto parsed = Parse(manifest);
        extension_modules::CheckConflicts(parsed, Parse(other));
      });
    },
    .check_dependencies = [](void* context, GufoExtensionBytes manifest,
                             const GufoExtensionBytes* names, std::size_t count,
                             GufoExtensionBytes unavailable) noexcept -> int {
      return Of(context).Call([&] {
        const auto parsed = Parse(manifest);
        extension_modules::CheckDependencies(parsed, Strings(names, count),
                                             std::string(Text(unavailable)));
      });
    },
    .verify_module = [](void* context,
                        GufoExtensionBytes path) noexcept -> int {
      return Of(context).Call(
          [&] { extension_modules::Verify(PathOf(Text(path))); });
    },
    .hub_api = [](void* context, GufoExtensionBytes path, std::uint64_t limit,
                  GufoExtensionSink sink, void* sink_context) noexcept -> int {
      return Of(context).Call([&] {
        Send(sink, sink_context,
             download::Get(
                 download::Endpoint() + "/api/" + std::string(Text(path)),
                 limit));
      });
    },
    .hub_file = [](void* context, GufoExtensionBytes repo,
                   GufoExtensionBytes revision, GufoExtensionBytes path,
                   std::uint64_t limit, GufoExtensionSink sink,
                   void* sink_context) noexcept -> int {
      return Of(context).Call([&] {
        Send(sink, sink_context,
             download::Get(HubFileUrl(Text(repo), Text(revision), Text(path)),
                           limit));
      });
    },
    .fetch_models = [](void* context, const GufoModelItem* items,
                       std::size_t count, GufoExtensionBytes store,
                       std::uint32_t connections) noexcept -> int {
      return Of(context).Call([&] {
        std::cout << std::flush;
        std::vector<download::Item> list;
        for (const auto& item : std::span(items, count))
          list.push_back({std::string(Text(item.repo)),
                          std::string(Text(item.revision)),
                          std::string(Text(item.path)), item.size,
                          std::string(Text(item.sha256))});
        download::Options options;
        options.connections = connections;
        download::Fetch(list, PathOf(Text(store)), options);
      });
    },
    .clone_file = [](void* context, GufoExtensionBytes from,
                     GufoExtensionBytes to,
                     std::uint8_t* cloned) noexcept -> int {
      return Of(context).Call([&] {
        std::error_code ec;
        *cloned = platform::CloneFile(PathOf(Text(from)), PathOf(Text(to)), ec)
                      ? 1
                      : 0;
      });
    },
    .model_sources =
        [](void* context,
           int (*each)(void*, GufoExtensionBytes, GufoExtensionBytes),
           void* each_context) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        const auto& registry = state.Builtins();
        for (const auto& source : ext::ModelSources()) {
          std::string extension;
          for (const auto& provider : registry.Providers()) {
            if (provider.id == source.provider)
              extension = provider.extension;
          }
          if (each(each_context, Bytes(source.owner), Bytes(extension)) != 0)
            break;
        }
      });
    },
    .resolve_model_source = [](void* context, GufoExtensionBytes reference,
                               GufoExtensionSink sink,
                               void* sink_context) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] {
        std::cout << std::flush;
        const std::string name(Text(reference));
        const auto& registry = state.Builtins();
        const auto* source =
            ext::FindModelSource(name.substr(0, name.find('/')));
        if (source == nullptr || !source->resolve)
          throw std::runtime_error("no extension resolves " + name);
        const auto endpoint = download::Endpoint();
        const ext::ModelSourceHub hub{
            .api =
                [&](std::string_view path) {
                  return download::Get(endpoint + "/api/" + std::string(path));
                },
            .file =
                [&](std::string_view repo, std::string_view revision,
                    std::string_view path) {
                  return download::Get(HubFileUrl(repo, revision, path));
                },
        };
        const auto resolved = source->resolve(name, hub);
        auto model = json::Value::object();
        model["id"] = resolved.id;
        model["license"] = resolved.license;
        model["description"] = resolved.description;
        model["provider"] = source->provider;
        std::string extension;
        for (const auto& provider : registry.Providers()) {
          if (provider.id == source->provider)
            extension = provider.extension;
        }
        std::string version;
        for (const auto& built : registry.Extensions()) {
          if (built.name == extension)
            version = built.version;
        }
        model["extension"] = extension;
        model["extension_version"] = version;
        auto components = json::Value::array();
        for (const auto& component : resolved.components) {
          auto item = json::Value::object();
          item["role"] = component.role;
          item["option"] = component.option;
          item["repo"] = component.repo;
          item["revision"] = component.revision;
          item["entry"] = component.entry;
          item["include"] = StringArray(component.include);
          item["exclude"] = StringArray(component.exclude);
          components.push_back(std::move(item));
        }
        model["components"] = std::move(components);
        Send(sink, sink_context, model.dump());
      });
    },
    .registry_metadata = [](void* context, const GufoExtensionRelease* releases,
                            std::size_t count, GufoExtensionBytes cache,
                            int (*each)(void*, std::size_t, int,
                                        GufoExtensionBytes, GufoExtensionBytes),
                            void* each_context) noexcept -> int {
      return Of(context).Call([&] {
        namespace registry = extension_registry;
        std::vector<registry::Release> list;
        for (const auto& release : std::span(releases, count))
          list.push_back({std::string(Text(release.name)),
                          std::string(Text(release.version)),
                          std::string(Text(release.source)),
                          std::string(Text(release.revision)),
                          std::string(Text(release.digest))});
        const auto directory = PathOf(Text(cache));
        std::vector<std::future<registry::Metadata>> fetched;
        for (const auto& release : list)
          fetched.push_back(
              std::async(std::launch::async, [&directory, &release] {
                return registry::FetchMetadata(release, directory);
              }));
        for (std::size_t i = 0; i < list.size(); ++i) {
          int stop = 0;
          try {
            const auto metadata = fetched[i].get();
            stop = each(each_context, i, 0, Bytes(metadata.manifest.dump()),
                        Bytes(metadata.lock.dump()));
          } catch (const std::exception& error) {
            stop = each(each_context, i, 1, {}, Bytes(error.what()));
          }
          if (stop != 0)
            break;
        }
      });
    },
};
}  // namespace

Host::Host() : state_(std::make_unique<State>()) {
  state_->table = kTable;
  state_->table.context = state_.get();
}

Host::~Host() = default;

const GufoExtensionHost* Host::get() const {
  return &state_->table;
}

void Host::Rethrow() const {
  state_->failure.Rethrow();
}
}  // namespace gufo::cli::extension_host
