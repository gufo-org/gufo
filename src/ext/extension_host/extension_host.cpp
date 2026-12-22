#include "src/ext/extension_host/extension_host.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gufo/ext/model_source.hpp"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/version.hpp"
#include "src/ext/extension_host/extension_modules.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/module.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/process.hpp"
#include "src/platform/os/publish.hpp"

namespace gufo::cli {
std::string_view
BuiltinModelCatalog();  // generated with the extension registry
}

namespace gufo::ext::extension_host {
namespace {
namespace fs = std::filesystem;

void CopySource(const fs::path& from, const fs::path& to) {
  const auto source = fs::canonical(from);
  const auto target = fs::weakly_canonical(fs::absolute(to));
  for (auto parent = target;; parent = parent.parent_path()) {
    if (parent == source ||
        (fs::exists(parent) && fs::equivalent(parent, source)))
      throw std::runtime_error(
          "cannot copy an extension into its own source directory");
    if (parent == parent.root_path())
      break;
  }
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

json::Value StringArray(const std::vector<std::string>& items) {
  auto array = json::Value::array();
  for (const auto& item : items)
    array.push_back(item);
  return array;
}

// What a crate export sends to its sinks.
struct Answer {
  std::string text;
  std::string message;
  bool failed = false;
};

void Collect(std::string& out, bool& failed, const std::uint8_t* data,
             std::size_t len) noexcept {
  try {
    out.append(reinterpret_cast<const char*>(data), len);
  } catch (...) {
    failed = true;
  }
}

const GufoExtensionSink kText = [](void* context, const std::uint8_t* data,
                                   std::size_t len) noexcept {
  auto& answer = *static_cast<Answer*>(context);
  Collect(answer.text, answer.failed, data, len);
};

const GufoExtensionSink kMessage = [](void* context, const std::uint8_t* data,
                                      std::size_t len) noexcept {
  auto& answer = *static_cast<Answer*>(context);
  Collect(answer.message, answer.failed, data, len);
};

// The text of an answered export, or its error thrown.
std::string Answered(GufoExtensionStatus status, Answer& answer) {
  if (answer.failed)
    throw std::bad_alloc();
  Check(status, answer.message);
  return std::move(answer.text);
}

// download::Get of the Hub: the body of `url`, at most 64 MiB.
std::string HubGet(const GufoExtensionConfig* config, const std::string& url) {
  Answer answer;
  const auto status = gufo_model_hub_get(config, Bytes(url), 64ULL << 20U,
                                         kText, kMessage, &answer);
  return Answered(status, answer);
}

std::string HubEndpoint() {
  Answer answer;
  return Answered(gufo_model_hub_endpoint(kText, &answer), answer);
}

std::string HubEscape(std::string_view path) {
  Answer answer;
  return Answered(gufo_model_hub_escape(Bytes(path), kText, &answer), answer);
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
    : user_data_directory_(PathBytes(platform::UserDataDirectory())),
      user_cache_directory_(PathBytes(platform::UserCacheDirectory())) {
  config_.build_id = Bytes(extension_modules::HostBuildId());
  config_.api_version = Bytes(ext::RuntimeApiVersion());
  config_.os_name = Bytes(platform::HostOsName());
  config_.module_suffix = Bytes(platform::ModuleFileSuffix());
  config_.user_data_directory = Bytes(user_data_directory_);
  config_.builtin_models = Bytes(cli::BuiltinModelCatalog());
  config_.user_cache_directory = Bytes(user_cache_directory_);
}

void DisableModules() {
  extension_modules::Disable();
}

struct Host::State {
  const GufoExtensionConfig* config = nullptr;
  std::string message;
  std::vector<platform::FileLock> locks;
  std::unique_ptr<ext::Registry> builtins;
  GufoExtensionHost table{};

  // A std::exception becomes HOST_FAILED with its text; any other escapes
  // the noexcept callback and ends the process.
  template<class F>
  int Call(F&& call) {
    try {
      call();
      return GUFO_EXTENSION_HOST_OK;
    } catch (const std::exception& error) {
      message = error.what();
      return GUFO_EXTENSION_HOST_FAILED;
    }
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
        try {
          fs::create_directories(path);
          state.locks.push_back(
              platform::FileLock::Acquire((path / ".lock").string(), [&path] {
                std::cerr << "Waiting for another gufo process to finish in "
                          << PathBytes(path) << '\n';
              }));
        } catch (const std::system_error& error) {
          throw std::runtime_error("cannot write to " + PathBytes(path) + ": " +
                                   error.code().message());
        }
      });
    },
    .unlock_stores = [](void* context) noexcept -> int {
      auto& state = Of(context);
      return state.Call([&] { state.locks.clear(); });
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
        const auto endpoint = HubEndpoint();
        const auto* config = state.config;
        const ext::ModelSourceHub hub{
            .api =
                [&](std::string_view path) {
                  return HubGet(config, endpoint + "/api/" + std::string(path));
                },
            .file =
                [&](std::string_view repo, std::string_view revision,
                    std::string_view path) {
                  return HubGet(config, endpoint + "/" + std::string(repo) +
                                            "/resolve/" +
                                            std::string(revision) + "/" +
                                            HubEscape(path));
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
    .available_space = [](void* context, GufoExtensionBytes path,
                          std::uint64_t* bytes) noexcept -> int {
      return Of(context).Call(
          [&] { *bytes = fs::space(PathOf(Text(path))).available; });
    },
};
}  // namespace

Host::Host(const Config& config) : state_(std::make_unique<State>()) {
  state_->config = config.get();
  state_->table = kTable;
  state_->table.context = state_.get();
}

Host::~Host() = default;

const GufoExtensionHost* Host::get() const {
  return &state_->table;
}
}  // namespace gufo::ext::extension_host
