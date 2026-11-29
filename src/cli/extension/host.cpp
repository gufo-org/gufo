#include "src/cli/extension/host.hpp"

#include <curl/curl.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/version.hpp"
#include "src/cli/extension/modules.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/env.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/platform/module.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/platform/process.hpp"
#include "src/core/platform/publish.hpp"
#include "src/core/rust/callback.hpp"

namespace gufo::cli::extension_host {
namespace {
namespace fs = std::filesystem;

constexpr std::size_t kMaximumIndexBytes = 16U << 20U;

std::size_t Append(char* data, std::size_t size, std::size_t count,
                   void* output) {
  auto* text = static_cast<std::string*>(output);
  if (text->size() + size * count > kMaximumIndexBytes)
    return 0;
  text->append(data, size * count);
  return size * count;
}

std::string Download(const std::string& url) {
  if (!url.starts_with("https://"))
    throw std::runtime_error(
        "the extension registry must be served over "
        "HTTPS: " +
        url);
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
      curl_easy_init(), curl_easy_cleanup);
  if (!curl)
    throw std::runtime_error("cannot initialize libcurl");
  std::string body;
  std::array<char, CURL_ERROR_SIZE> error{};
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
  curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
  curl_easy_setopt(curl.get(), CURLOPT_FAILONERROR, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 15L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, 60L);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, Append);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &body);
  curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, error.data());
  if (curl_easy_perform(curl.get()) != CURLE_OK)
    throw std::runtime_error("cannot fetch the extension registry " + url +
                             ": " + error.data());
  return body;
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
