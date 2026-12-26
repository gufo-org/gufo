// `gufo serve llm` from its options to a loaded server, with a fake provider:
// which option or check is refused, in what order and words, what the runner
// is created with, what the server answers while it loads and with which
// defaults afterwards, what it logs, and how a TP=2 rank ends. It compares
// the transcript with text_scenarios.golden. The golden was recorded from the
// C++ launch a Rust crate replaced; `--record` prints a new one.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(GUFO_HAS_TP2)
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/text/launch/cpp/text_serve_launch.hpp"
#include "tests/fixtures/gguf_builder.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/serve_scenario.hpp"
#include "tests/support/text/inference_backend.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/ext/text_tp.hpp"
#endif

namespace {

namespace fs = std::filesystem;
using gufo::test::Finish;
using gufo::test::RecordLog;
using gufo::test::Section;
using gufo::test::transcript;
using gufo::test::Write;

// ---- the fake provider ----

struct Provider {
  std::string refuse;
  bool throws = false;
  std::optional<std::uint32_t> draft_limit;
  bool provider_defaults = false;
  /// A decode step that takes a while.
  bool slow = false;
  ext::InitialOutputState initial = ext::InitialOutputState::kAuto;
  /// Runs while the runner is created, as the weights would load.
  std::function<void()> loading;
};
Provider provider;

class ServedRunner : public Runner {
public:
  TextRunnerDescriptor Descriptor() const override {
    auto descriptor = Runner::Descriptor();
    descriptor.model_id = "fake-model";
    descriptor.draft_limit = provider.draft_limit;
    descriptor.scheduling = {.pass_tokens = 512};
    if (provider.provider_defaults) {
      sampling::TextSamplingDefaults defaults;
      defaults.thinking_unspecified.temperature = 0.5F;
      defaults.thinking_enabled.temperature = 0.75F;
      defaults.thinking_enabled.top_k = 11;
      defaults.thinking_disabled.temperature = 0.25F;
      descriptor.sampling_defaults = defaults;
    }
    return descriptor;
  }
  TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    if (slow_)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return Runner::SelectNext(state, sampler);
  }
  ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    if (request.reasoning.enabled == false)
      return ext::InitialOutputState::kContent;
    return provider.initial;
  }

private:
  bool slow_ = provider.slow;
};

const char* Name(ext::TextSpeculativeBackend backend) {
  switch (backend) {
    case ext::TextSpeculativeBackend::kDisabled:
      return "disabled";
    case ext::TextSpeculativeBackend::kDFlash:
      return "dflash";
    case ext::TextSpeculativeBackend::kDSpark:
      return "dspark";
    case ext::TextSpeculativeBackend::kMtp:
      return "mtp";
  }
  return "?";
}

void Describe(const ext::TextRunnerOptions& options) {
  transcript << "  runner: model=" << options.model_path
             << " reader=" << (options.reader != nullptr)
             << " context=" << options.max_context
             << " sessions=" << options.session_count
             << " yarn=" << options.enable_yarn << " mmproj='"
             << options.vision_model_path << "'\n";
  const auto& draft = options.speculative;
  transcript << "  draft: " << Name(draft.backend) << " off=" << draft.off
             << " model='" << draft.draft_model_path
             << "' max=" << draft.max_draft_tokens
             << " min=" << draft.min_draft_tokens << " policy='"
             << draft.draft_policy
             << "' dflash=" << static_cast<int>(draft.dflash_policy) << '\n';
  transcript << "  cache: ram=" << options.ram_cache.enabled << ','
             << options.ram_cache.capacity_bytes << " disk='"
             << options.disk_cache.directory.generic_string() << "',"
             << options.disk_cache.capacity_bytes << ','
             << options.disk_cache.staging_capacity_bytes << ','
             << options.disk_cache.max_age.count() << '\n';
  transcript << "  lora: init_without_apply="
             << options.lora.init_without_apply;
  for (const auto& file : options.lora.files)
    transcript << ' ' << file.path << '*' << file.scale;
  transcript << "\n  provider options:";
  if (const auto* text =
          ext::FindOption<std::string>(options.provider_options, "--fake-text"))
    transcript << " --fake-text=" << *text;
  transcript << " (" << options.provider_options.size() << ")\n";
}

template<typename Made>
std::shared_ptr<ext::TextModelRunner> Load(
    const ext::TextRunnerOptions& options, std::string* error) {
  Describe(options);
  if (provider.loading)
    provider.loading();
  if (provider.throws)
    throw std::runtime_error("the fake runner threw");
  if (!provider.refuse.empty()) {
    *error = provider.refuse;
    return nullptr;
  }
  return std::make_shared<Made>();
}

#if defined(GUFO_HAS_TP2)
class TpRunner final : public ServedRunner,
                       public ext::experimental::TpTextRunner {
public:
  std::string TpModelIdentity() const override { return "fake-files"; }
};

std::shared_ptr<ext::TextModelRunner> LoadTp(
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error) {
  transcript << "  pair: rank=" << pair.rank << " of " << pair.world_size
             << " device='" << pair.rdma_device
             << "' port=" << static_cast<int>(pair.rdma_port) << " gid="
             << (pair.gid_index ? std::to_string(*pair.gid_index) : "none")
             << '\n';
  return Load<TpRunner>(options, error);
}
#endif

void Register(ext::Registry& registry) {
  registry.BeginExtension({.name = "fake-extension", .version = "1"});
  registry.AddProvider({
      .id = "fake",
      .keys = {"gguf:fake"},
      .options = {{"--fake-text", ext::OptionType::kString, {"serve llm"}, ""}},
  });
  registry.AddProvider({
      .id = "other",
      .keys = {"gguf:other"},
      .options =
          {{"--other-only", ext::OptionType::kString, {"serve llm"}, ""}},
  });
  // Its own runtime drives the GPU.
  registry.AddProvider(
      {.id = "no-hip", .keys = {"gguf:no-hip"}, .uses_hip = false});
}

template<int kind>
bool Probe(const core::GgufReader& reader) {
  constexpr std::string_view names[] = {"fake", "no-hip"};
  return reader.GetMetadataString("general.architecture") == names[kind];
}

void RegisterRunners() {
  ext::RegisterTextProvider({
      .id = "fake",
      .probe_gguf = &Probe<0>,
      .create = &Load<ServedRunner>,
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens = 15,
                                .min_draft_tokens = 2,
                                .draft_policy = "fixed",
                                .draft_policies = {"fixed", "adaptive"}},
                               {.backend = "mtp", .max_draft_tokens = 3}},
  });
  ext::RegisterTextProvider(
      {.id = "no-hip", .probe_gguf = &Probe<1>, .create = &Load<ServedRunner>});
#if defined(GUFO_HAS_TP2)
  ext::experimental::RegisterTpTextRunnerFactory("fake", &LoadTp);
#endif
}

/// A model file no weights follow; `mtp` gives it an MTP block of its own.
void WriteModel(const fs::path& path, std::string_view architecture,
                bool mtp = false) {
  gufo::test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.architecture", architecture);
  if (mtp) {
    builder.AddMetadataUint32("fake.block_count", 3);
    builder.AddMetadataUint32("fake.nextn_predict_layers", 1);
    builder.AddTensor("blk.2.nextn.eh_proj.weight", {4}, core::GgmlType::kF32,
                      0);
  }
  const auto bytes = builder.Build(64);
  Write(path, {reinterpret_cast<const char*>(bytes.data()), bytes.size()});
}

// ---- one launch ----

struct Given {
  server::ServeServerConfig server{};
  bool check_only = false;
  std::vector<std::string> tokens{};
};

/// Without the port, and without what the cache and the scheduler log of
/// their own: their tests pin that.
std::string Masked(std::string text, int port) {
  text = std::regex_replace(
      text,
      std::regex(
          R"((event=(?:configured|device_identity|option_ignored)) [^\n]*)"),
      "$1 ...");
  text = std::regex_replace(text, std::regex(R"((\w+_tps)=[\d.]+)"), "$1=N");
  // Which connection notices a lost peer first is a race.
  text = std::regex_replace(text, std::regex("reason=TP [^\\n]*"),
                            "reason=TP ...");
  // Each standard library has its own spelling of this error.
  const auto missing =
      std::make_error_code(std::errc::no_such_file_or_directory).message();
  const std::string_view golden = "No such file or directory";
  for (auto at = text.find(missing); at != std::string::npos;
       at = text.find(missing, at + golden.size()))
    text.replace(at, missing.size(), golden);
  const auto from = ':' + std::to_string(port);
  for (auto at = text.find(from); at != std::string::npos; at = text.find(from))
    text.replace(at, from.size(), ":PORT");
  return text;
}

void Defaults(const server::InferenceBackend& backend) {
  transcript << "  names:";
  for (const auto& id : backend.model_ids())
    transcript << " '" << id << '\'';
  transcript << " path=" << backend.model_path() << " build='"
             << backend.build_info() << "' context=" << backend.max_context()
             << " sessions=" << backend.session_states().size() << '\n';
  const auto defaults = backend.sampling_defaults();
  transcript << "  max_tokens=" << defaults.max_tokens;
  for (const std::optional<bool> thinking :
       {std::optional<bool>{}, std::optional<bool>{true},
        std::optional<bool>{false}}) {
    const auto config = defaults.Resolve(thinking);
    transcript << " [" << config.temperature << ' ' << config.top_k << ' '
               << config.top_p << ' ' << config.min_p << ' ' << config.min_keep
               << ' ' << config.seed << ' ' << config.repeat_penalty << ' '
               << config.repeat_last_n << ' ' << config.frequency_penalty << ' '
               << config.presence_penalty << ']';
  }
  const auto reasoning = backend.reasoning_defaults();
  const auto tri = [](std::optional<bool> value) {
    return !value ? "unset" : *value ? "on" : "off";
  };
  transcript << "\n  reasoning=" << tri(reasoning.enabled) << " effort="
             << (reasoning.effort
                     ? std::to_string(static_cast<int>(*reasoning.effort))
                     : "unset")
             << " preserve=" << tri(reasoning.preserve_thinking) << " budget="
             << (reasoning.budget_tokens
                     ? std::to_string(*reasoning.budget_tokens)
                     : "unset")
             << '\n';
}

/// A free port with the two after it free as well, as a pair takes them,
/// outside the range the system hands out to other tests' connections.
int FreePort() {
  static int next = 0;
  for (int tries = 0; tries < 1000; ++tries) {
    const auto offset = gufo::platform::ProcessId() * 128 + 4 * next++;
    const int port = 20000 + static_cast<int>(offset % 12000);
    bool free = true;
    for (int i = 0; i < 3 && free; ++i) {
      server::HttpServer probe("127.0.0.1", port + i, nullptr);
      std::string error;
      free = probe.start(&error);
      probe.stop();
    }
    if (free)
      return port;
  }
  throw std::runtime_error("no free ports for a pair");
}

using Use = std::function<void(server::InferenceBackend&)>;

void Launch(std::string_view name, const fs::path& base,
            server::TextServeConfig config, Given given = {},
            const Use& use = {}) {
  transcript << name << ":\n";
  if (given.server.port == 8080)
    given.server.port = FreePort();
  const int port = given.server.port;
  std::ostringstream captured;
  auto* cerr = std::cerr.rdbuf(captured.rdbuf());
  auto* clog = std::clog.rdbuf(captured.rdbuf());
  // What the runner saw, before the outcome.
  std::ostringstream during;
  std::swap(transcript, during);
  std::string result;
  std::ostringstream after;
  {
    ext::Registry registry;
    Register(registry);
    server::ServeLaunchContext context(
        registry, std::move(given.server),
        {.command = "serve llm", .tokens = std::move(given.tokens)},
        given.check_only);
    try {
      const auto returned = server::LaunchTextServer(context, config);
      result = returned ? "exit=" + std::to_string(returned->exit_code) +
                              " usage=" + std::to_string(returned->print_usage)
                        : "serves";
    } catch (const std::exception& thrown) {
      result = "threw " + std::string(thrown.what());
    }
    std::swap(transcript, after);
    transcript << "  reserve=" << gufo::mem::HostReserveBytes()
               << " trace=" << gufo::server::Trace::Enabled() << " events="
               << (gufo::cache::CheckpointEventLog::Active() != nullptr)
               << " backend=" << (context.services().backend != nullptr)
               << '\n';
    if (result == "serves") {
      server::InferenceBackend backend(context.services().backend);
      Defaults(backend);
      if (use)
        use(backend);
    }
    std::swap(transcript, after);
  }
  std::swap(transcript, during);
  std::cerr.rdbuf(cerr);
  std::clog.rdbuf(clog);
  gufo::server::Trace::Close();
  gufo::cache::CheckpointEventLog::SetActive(nullptr);
  // A provider with its own runtime: the server must not ask HIP for memory.
  // RecordLog drops these fields, which depend on the machine.
  if (config.model.ends_with("no-hip.gguf") &&
      captured.str().find("gpu_device_") != std::string::npos)
    throw std::runtime_error("a launch without HIP asked HIP for memory");
  RecordLog(Masked(captured.str(), port), base);
  std::string seen = Masked(during.str() + after.str(), port);
  const auto root = base.generic_string();
  for (auto at = seen.find(root); at != std::string::npos; at = seen.find(root))
    seen.replace(at, root.size(), "<base>");
  transcript << "  " << result << '\n' << seen;
}

// ---- scenarios ----

/// Each refusal, alone and under `--check`, and beside every later one: the
/// order the checks run in decides which error a user sees.
void Refusals(const fs::path& base) {
  using Config = server::TextServeConfig;
  struct Fault {
    std::string_view name;
    std::function<void(Config&, Given&)> make;
  };
  const std::vector<Fault> faults{
      {"port", [](Config&, Given& g) { g.server.port = 70000; }},
      {"quiet progress",
       [](Config& c, Given& g) {
         c.log_progress = true;
         g.server.log_level = server::LogLevel::kWarn;
       }},
      {"trace",
       [&](Config& c, Given&) {
         c.trace_path = (base / "missing" / "trace.jsonl").generic_string();
       }},
      {"limits", [](Config& c, Given&) { c.max_tokens = 0; }},
      {"think", [](Config& c, Given&) { c.reasoning_mode = "maybe"; }},
      {"budget", [](Config& c, Given&) { c.reasoning_budget = -2; }},
      {"speculative",
       [](Config& c, Given&) { c.speculative_backend = "eagle"; }},
      {"provider option", [](Config&, Given& g) { g.tokens = {"--nope"}; }},
      {"model", [](Config& c, Given&) { c.model.clear(); }},
      {"tp", [](Config& c, Given&) { c.tp_world_size = 3; }},
  };
  Config model;
  model.model = (base / "model.gguf").generic_string();
  Section("text refusals");
  for (const auto& fault : faults) {
    for (const bool check : {false, true}) {
      auto config = model;
      Given given{.check_only = check};
      fault.make(config, given);
      Launch(std::string(fault.name) + (check ? " with --check" : ""), base,
             config, given);
    }
  }
  Section("text refusal order");
  for (std::size_t first = 0; first < faults.size(); ++first) {
    auto config = model;
    Given given;
    for (std::size_t i = first; i < faults.size(); ++i)
      faults[i].make(config, given);
    Launch("from " + std::string(faults[first].name), base, config, given);
  }

  Section("text limits");
  const auto limit = [&](std::string_view name, auto edit) {
    auto config = model;
    edit(config);
    Launch(name, base, config, {.check_only = true});
  };
  constexpr auto kMilliseconds =
      static_cast<std::uint64_t>(std::chrono::milliseconds::max().count());
  limit("max tokens -2", [](auto& c) { c.max_tokens = -2; });
  limit("max tokens at the end", [](auto& c) { c.max_tokens = 4294967295; });
  limit("max tokens past it", [](auto& c) { c.max_tokens = 4294967296; });
  limit("a client's share", [](auto& c) {
    c.max_pending_requests = 2;
    c.max_pending_requests_per_client = 3;
  });
  limit("no queue", [](auto& c) {
    c.max_pending_requests = c.max_pending_requests_per_client = 0;
  });
  limit("no output", [](auto& c) { c.max_output_bytes = 0; });
  limit("no buffer", [](auto& c) { c.max_buffered_output_bytes = 0; });
  limit("no buffers", [](auto& c) { c.max_buffered_output_bytes_total = 0; });
  limit("an empty disk", [&](auto& c) {
    c.cache_disk_directory = base / "disk";
    c.cache_disk_bytes = 0;
  });
  limit("an empty disk without a directory",
        [](auto& c) { c.cache_disk_bytes = 0; });
  limit("longest timeouts", [=](auto& c) {
    c.request_timeout_ms = c.stall_timeout_ms = kMilliseconds;
  });
  limit("a request timeout past it",
        [=](auto& c) { c.request_timeout_ms = kMilliseconds + 1; });
  limit("a stall timeout past it",
        [=](auto& c) { c.stall_timeout_ms = kMilliseconds + 1; });
  limit("a short stall timeout", [](auto& c) { c.stall_timeout_ms = 59999; });
  limit("the shortest", [](auto& c) { c.stall_timeout_ms = 60000; });
  limit("temperature", [](auto& c) { c.sampling.temperature = -1.0F; });
  limit("temperature nan", [](auto& c) {
    c.sampling.temperature = std::numeric_limits<float>::quiet_NaN();
  });
  limit("top_p", [](auto& c) { c.sampling.top_p = 1.5F; });
  limit("top_p 0", [](auto& c) { c.sampling.top_p = 0.0F; });
  limit("min_p", [](auto& c) { c.sampling.min_p = 1.5F; });
  limit("top_k", [](auto& c) { c.sampling.top_k = -1; });
  limit("repeat penalty", [](auto& c) { c.sampling.repeat_penalty = 0.0F; });
  limit("frequency penalty",
        [](auto& c) { c.sampling.frequency_penalty = 2.5F; });
  limit("presence penalty",
        [](auto& c) { c.sampling.presence_penalty = -2.5F; });

  Section("text reasoning");
  for (const auto* mode : {"auto", "on", "off", "", "ON"}) {
    for (const auto* effort : {"auto", "minimal", "low", "medium", "high",
                               "xhigh", "max", "", "none"}) {
      auto config = model;
      config.reasoning_mode = mode;
      config.reasoning_effort = effort;
      Launch("think='" + std::string(mode) + "' effort='" + effort + '\'', base,
             config, {.check_only = true});
    }
  }
  for (const auto* preserve : {"on", "off", "auto", "", "yes"})
    limit("preserve='" + std::string(preserve) + '\'',
          [&](auto& c) { c.preserve_thinking = preserve; });
  limit("everything wrong", [](auto& c) {
    c.reasoning_mode = c.reasoning_effort = c.preserve_thinking = "x";
  });
}

void TpRefusals(const fs::path& base) {
  using Config = server::TextServeConfig;
  Section("text tp options");
  const auto check = [&](std::string_view name, auto edit, int port = 1) {
    Config config;
    config.model = (base / "model.gguf").generic_string();
    config.tp_world_size = 2;
    config.tp_options_given = true;
    config.tp_bind = "192.0.2.1:29600";
    config.tp_token_file = "tp.token";
    edit(config);
    Given given{.check_only = true};
    given.server.port = port;
    Launch(name, base, config, given);
  };
  const auto single = [&](std::string_view name, auto edit) {
    check(name, [&](Config& c) {
      c.tp_world_size = 1;
      c.tp_options_given = false;
      c.tp_bind.clear();
      c.tp_token_file.clear();
      edit(c);
    });
  };
  const auto rank1 = [](Config& c) {
    c.tp_rank = 1;
    c.tp_peer = std::exchange(c.tp_bind, "");
  };
  single("one host", [](Config&) {});
  single("a given default", [](Config& c) { c.tp_options_given = true; });
  single("a rank", [](Config& c) { c.tp_rank = 1; });
  single("a bind", [](Config& c) { c.tp_bind = "a:1"; });
  single("a peer", [](Config& c) { c.tp_peer = "a:1"; });
  single("a token", [](Config& c) { c.tp_token_file = "t"; });
  single("a transport", [](Config& c) { c.tp_transport = "tcp"; });
  single("a device", [](Config& c) { c.tp_rdma_device = "d"; });
  single("a device port", [](Config& c) { c.tp_rdma_port = 2; });
  single("a gid", [](Config& c) { c.tp_gid_index = 0; });
  check("rank 0", [](Config&) {});
  check("rank 1", rank1);
  for (const std::uint32_t size : {0U, 3U})
    check("world size " + std::to_string(size),
          [&](Config& c) { c.tp_world_size = size; });
  check("rank 2", [](Config& c) { c.tp_rank = 2; });
  check("rank 0 without a bind", [](Config& c) { c.tp_bind.clear(); });
  check("rank 0 with a peer", [](Config& c) { c.tp_peer = "a:1"; });
  check("rank 1 with a bind", [](Config& c) { c.tp_rank = 1; });
  check("no token", [](Config& c) { c.tp_token_file.clear(); });
  for (const auto* transport : {"tcp", "rdma", "usb"})
    check("transport " + std::string(transport),
          [&](Config& c) { c.tp_transport = transport; });
  for (const std::uint32_t port : {0U, 255U, 256U})
    check("device port " + std::to_string(port),
          [&](Config& c) { c.tp_rdma_port = port; });
  for (const std::uint32_t gid : {0U, 255U, 256U})
    check("gid " + std::to_string(gid),
          [&](Config& c) { c.tp_gid_index = gid; });
  check("lora", [](Config& c) { c.lora.files = {{.path = "a.gguf"}}; });
  check("lora off", [](Config& c) { c.lora.init_without_apply = true; });
  // Each fault beside every later one.
  const std::vector<std::function<void(Config&)>> faults{
      [](Config& c) { c.tp_token_file.clear(); },
      [](Config& c) { c.tp_transport = "usb"; },
      [](Config& c) { c.tp_rdma_port = 0; },
      [](Config& c) { c.tp_gid_index = 256; },
      [](Config& c) { c.lora.init_without_apply = true; }};
  for (std::size_t first = 0; first < faults.size(); ++first) {
    check("from fault " + std::to_string(first), [&](Config& c) {
      for (std::size_t i = first; i < faults.size(); ++i)
        faults[i](c);
    });
  }
#if defined(GUFO_HAS_TP2)
  // A build that cannot pair leaves the addresses unread.
  Section("text tp addresses");
  for (const auto* address :
       {"host", ":29600", "host:", "host:0", "host:65533", "host:65534",
        "host:x", "[::1]:29600", "::1:29600", "host:29600 "}) {
    check("bind " + std::string(address),
          [&](Config& c) { c.tp_bind = address; });
    check("peer " + std::string(address), [&](Config& c) {
      rank1(c);
      c.tp_peer = address;
    });
  }
  for (const int port : {29599, 29600, 29602, 29603}) {
    check(
        "another address, port " + std::to_string(port), [](Config&) {}, port);
    check(
        "its address, port " + std::to_string(port),
        [](Config& c) { c.tp_bind = "127.0.0.1:29600"; }, port);
    check(
        "every address, port " + std::to_string(port),
        [](Config& c) { c.tp_bind = "0.0.0.0:29600"; }, port);
  }
  check("a bind without a port and no token", [](Config& c) {
    c.tp_bind = "host";
    c.tp_token_file.clear();
  });
#endif
}

#if !defined(GUFO_HAS_TP2)
/// A build that cannot run a pair does not read the addresses. It refuses
/// every pair before the model loads, but not under `--check`.
void WithoutTp(const fs::path& base) {
  using Config = server::TextServeConfig;
  Section("text without tp");
  const auto pair = [&](const std::string& name, auto edit) {
    for (const bool check_only : {false, true}) {
      Config config;
      config.model = (base / "model.gguf").generic_string();
      config.tp_world_size = 2;
      config.tp_options_given = true;
      config.tp_bind = "192.0.2.1:29600";
      config.tp_token_file = "tp.token";
      edit(config);
      Launch(name + (check_only ? ", checked" : ""), base, config,
             {.check_only = check_only});
    }
  };
  pair("rank 0", [](Config&) {});
  pair("rank 1", [](Config& c) {
    c.tp_rank = 1;
    c.tp_peer = std::exchange(c.tp_bind, "");
  });
  pair("a wrong address", [](Config& c) { c.tp_bind = "host"; });
  pair("no token", [](Config& c) { c.tp_token_file.clear(); });
}
#endif

std::string Get(int port, const std::string& path) {
  const auto response =
      SendParts("127.0.0.1", port,
                {"GET " + path + " HTTP/1.1\r\nConnection: close\r\n\r\n"});
  const auto body = response.find("\r\n\r\n");
  return body == std::string::npos ? "no answer"
                                   : response.substr(0, response.find("\r\n")) +
                                         ' ' + response.substr(body + 4);
}

void Loads(const fs::path& base) {
  using Config = server::TextServeConfig;
  Config model;
  model.model = (base / "model.gguf").generic_string();
  const auto launch = [&](std::string_view name, auto edit, Given given = {},
                          const Use& use = {}) {
    auto config = model;
    edit(config);
    Launch(name, base, std::move(config), std::move(given), use);
    provider = {};
  };
  const auto plain = [](Config&) {};

  Section("text load");
  launch("plain", plain);
  launch("every option",
         [&](Config& c) {
           c.served_model_names = {"first", "second", "third"};
           c.max_context = 2048;
           c.max_tokens = 77;
           c.vision_model_path = "mmproj.gguf";
           c.enable_yarn = true;
           c.served_version = "9.9.9";
           c.cache_ram_reserve_bytes = std::uint64_t{3} << 30;
           c.cache_ram.capacity_bytes = std::size_t{1} << 21;
           c.cache_disk_directory = base / "disk";
           c.cache_disk_bytes = std::size_t{1} << 26;
           c.cache_disk_staging_bytes = std::size_t{1} << 22;
           c.cache_disk_max_age = std::chrono::seconds(3600);
           c.cache_events = true;
           c.trace_path = (base / "trace.jsonl").generic_string();
           c.log_progress = true;
           c.prefill_chunk_given = c.draft_tokens_given = true;
           c.min_draft_tokens_given = c.draft_policy_given = true;
           c.lora.init_without_apply = true;
         },
         {.server = {.session_count = 3}, .tokens = {"--fake-text=hello"}});
  launch("--check with every early option",
         [&](Config& c) {
           c.cache_ram_reserve_bytes = 12345;
           c.cache_events = true;
           c.trace_path = (base / "check.jsonl").generic_string();
           c.prefill_chunk_given = c.draft_tokens_given = true;
         },
         {.check_only = true});
  launch("quiet", [](Config& c) { c.prefill_chunk_given = true; },
         {.server = {.log_level = server::LogLevel::kError}});
  launch("an empty served name",
         [](Config& c) { c.served_model_names = {"", "second"}; });
  launch("long names", [](Config& c) {
    c.served_model_names = {"a-served-name-longer-than-an-inline-buffer",
                            "an-alias-longer-than-an-inline-buffer"};
  });
  launch("one served name", [](Config& c) { c.served_model_names = {"only"}; });
  launch("its own runtime",
         [&](Config& c) { c.model = (base / "no-hip.gguf").generic_string(); });
  launch("the RAM cache off", [](Config& c) { c.cache_ram.enabled = false; });
  launch("another provider's option", plain, {.tokens = {"--other-only=x"}});
  launch("no file",
         [&](Config& c) { c.model = (base / "absent.gguf").generic_string(); });
  launch("another architecture", [&](Config& c) {
    c.model = (base / "unknown.gguf").generic_string();
  });
  launch("an adapter the model cannot take",
         [](Config& c) { c.lora.files = {{.path = "a.gguf", .scale = 0.5F}}; });
  provider.refuse = "not enough memory";
  launch("a refused load", plain);
  provider.throws = true;
  launch("a load that throws", plain);

  Section("text speculation");
  provider.draft_limit = 4;
  launch("the package's drafter", plain);
  provider.draft_limit = 0;
  launch("a package without one", plain);
  for (const auto* backend : {"", "off", "mtp", "dflash2", "dspark"}) {
    for (const int given : {0, 1, 2, 4, 7}) {
      launch("speculative='" + std::string(backend) +
                 "' models=" + std::to_string(given),
             [&](Config& c) {
               c.speculative_backend = backend;
               if (given & 1)
                 c.mtp_model_path = "mtp.gguf";
               if (given & 2)
                 c.dflash_model_path = "dflash.gguf";
               if (given & 4)
                 c.dspark_model_path = "dspark.gguf";
             });
    }
  }
  for (const auto* given : {"", "mtp.gguf"}) {
    launch(
        "a model with its own MTP block, given '" + std::string(given) + '\'',
        [&](Config& c) {
          c.model = (base / "mtp-inside.gguf").generic_string();
          c.speculative_backend = "mtp";
          c.mtp_model_path = given;
        });
  }

  Section("text defaults");
  const auto sampling = [](Config& c) {
    c.sampling = {.temperature = 0.3F,
                  .top_k = 7,
                  .top_p = 0.123456789F,
                  .min_p = 1e-7F,
                  .min_keep = 2,
                  .seed = 42,
                  .repeat_penalty = 1.1F,
                  .repeat_last_n = 128,
                  .frequency_penalty = -0.5F,
                  .presence_penalty = 2.0F};
    c.sampling_supplied = sampling::SamplingOverrides::All();
  };
  launch("given", sampling);
  provider.provider_defaults = true;
  launch("the model's", plain);
  provider.provider_defaults = true;
  launch("given over the model's", sampling);
  for (const auto* mode : {"on", "off"}) {
    for (const auto initial :
         {ext::InitialOutputState::kAuto, ext::InitialOutputState::kReasoning,
          ext::InitialOutputState::kContent}) {
      provider.provider_defaults = true;
      provider.initial = initial;
      launch("think " + std::string(mode) + ", starts in " +
                 std::to_string(static_cast<int>(initial)),
             [&](Config& c) { c.reasoning_mode = mode; });
    }
  }
  launch("reasoning", [](Config& c) {
    c.reasoning_effort = "xhigh";
    c.preserve_thinking = "off";
    c.reasoning_budget = 0;
  });
  launch("a reasoning budget", [](Config& c) {
    c.preserve_thinking = "on";
    c.reasoning_budget = 4096;
  });

  Section("text port while loading");
  for (const bool fails : {false, true}) {
    const int port = FreePort();
    provider.loading = [port] {
      for (const auto* path : {"/health", "/v1/models"})
        transcript << "  " << path << ": " << Get(port, path) << '\n';
    };
    if (fails)
      provider.refuse = "not enough memory";
    launch(fails ? "a load that fails" : "a load", plain,
           {.server = {.port = port}}, [&](server::InferenceBackend&) {
             // The server binds the port next.
             const auto socket = ConnectTo("127.0.0.1", port);
             transcript << "  after it, the port answers="
                        << (socket != gufo::net::kInvalidSocket) << '\n';
           });
  }
}

/// The scheduler limits reach the scheduler: each shows in one request.
void Limits(const fs::path& base) {
  using Config = server::TextServeConfig;
  Section("text scheduler limits");
  Config model;
  model.model = (base / "model.gguf").generic_string();
  const auto complete = [](server::InferenceBackend& backend) {
    try {
      const auto result = backend.complete("hi", 8, {});
      transcript << "  text='" << result.text
                 << "' tokens=" << result.completion_tokens << '\n';
    } catch (const std::exception& error) {
      transcript << "  " << error.what() << '\n';
    }
  };
  Launch("defaults", base, model, {}, complete);
  auto config = model;
  config.max_output_bytes = 3;
  Launch("output bytes", base, config, {}, complete);
  const auto unread = [](server::InferenceBackend& backend) {
    try {
      const auto request = backend.start_complete("hi", 64, {}, {}, true);
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const auto result = request->Wait();
      transcript << "  tokens=" << result.completion_tokens << '\n';
    } catch (const std::exception& error) {
      transcript << "  " << error.what() << '\n';
    }
  };
  config = model;
  config.max_buffered_output_bytes = 5;
  Launch("buffered bytes", base, config, {}, unread);
  config = model;
  config.max_buffered_output_bytes_total = 6;
  Launch("buffered bytes in all", base, config, {}, unread);
  config = model;
  config.max_pending_requests = config.max_pending_requests_per_client = 0;
  provider.slow = true;
  Launch("no queue", base, config, {}, [&](server::InferenceBackend& backend) {
    const auto first = backend.start_complete("hi", 8, {});
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    complete(backend);
    transcript << "  the first: tokens=" << first->Wait().completion_tokens
               << '\n';
  });
  config = model;
  config.max_pending_requests = 2;
  config.max_pending_requests_per_client = 1;
  Launch("a client's queue", base, config, {},
         [&](server::InferenceBackend& backend) {
           const auto first = backend.start_complete("hi", 8, {});
           std::this_thread::sleep_for(std::chrono::milliseconds(40));
           const auto second = backend.start_complete("hi", 8, {});
           complete(backend);
           transcript << "  the others: tokens="
                      << first->Wait().completion_tokens << ' '
                      << second->Wait().completion_tokens << '\n';
         });
  config = model;
  config.request_timeout_ms = 50;
  Launch("request timeout", base, config, {}, complete);
  config = model;
  config.log_progress = true;
  Launch("progress", base, config, {}, complete);
  provider = {};
}

#if defined(GUFO_HAS_TP2)
// ---- TP=2: each rank is a process, which it may end itself ----

struct Child {
  pid_t pid = -1;
  int out = -1;
  std::string text{};

  /// Reads until `line` appears or the process closes its output.
  void Until(std::string_view line) {
    char buffer[4096];
    while (text.find(line) == std::string::npos) {
      const auto got = ::read(out, buffer, sizeof buffer);
      if (got <= 0)
        return;
      text.append(buffer, static_cast<std::size_t>(got));
    }
  }
  int Finish() {
    Until("\x01 never written");
    ::close(out);
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
  }
};

/// Starts this program again as `role`, with both streams on one pipe.
Child Start(const char* self, const std::vector<std::string>& arguments) {
  int pipe[2];
  if (::pipe(pipe) != 0)
    throw std::runtime_error("no pipe");
  const pid_t pid = ::fork();
  if (pid == 0) {
    ::dup2(pipe[1], 1);
    ::dup2(pipe[1], 2);
    ::close(pipe[0]);
    ::close(pipe[1]);
    std::vector<char*> argv{const_cast<char*>(self)};
    for (const auto& argument : arguments)
      argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    ::execv("/proc/self/exe", argv.data());
    ::_exit(127);
  }
  ::close(pipe[1]);
  return {.pid = pid, .out = pipe[0]};
}

/// `--rank N <base> <port> <token> <scenario>`: one rank, whose launch
/// returns only on rank 0 or before it paired.
int RunRank(char** argv) {
  // A pairing waits minutes for a peer that does not come.
  ::alarm(30);
  const auto rank = static_cast<std::uint32_t>(std::atoi(argv[2]));
  const fs::path base = argv[3];
  const std::string scenario = argv[6];
  server::TextServeConfig config;
  config.model = (base / "model.gguf").generic_string();
  config.tp_world_size = 2;
  config.tp_rank = rank;
  (rank == 0 ? config.tp_bind : config.tp_peer) =
      "127.0.0.1:" + std::string(argv[4]);
  config.tp_token_file = argv[5];
  config.tp_transport = "tcp";
  config.tp_options_given = true;
  if (scenario == "no factory")
    config.model = (base / "no-hip.gguf").generic_string();
  if (scenario == "refused" || (scenario == "rank 1 refused" && rank == 1))
    provider.refuse = "not enough memory";
  if (scenario == "drafts") {
    config.speculative_backend = "mtp";
    config.mtp_model_path = "mtp.gguf";
    config.tp_rdma_port = 2;
    config.tp_gid_index = 3;
  }
  server::ServeServerConfig shared;
  shared.port = 0;
  shared.session_count = 2;
  ext::Registry registry;
  Register(registry);
  server::ServeLaunchContext context(
      registry, shared, {.command = "serve llm", .tokens = {}}, false);
  const auto returned = server::LaunchTextServer(context, config);
  std::cout << transcript.str() << std::flush;
  if (returned)
    return returned->exit_code;
  auto& services = context.services();
  std::cout << "  serves, watched=" << services.tp_watch.joinable()
            << std::endl;
  if (scenario.starts_with("ended: ")) {
    // The watch, or the test, ends this process.
    std::this_thread::sleep_for(std::chrono::seconds(20));
    return 99;
  }
  // What the Rust server does after a normal stop: the watch ends, and rank 1
  // hears of the end instead of losing its peer.
  const auto served = context.Served();
  served.stopped(served.context);
  return services.tp_watch.joinable() ? 98 : 0;
}

void Ranks(const char* self, const fs::path& base) {
  const auto token = (base / "token").generic_string();
  // Its own, so a rank never pairs with another copy of this test.
  const auto id = std::to_string(gufo::platform::ProcessId());
  Write(token, std::string(32, 't') + id);
  fs::permissions(token, fs::perms::owner_read | fs::perms::owner_write);
  const auto start = [&](int rank, int port, const std::string& scenario,
                         const std::string& file) {
    return Start(self, {"--rank", std::to_string(rank), base.generic_string(),
                        std::to_string(port), file, scenario});
  };
  const auto record = [&](std::string_view name, Child& child, int port) {
    const int status = child.Finish();
    transcript << name << ": exit=" << status << '\n';
    RecordLog(Masked(child.text, port), base);
  };

  Section("text tp token");
  const auto tokens = [&](std::string_view name, const std::string& file) {
    const int port = FreePort();
    auto child = start(0, port, "", file);
    record(name, child, port);
  };
  tokens("absent", (base / "absent").generic_string());
  tokens("a directory", base.generic_string());
  const auto bad = (base / "bad").generic_string();
  Write(bad, std::string(32, 't'));
  fs::permissions(bad, fs::perms::owner_read | fs::perms::group_read);
  tokens("readable by others", bad);
  fs::permissions(bad, fs::perms::owner_read | fs::perms::owner_write);
  Write(bad, std::string(31, 't'));
  tokens("too short", bad);
  Write(bad, std::string(4097, 't'));
  tokens("too long", bad);

  Section("text tp stops while pairing");
  for (const int rank : {0, 1}) {
    const int port = FreePort();
    auto child = start(rank, port, "", token);
    child.Until("event=queue_budget");
    // Past the log line, so the handler is there: the pairing waits minutes.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    ::kill(child.pid, SIGTERM);
    record("rank " + std::to_string(rank), child, port);
  }

  for (const std::string scenario :
       {"serves", "drafts", "no factory", "refused", "rank 1 refused",
        "ended: rank 1 stopped", "ended: rank 1 killed",
        "ended: rank 0 killed"}) {
    Section("text tp pair: " + scenario);
    const int port = FreePort();
    auto zero = start(0, port, scenario, token);
    auto one = start(1, port, scenario, token);
    if (scenario.starts_with("ended: ")) {
      zero.Until("  serves");
      one.Until("event=load_completed");
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (scenario == "ended: rank 0 killed")
        ::kill(zero.pid, SIGKILL);
      else
        ::kill(one.pid, scenario == "ended: rank 1 killed" ? SIGKILL : SIGTERM);
    }
    record("rank 0", zero, port);
    record("rank 1", one, port);
  }
}
#endif

}  // namespace

int main(int argc, char** argv) {
#if defined(GUFO_HAS_TP2)
  if (argc == 7 && std::string_view(argv[1]) == "--rank") {
    RegisterRunners();
    return RunRank(argv);
  }
#endif
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-text-scenario-" + std::to_string(gufo::platform::ProcessId()));
  WriteModel(base / "model.gguf", "fake");
  WriteModel(base / "mtp-inside.gguf", "fake", true);
  WriteModel(base / "no-hip.gguf", "no-hip");
  WriteModel(base / "unknown.gguf", "unknown");
  RegisterRunners();
  Refusals(base);
  TpRefusals(base);
#if !defined(GUFO_HAS_TP2)
  WithoutTp(base);
#endif
#if defined(ENGINE_ENABLE_HIP)
  // A build without HIP cannot load a model by its path, not even this one.
  Loads(base);
  Limits(base);
#if defined(GUFO_HAS_TP2)
  Ranks(argv[0], base);
#endif
#endif
  fs::remove_all(base);
  return Finish(argc, argv, "text_scenario_test", GUFO_TEXT_SCENARIOS);
}
