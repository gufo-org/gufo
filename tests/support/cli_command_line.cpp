#include "tests/support/cli_command_line.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "src/cli/cli_host.hpp"
#include "src/cli/provider_options.hpp"

namespace gufo::test {
namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// What gufo_cli_parse_command reported.
struct Parsed {
  int status = -1;
  std::string text;
  std::optional<cli::TextCommandLine> text_line;
  std::optional<cli::BenchCommandLine> bench_line;
};

Parsed Parse(GufoCliRegistry* registry, std::string_view command,
             std::span<const char* const> args) {
  std::vector<GufoCliBytes> bytes;
  for (const char* arg : args)
    bytes.push_back(Bytes(arg));
  struct Context {
    std::string_view command;
    Parsed parsed;
  } context{command, {}};
  const auto receive = [](void* raw, std::int32_t status, GufoCliBytes text,
                          const void* request) {
    auto& context = *static_cast<Context*>(raw);
    context.parsed.status = status;
    context.parsed.text.assign(cli::View(text));
    if (request == nullptr)
      return;
    if (context.command == "bench") {
      context.parsed.bench_line = cli::BenchCommandLineOf(
          *static_cast<const GufoCliBenchRequest*>(request));
    } else {
      context.parsed.text_line = cli::TextCommandLineOf(
          *static_cast<const GufoCliTextRequest*>(request));
    }
  };
  if (!gufo_cli_parse_command(Bytes(command), bytes.data(), bytes.size(),
                              registry, cli::ListProviderOptions,
                              cli::ParseFloat, &context, receive)) {
    throw std::runtime_error("gufo_cli_parse_command rejected the input");
  }
  return std::move(context.parsed);
}

// The command's help, over a registry of its own as the binary builds it.
std::string Help(std::string_view command) {
  GufoCliRegistry registry;
  ext::RegisterBuiltExtensions(registry.registry);
  const std::array<const char*, 1> help = {"--help"};
  return Parse(&registry, command, help).text;
}

}  // namespace

std::optional<cli::PromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error) {
  GufoCliRegistry registry;
  ext::RegisterBuiltExtensions(registry.registry);
  auto parsed = Parse(&registry, "prompt", args);
  std::string message;
  std::optional<cli::PromptOptions> options;
  if (parsed.text_line.has_value()) {
    cli::ProviderOptions provider(registry.registry, "prompt");
    options = cli::CheckTextCommandLine(std::move(*parsed.text_line), provider,
                                        &message);
  } else if (parsed.status == 2) {
    message = parsed.text;
  }
  if (error != nullptr)
    *error = message;
  return options;
}

std::optional<cli::BenchOptions> ParseBenchOptions(
    std::span<const char* const> args, std::string* error) {
  GufoCliRegistry registry;
  ext::RegisterBuiltExtensions(registry.registry);
  auto parsed = Parse(&registry, "bench", args);
  std::string message;
  std::optional<cli::BenchOptions> options;
  if (parsed.bench_line.has_value()) {
    cli::ProviderOptions provider(registry.registry, "bench");
    options = cli::CheckBenchCommandLine(std::move(*parsed.bench_line),
                                         provider, &message);
  } else if (parsed.status == 2) {
    message = parsed.text;
  }
  if (error != nullptr)
    *error = message;
  return options;
}

int RunTextCommand(std::string_view command,
                   std::span<const char* const> args) {
  GufoCliRegistry registry;
  ext::RegisterBuiltExtensions(registry.registry);
  auto parsed = Parse(&registry, command, args);
  if (parsed.status == 2) {
    std::cerr << "Error: " << parsed.text << "\n";
    std::cout << Help(command);
    return 2;
  }
  if (parsed.status == 1) {
    std::cout << parsed.text;
    return 0;
  }
  bool print_usage = false;
  int code = 0;
  if (command == "bench") {
    code = cli::RunBench(registry.registry, std::move(*parsed.bench_line),
                         &print_usage);
  } else if (command == "chat") {
    code = cli::RunChat(registry.registry, std::move(*parsed.text_line),
                        &print_usage);
  } else {
    code = cli::RunPrompt(registry.registry, std::move(*parsed.text_line),
                          &print_usage);
  }
  if (print_usage)
    std::cout << Help(command);
  return code;
}

}  // namespace gufo::test
