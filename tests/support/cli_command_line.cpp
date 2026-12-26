#include "tests/support/cli_command_line.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "gufo/cli.h"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/loaded_text.hpp"

namespace gufo::test {
namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::vector<GufoCliBytes> Bytes(std::span<const char* const> args) {
  std::vector<GufoCliBytes> bytes;
  for (const char* arg : args)
    bytes.push_back(Bytes(std::string_view(arg)));
  return bytes;
}

// What gufo_cli_parse_command reported: the model of the request, or the help
// or error text.
struct Parsed {
  GufoCliRegistry registry;
  std::string_view command;
  std::unique_ptr<GufoCliTextModel> model;
  std::string text;
};

void Keep(void* text, GufoCliBytes value) {
  static_cast<std::string*>(text)->assign(cli::View(value));
}

void Receive(void* raw, std::int32_t, GufoCliBytes text, const void* request) {
  auto& parsed = *static_cast<Parsed*>(raw);
  parsed.text.assign(cli::View(text));
  if (request == nullptr)
    return;
  if (parsed.command == "bench") {
    GufoCliTextWorkload workload;
    parsed.model.reset(cli::kTextHost.create_bench(
        &parsed.registry, static_cast<const GufoCliBenchRequest*>(request),
        &workload, &parsed.text, Keep));
  } else {
    parsed.model.reset(cli::kTextHost.create_text(
        &parsed.registry, Bytes(parsed.command),
        static_cast<const GufoCliTextRequest*>(request), &parsed.text, Keep));
  }
}

void Parse(std::span<const char* const> args, Parsed* parsed) {
  ext::RegisterBuiltExtensions(parsed->registry.registry);
  const auto bytes = Bytes(args);
  if (!gufo_cli_parse_command(Bytes(parsed->command), bytes.data(),
                              bytes.size(), &parsed->registry,
                              cli::ListProviderOptions, parsed, Receive)) {
    throw std::runtime_error("gufo_cli_parse_command rejected the input");
  }
}

template<typename Options>
std::optional<Options> OptionsOf(std::string_view command,
                                 std::span<const char* const> args,
                                 std::string* error) {
  Parsed parsed{.registry = {}, .command = command, .model = {}, .text = {}};
  Parse(args, &parsed);
  if (error != nullptr)
    *error = parsed.text;
  if (!parsed.model)
    return std::nullopt;
  return std::get<Options>(parsed.model->options);
}

}  // namespace

std::optional<ext::TextPromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error) {
  return OptionsOf<ext::TextPromptOptions>("prompt", args, error);
}

std::optional<ext::TextBenchOptions> ParseBenchOptions(
    std::span<const char* const> args, std::string* error) {
  return OptionsOf<ext::TextBenchOptions>("bench", args, error);
}

std::string TextCommandHelp(std::string_view command) {
  Parsed parsed{.registry = {}, .command = command, .model = {}, .text = {}};
  Parse(std::array{"--help"}, &parsed);
  return parsed.text;
}

int RunTextCommand(std::string_view command,
                   std::span<const char* const> args) {
  const GufoCliHost host{
      .text = &cli::kTextHost,
      .model =
          {
              .open_registry = cli::OpenRegistry,
              .close_registry = cli::CloseRegistry,
              .provider_options = cli::ListProviderOptions,
              .flush_output = cli::FlushOutput,
          },
  };
  const auto bytes = Bytes(args);
  cli::FlushOutput();
  return gufo_cli_run_text_command(Bytes(command), bytes.data(), bytes.size(),
                                   &host);
}

}  // namespace gufo::test
