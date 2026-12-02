#include "src/cli/decide/decide.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/decision/decision_service.hpp"

namespace gufo::cli {
int RunDecide(const ext::Registry& registry, const DecideRequest& request) {
  const auto& [model_path, mmproj, request_path, context, jsonl,
               provider_tokens] = request;
  std::string error;
  if (model_path.empty() || context == 0) {
    std::cerr << "Error: decide needs --model and a positive --context\n";
    return 2;
  }
  ext::ParsedOptions provider_options;
  try {
    const std::vector<std::string_view> tokens(provider_tokens.begin(),
                                               provider_tokens.end());
    provider_options = ext::ParseOptions(registry, "decide", tokens);
  } catch (const std::invalid_argument& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 2;
  }
  auto service =
      server::CreateDecisionService({.model_root = model_path.string(),
                                     .projector_path = mmproj.string(),
                                     .maximum_context_tokens = context,
                                     .provider_options = provider_options},
                                    {}, &error);
  if (!service) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }
  try {
    std::ifstream file;
    if (!request_path.empty()) {
      file.open(request_path);
      if (!file)
        throw std::invalid_argument("cannot open request file");
    }
    std::istream& input = request_path.empty() ? std::cin : file;
    auto run = [&](const std::string& body) {
      const auto begin = std::chrono::steady_clock::now();
      auto result = service->decide(json::parse(body));
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
      std::cerr << "Decision: " << ms << " ms\n";
      std::cout << result.dump() << std::endl;
    };
    if (jsonl) {
      std::string line;
      while (std::getline(input, line))
        if (!line.empty())
          run(line);
    } else {
      std::string body(std::istreambuf_iterator<char>(input), {});
      run(body);
    }
    return 0;
  } catch (const std::invalid_argument& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
}  // namespace gufo::cli
