// Runs src/cli/model/download.cpp for tests/cli/model/http_client_golden.py and
// prints the result as one JSON line. It builds unchanged against the curl
// implementation that #1510 replaced, which recorded the expected results.
//
// model_download_driver get URL LIMIT
// model_download_driver fetch STORE CONNECTIONS CHUNK_BYTES
//                             (REPO REVISION PATH SIZE SHA256)...
// model_download_driver escape HEX
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/model/download.hpp"
#include "src/platform/crypto/sha256.hpp"

namespace {

namespace download = gufo::cli::model_download;

std::string Quoted(std::string_view text) {
  std::string quoted = "\"";
  for (const char c : text)
    quoted += c == '"' || c == '\\' || c < ' ' ? '?' : c;
  return quoted + "\"";
}

std::string Run(int argc, char** argv) {
  const std::string_view command = argv[1];
  if (command == "get" && argc == 4) {
    const auto body = download::Get(argv[2], std::stoull(argv[3]));
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(body.data());
    return "\"body_sha256\":\"" +
           gufo::crypto::Sha256Hex(std::span(bytes, body.size())) +
           "\",\"body_length\":" + std::to_string(body.size());
  }
  if (command == "fetch" && argc >= 5 && (argc - 5) % 5 == 0) {
    std::vector<download::Item> items;
    for (int i = 5; i < argc; i += 5)
      items.push_back({argv[i], argv[i + 1], argv[i + 2],
                       std::stoull(argv[i + 3]), argv[i + 4]});
    const std::filesystem::path store = argv[2];
    download::Fetch(items, store, {std::stoul(argv[3]), std::stoull(argv[4])});
    std::string blobs;
    for (const auto& item : items) {
      const bool present =
          std::filesystem::is_regular_file(store / "blobs" / item.sha256);
      blobs +=
          std::string(blobs.empty() ? "" : ",") + (present ? "true" : "false");
    }
    return "\"blobs\":[" + blobs + "]";
  }
  if (command == "escape" && argc == 3) {
    std::string path;
    for (std::size_t i = 0; argv[2][i] != '\0' && argv[2][i + 1] != '\0';
         i += 2)
      path += static_cast<char>(
          std::stoi(std::string(argv[2] + i, 2), nullptr, 16));
    return "\"escaped\":" + Quoted(download::EscapePath(path));
  }
  throw std::invalid_argument("usage");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: model_download_driver get|fetch|escape ...\n";
    return 2;
  }
  try {
    const auto result = Run(argc, argv);
    std::cout << "{\"ok\":true," << result << "}\n";
  } catch (const std::exception& error) {
    std::cout << "{\"ok\":false,\"error\":" << Quoted(error.what()) << "}\n";
  }
}
