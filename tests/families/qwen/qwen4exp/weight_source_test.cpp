#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

void WriteEmptyGguf(const std::filesystem::path& path) {
  std::vector<std::uint8_t> bytes(32, 0);
  const std::uint32_t magic = 0x46554747U;
  const std::uint32_t version = 3U;
  std::memcpy(bytes.data(), &magic, sizeof(magic));
  std::memcpy(bytes.data() + 4, &version, sizeof(version));
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  Require(static_cast<bool>(out), "failed to open temp GGUF for writing");
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  Require(static_cast<bool>(out), "failed to write temp GGUF");
}

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("gufo-qwen4exp-ws-test-" + std::to_string(stamp));
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

int main() {
  TempDir temp;
  const auto trunk = temp.path / "trunk.gguf";
  const auto sidecar = temp.path / "sidecar.gguf";
  WriteEmptyGguf(trunk);
  WriteEmptyGguf(sidecar);

  auto source = gufo::ext::qwen::qwen4exp::CreateGgufWeightSource("test");
  std::string error;

  // Identical model_path and mtp_path reuse the trunk mapping.
  Require(source->Open(trunk.string(), trunk.string(), &error), error.c_str());
  const auto r_trunk = source->Regions(false);
  const auto r_mtp = source->Regions(true);
  Require(r_trunk.size() == 1 && r_mtp.size() == 1, "expected 1 mapped region");
  Require(r_trunk[0].data == r_mtp[0].data &&
              r_trunk[0].file_descriptor == r_mtp[0].file_descriptor,
          "same-path MTP should reuse trunk GgufReader mapping");

  // Equivalent non-identical path strings also reuse the trunk mapping.
  const auto dot_trunk = temp.path / "." / "trunk.gguf";
  Require(source->Open(trunk.string(), dot_trunk.string(), &error),
          error.c_str());
  Require(source->Regions(false)[0].data == source->Regions(true)[0].data,
          "equivalent MTP path should reuse trunk GgufReader mapping");

  // Re-opening with a distinct sidecar resets same_file_mtp_.
  Require(source->Open(trunk.string(), sidecar.string(), &error),
          error.c_str());
  Require(source->Regions(false)[0].data != source->Regions(true)[0].data,
          "distinct MTP sidecar must map its own GgufReader");

  // Re-opening without MTP yields empty MTP regions.
  Require(source->Open(trunk.string(), "", &error), error.c_str());
  Require(source->Regions(true).empty(), "empty mtp_path must have no regions");
  return 0;
}
