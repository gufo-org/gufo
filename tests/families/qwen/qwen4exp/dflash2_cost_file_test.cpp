// The machine costs file (dflash2_cost_file.hpp): written from the built-in
// table, read back bit for bit, replaced only when gufo wrote it unedited,
// and per-architecture entries.
#include "src/families/qwen/qwen4exp_engine/dflash2_cost_file.hpp"

#include <unistd.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <system_error>

namespace qfn = gufo::models::qwen4exp;

namespace {
int g_fail = 0;
#define REQUIRE(c)                                                      \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                         \
    }                                                                   \
  } while (0)

// Costs whose decimal forms need many digits, so a lossy write would show.
constexpr double kScale = 17.52 / 31.6;
constexpr qfn::Dflash2CostTable kDefaults{
    .one = {0.0, 17.52, 20.46, 23.37, 26.10, 28.74, 31.19, 34.11, 37.99},
    .base = {0.0, 31.6 * kScale, 46.8 * kScale, 53.4 * kScale, 65.0 * kScale,
             76.7 * kScale, 85.6 * kScale, 94.5 * kScale, 95.5 * kScale},
    .slope = {4.8 * kScale, 4.5 * kScale, 4.15 * kScale},
    .draft = 1.80,
    .draft_per_session = 0.49,
};

bool Same(const qfn::Dflash2CostTable& a, const qfn::Dflash2CostTable& b) {
  const auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (std::size_t i = 0; i < a.one.size(); ++i)
    if (bits(a.one[i]) != bits(b.one[i]) || bits(a.base[i]) != bits(b.base[i]))
      return false;
  for (std::size_t i = 0; i < a.slope.size(); ++i)
    if (bits(a.slope[i]) != bits(b.slope[i]))
      return false;
  return bits(a.draft) == bits(b.draft) &&
         bits(a.draft_per_session) == bits(b.draft_per_session);
}

std::string Read(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

void Put(const std::filesystem::path& file, const std::string& text) {
  std::ofstream(file, std::ios::binary | std::ios::trunc) << text;
}

/// `text` with its first `from` replaced by `to`.
std::string Replace(std::string text, const std::string& from,
                    const std::string& to) {
  const auto at = text.find(from);
  REQUIRE(at != std::string::npos);
  if (at != std::string::npos)
    text.replace(at, from.size(), to);
  return text;
}

qfn::Dflash2CostFileResult Load(
    const std::filesystem::path& file, const char* release = "1.0.0",
    const char* architecture = "gfx1151",
    const qfn::Dflash2CostTable& defaults = kDefaults) {
  return qfn::LoadDflash2CostFile(file, "test-model", release, architecture,
                                  defaults);
}
}  // namespace

int main() {
  std::error_code ec;
  const auto dir = std::filesystem::temp_directory_path() /
                   ("gufo-dflash2-cost-file-" + std::to_string(getpid()));
  std::filesystem::remove_all(dir, ec);
  const auto file = qfn::Dflash2CostFilePath(dir, "test-model");
  REQUIRE(file == dir / "machine-costs" / "test-model.json");

  // a missing file is written from the defaults, which read back exactly
  {
    const auto r = Load(file);
    REQUIRE(std::filesystem::exists(file));
    REQUIRE(Same(r.costs, kDefaults));
    REQUIRE(!r.warning && !r.message.empty());
    const auto again = Load(file);
    REQUIRE(Same(again.costs, kDefaults));
    REQUIRE(again.message.empty());
    const std::string text = Read(file);
    REQUIRE(text.find("\"release\": \"1.0.0\"") != std::string::npos);
    REQUIRE(text.find("\"default\"") != std::string::npos);
    const qfn::Dflash2ArchitectureCosts entry{"default", kDefaults};
    REQUIRE(text.find(qfn::Dflash2CostFileHash(
                "1.0.0", "test-model", {&entry, 1})) != std::string::npos);
  }
  // the hash covers the release and every cost, not the architecture order
  {
    qfn::Dflash2CostTable other = kDefaults;
    other.slope[2] = std::nextafter(other.slope[2], 10.0);
    const qfn::Dflash2ArchitectureCosts a{"default", kDefaults};
    const qfn::Dflash2ArchitectureCosts b{"default", other};
    const qfn::Dflash2ArchitectureCosts both[2] = {{"gfx1150", other},
                                                   {"default", kDefaults}};
    const qfn::Dflash2ArchitectureCosts swapped[2] = {{"default", kDefaults},
                                                      {"gfx1150", other}};
    REQUIRE(qfn::Dflash2CostFileHash("1.0.0", "m", {&a, 1}) !=
            qfn::Dflash2CostFileHash("1.0.1", "m", {&a, 1}));
    REQUIRE(qfn::Dflash2CostFileHash("1.0.0", "m", {&a, 1}) !=
            qfn::Dflash2CostFileHash("1.0.0", "m", {&b, 1}));
    REQUIRE(qfn::Dflash2CostFileHash("1.0.0", "m", both) ==
            qfn::Dflash2CostFileHash("1.0.0", "m", swapped));
  }
  // an unedited file from another release, or with other costs, is replaced
  {
    qfn::Dflash2CostTable next = kDefaults;
    next.draft = 1.75;
    const auto r = Load(file, "1.1.0", "gfx1151", next);
    REQUIRE(Same(r.costs, next));
    REQUIRE(!r.warning && !r.message.empty());
    REQUIRE(Read(file).find("\"release\": \"1.1.0\"") != std::string::npos);
    const auto back = Load(file, "1.1.0", "gfx1151", kDefaults);
    REQUIRE(Same(back.costs, kDefaults));
    REQUIRE(Read(file).find("\"draft\": 1.8,") != std::string::npos);
  }
  // an edited file is kept and used, whatever its release
  {
    const std::string edited =
        Replace(Read(file), "\"draft\": 1.8,", "\"draft\": 1.5,");
    Put(file, edited);
    const auto r = Load(file, "2.0.0");
    REQUIRE(r.costs.draft == 1.5);
    REQUIRE(!r.warning);
    REQUIRE(r.message.find("edited") != std::string::npos);
    REQUIRE(r.message.find("1.1.0") != std::string::npos);
    REQUIRE(Read(file) == edited);
  }
  // so is a file marked custom, with an architecture of its own
  {
    std::string custom = Read(file);
    const auto hash = custom.find("sha256:");
    custom.replace(hash, custom.find('"', hash) - hash, "custom");
    custom = Replace(custom, "\"architectures\": {",
                     "\"architectures\": {\n    \"gfx1150\": {\"dflash2\": "
                     "{\"one\": [0, 1, 2, 3, 4, 5, 6, 7, 8], \"base\": [0, 1, "
                     "2, 3, 4, 5, 6, 7, 8], \"slope\": [1, 1, 1], \"draft\": "
                     "9, \"draft_per_session\": 1}},");
    Put(file, custom);
    const auto point = Load(file, "2.0.0", "gfx1150");
    REQUIRE(point.costs.draft == 9.0);
    REQUIRE(point.message.find("edited") == std::string::npos);
    const auto halo = Load(file, "2.0.0", "gfx1151");
    REQUIRE(halo.costs.draft == 1.5);
    const auto unknown = Load(file, "2.0.0", "");
    REQUIRE(unknown.costs.draft == 1.5);
    REQUIRE(Read(file) == custom);
  }
  // a file that does not read is left alone, and the defaults are used
  for (const std::string bad :
       {std::string("{not json"), std::string("{\"format\": 2}"),
        Replace(Read(file), "\"draft\": 1.5,", "\"draft\": -1,"),
        Replace(Read(file), "\"slope\": [", "\"slope\": [1, ")}) {
    Put(file, bad);
    const auto r = Load(file);
    REQUIRE(Same(r.costs, kDefaults));
    REQUIRE(r.warning);
    REQUIRE(Read(file) == bad);
  }
  // a cache that cannot be written falls back to the defaults
  {
    const auto blocked = dir / "blocked";
    Put(blocked, "a file, not a directory");
    const auto r = Load(blocked / "machine-costs" / "test-model.json");
    REQUIRE(Same(r.costs, kDefaults));
    REQUIRE(r.warning);
  }

  std::filesystem::remove_all(dir, ec);
  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  std::puts("dflash2_cost_file_test: ok");
  return 0;
}
