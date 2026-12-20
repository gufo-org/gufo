// Machine costs files (dflash2_cost_file.hpp): parsing with the
// per-architecture fallback, a model's entry in the override file over its
// built-in file, and each model's built-in file against the costs it
// replaced, bit for bit.
#include "src/families/qwen/qwen4exp_engine/dflash2_cost_file.hpp"

#include <unistd.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// One table's costs; `draft` tells tables apart.
std::string Costs(const char* draft) {
  return std::string(R"({"dflash2": {"one": [0, 1, 2, 3, 4, 5, 6, 7, 8],
      "base": [0, 1, 2, 3, 4, 5, 6, 7, 8], "slope": [1, 1, 1],
      "draft_per_session": 0.5, "draft": )") +
         draft + "}}";
}

// A model's built-in file: a default and a gfx1150 entry.
std::string File(const char* default_draft = "2.2", int format = 1) {
  return std::string(R"({"note": "test", "format": )") +
         std::to_string(format) +
         R"(, "model": "m", "architectures": {"default": )" +
         Costs(default_draft) + R"(, "gfx1150": )" + Costs("9") + "}}";
}

// The user's override file with entries for model "m" and "other".
std::string Override(const char* m_draft) {
  return std::string(R"({"format": 1, "models": {"m": )") + Costs(m_draft) +
         R"(, "other": )" + Costs("3.3") + "}}";
}

// The costs each model's built-in file replaced, as they were written in
// C++ (Qwen4's several-session rows are Flash-Next's, scaled).
constexpr qfn::Dflash2CostTable kFlashNext{
    .one = {0.0, 31.6, 37.0, 41.7, 45.9, 50.0, 53.5, 58.3, 63.0},
    .base = {0.0, 31.6, 46.8, 53.4, 65.0, 76.7, 85.6, 94.5, 95.5},
    .slope = {4.8, 4.5, 4.15},
    .draft = 2.2,
    .draft_per_session = 0.6,
};
constexpr double kFromFlashNext = 17.52 / 31.6;
constexpr qfn::Dflash2CostTable kQwen4{
    .one = {0.0, 17.52, 20.46, 23.37, 26.10, 28.74, 31.19, 34.11, 37.99},
    .base = {0.0, 31.6 * kFromFlashNext, 46.8 * kFromFlashNext,
             53.4 * kFromFlashNext, 65.0 * kFromFlashNext,
             76.7 * kFromFlashNext, 85.6 * kFromFlashNext,
             94.5 * kFromFlashNext, 95.5 * kFromFlashNext},
    .slope = {4.8 * kFromFlashNext, 4.5 * kFromFlashNext,
              4.15 * kFromFlashNext},
    .draft = 1.80,
    .draft_per_session = 0.49,
};
}  // namespace

int main() {
  std::string error;
  // architectures: an own entry, else "default"
  {
    const auto def = qfn::ParseDflash2Costs(File(), "", &error);
    const auto halo = qfn::ParseDflash2Costs(File(), "gfx1151", &error);
    const auto point = qfn::ParseDflash2Costs(File(), "gfx1150", &error);
    REQUIRE(def && halo && point);
    REQUIRE(def->draft == 2.2 && halo->draft == 2.2 && point->draft == 9);
    REQUIRE(def->draft_per_session == 0.5 && def->base[8] == 8);
  }
  // files that do not read say why
  for (const std::string& bad :
       {std::string("{not json"), File("2.2", 2), File("-1"),
        std::string(R"({"format": 1, "architectures": {"gfx1150": {}}})"),
        std::string(R"({"format": 1, "architectures": {"default": {"dflash2":
          {"one": [0, 1], "base": [], "slope": [], "draft": 1,
           "draft_per_session": 1}}}})")}) {
    error.clear();
    REQUIRE(!qfn::ParseDflash2Costs(bad, "", &error));
    REQUIRE(!error.empty());
  }
  // each model's built-in file holds the costs it replaced
  {
    const std::filesystem::path models =
        std::filesystem::path(GUFO_SOURCE_DIR) / "src" / "models";
    const auto flash_next = qfn::ParseDflash2Costs(
        Read(models / "qwen38_flash_next" / "machine-costs.json"), "", &error);
    const auto qwen4 = qfn::ParseDflash2Costs(
        Read(models / "qwen4_35b_a3b" / "machine-costs.json"), "", &error);
    REQUIRE(flash_next && Same(*flash_next, kFlashNext));
    REQUIRE(qwen4 && Same(*qwen4, kQwen4));
  }
  // the override: used when it reads, else ignored with a warning
  std::error_code ec;
  const auto dir = std::filesystem::temp_directory_path() /
                   ("gufo-dflash2-cost-file-" + std::to_string(getpid()));
  std::filesystem::remove_all(dir, ec);
  const auto file = qfn::Dflash2CostOverridePath(dir);
  REQUIRE(file == dir / "gufo" / "machine-costs.json");
  {
    const auto none = qfn::LoadDflash2Costs(File(), {}, "m", "gfx1151");
    const auto missing = qfn::LoadDflash2Costs(File(), file, "m", "gfx1151");
    REQUIRE(none.costs && none.costs->draft == 2.2 && none.message.empty());
    REQUIRE(missing.costs && missing.costs->draft == 2.2);
    REQUIRE(missing.message.empty() && !missing.warning);
    REQUIRE(!std::filesystem::exists(file));
  }
  std::filesystem::create_directories(file.parent_path(), ec);
  {
    Put(file, Override("1.5"));
    const auto used = qfn::LoadDflash2Costs(File(), file, "m", "gfx1151");
    REQUIRE(used.costs && used.costs->draft == 1.5);
    REQUIRE(!used.warning && !used.message.empty());
    // the user's entry applies to every architecture
    const auto point = qfn::LoadDflash2Costs(File(), file, "m", "gfx1150");
    REQUIRE(point.costs && point.costs->draft == 1.5);
    // a model without an entry keeps its built-in costs, silently
    const auto absent = qfn::LoadDflash2Costs(File(), file, "x", "gfx1151");
    REQUIRE(absent.costs && absent.costs->draft == 2.2);
    REQUIRE(absent.message.empty() && !absent.warning);
    REQUIRE(Read(file) == Override("1.5"));
  }
  {
    // a bad entry falls back for its model only
    Put(file, Override("-1"));
    const auto bad = qfn::LoadDflash2Costs(File(), file, "m", "gfx1151");
    REQUIRE(bad.costs && bad.costs->draft == 2.2);
    REQUIRE(bad.warning && !bad.message.empty());
    const auto other = qfn::LoadDflash2Costs(File(), file, "other", "");
    REQUIRE(other.costs && other.costs->draft == 3.3 && !other.warning);
    REQUIRE(Read(file) == Override("-1"));
  }
  for (const std::string& bad :
       {std::string("{not json"), std::string(R"({"format": 2, "models": {}})"),
        std::string(R"({"format": 1})")}) {
    // a file that does not read warns and leaves the built-in costs
    Put(file, bad);
    const auto r = qfn::LoadDflash2Costs(File(), file, "m", "gfx1151");
    REQUIRE(r.costs && r.costs->draft == 2.2 && r.warning);
    REQUIRE(Read(file) == bad);
  }
  // a built-in file that does not read leaves no costs
  {
    const auto broken =
        qfn::LoadDflash2Costs("{not json", file, "m", "gfx1151");
    REQUIRE(!broken.costs && !broken.message.empty());
  }

  std::filesystem::remove_all(dir, ec);
  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  std::puts("dflash2_cost_file_test: ok");
  return 0;
}
