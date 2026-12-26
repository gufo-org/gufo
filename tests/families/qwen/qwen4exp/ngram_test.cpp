// PLE n-gram hashing and disk row reads, checked without the model.
#include "src/families/qwen/qwen4exp_model/ngram.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram_remainder.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/platform/os/fs.hpp"
#include "tests/support/temporary_directory.hpp"

namespace q = gufo::models::qwen4exp;

namespace {
std::unique_ptr<q::NgramTable> OpenTable(const std::filesystem::path& path,
                                         std::uint64_t offset,
                                         std::uint64_t rows, std::uint32_t dim,
                                         gufo::core::GgmlType type,
                                         std::string* error,
                                         bool resident = false) {
  const auto file = gufo::platform::OpenReadFile(path);
  auto table =
      q::NgramTable::Open(file, offset, rows, dim, type, error, resident);
  gufo::platform::CloseFile(file);
  return table;
}

q::Config Qwen4Ple() {
  q::Config c;
  c.ple_layer = 1;
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 248044;
  c.ple_multipliers = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
  c.ple_head_offsets = {0,         20000003,  40000026,  60000059,
                        80000106,  100000165, 120000228, 140000297,
                        160000374, 180000455, 200000548, 220000655,
                        240000802, 260000955, 280001114, 300001275};
  c.ple_head_vocab = {20000003, 20000023, 20000033, 20000047,
                      20000059, 20000063, 20000069, 20000077,
                      20000081, 20000093, 20000107, 20000147,
                      20000153, 20000159, 20000161, 20000171};
  c.ple_rows = 320001446;
  return c;
}

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// Expected rows computed independently (Python, llama.cpp hash) for
// [<|im_start|>, "user", "\n", EOS, "Hello", ","]. The EOS at position 3
// cuts the window: position 4 hashes (9707, EOS, EOS), position 5
// (11, 9707, EOS).
void TestHash() {
  const q::Config c = Qwen4Ple();
  const std::array<std::int32_t, 6> tokens{151644, 872, 198, 248044, 9707, 11};
  const std::array<std::array<std::uint32_t, 16>, 6> expected{{
      {9213577, 25503567, 59963735, 67280845, 97263283, 108604657, 126879742,
       153604170, 163991649, 192963728, 210734887, 224850479, 244505954,
       265606139, 292960741, 312140635},
      {6954764, 37428000, 54939688, 74004108, 95568253, 116575022, 138540160,
       142009604, 165349151, 193458441, 202840010, 231812024, 252625381,
       274082424, 294711253, 318927564},
      {6746895, 31942778, 54550641, 78212738, 81361934, 102413837, 123993646,
       146103739, 175246506, 190873805, 206877969, 222022136, 242132242,
       262461054, 282619366, 303774792},
      {16849591, 37537304, 42290399, 73883125, 88405327, 114186760, 123740665,
       158125394, 169423291, 194333347, 208742846, 238789911, 242351884,
       266971822, 295413699, 319385148},
      {16410909, 39682429, 55103279, 60931720, 87006904, 116506179, 131512017,
       152932897, 169641436, 182022480, 209277433, 237891023, 256841529,
       277007269, 290665954, 300984276},
      {18158303, 36390029, 45652312, 70783524, 98191154, 114024957, 127804916,
       159566246, 175132467, 192583600, 217919476, 237199054, 259336807,
       261799367, 289359313, 307699687},
  }};

  // Whole batch at once.
  q::NgramHistory history;
  std::vector<std::uint32_t> rows(tokens.size() * 16);
  q::HashNgramRows(c, history, tokens, rows);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    for (std::size_t h = 0; h < 16; ++h) {
      Check(rows[i * 16 + h] == expected[i][h], "batched hash row");
    }
  }
  Check(history.prev[0] == 11 && history.prev[1] == 9707, "history tail");

  // One token at a time must agree with the batch.
  q::NgramHistory step;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    std::array<std::uint32_t, 16> one{};
    q::HashNgramRows(c, step, std::span<const std::int32_t>(&tokens[i], 1),
                     one);
    Check(one == expected[i], "single-step hash row");
  }
}

void TestRemainders() {
  std::mt19937_64 rng(716);
  q::detail::HeadRemainder remainder;
  const auto check = [&](std::uint32_t divisor) {
    remainder.SetDivisor(divisor);
    const auto verify = [&](std::uint64_t value) {
      Check(remainder(value) == value % divisor, "exact reciprocal remainder");
    };
    for (const auto value :
         {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{divisor - 1},
          std::uint64_t{divisor}, std::numeric_limits<std::uint64_t>::max()})
      verify(value);
    for (int i = 0; i < 4096; ++i) {
      const auto value = rng();
      verify(value);
      const auto multiple = (value / divisor) * divisor;
      verify(multiple);
      if (multiple != 0)
        verify(multiple - 1);
      if (multiple != std::numeric_limits<std::uint64_t>::max())
        verify(multiple + 1);
    }
  };
  check(1);
  for (unsigned bit = 1; bit < 32; ++bit) {
    const auto power = std::uint32_t{1} << bit;
    check(power - 1);
    check(power);
    check(power + 1);
  }
  check(std::numeric_limits<std::uint32_t>::max());
  for (int i = 0; i < 256; ++i)
    check(static_cast<std::uint32_t>(rng()) | 1U);

  // Reusing the same Config address must not retain a previous divisor.
  q::Config c = Qwen4Ple();
  const std::array<std::int32_t, 1> tokens{123};
  std::array<std::uint32_t, 16> rows{};
  for (const std::uint32_t divisor : {20000003U, 1U, 4294967295U, 17U}) {
    c.ple_head_vocab.fill(divisor);
    c.ple_head_offsets.fill(0);
    q::NgramHistory history;
    q::HashNgramRows(c, history, tokens, rows);
    for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
      auto mixed = std::uint64_t{123} * c.ple_multipliers[0];
      for (std::uint32_t j = 1; j <= 1 + h / c.ple_heads_per_ngram; ++j)
        mixed ^=
            static_cast<std::uint64_t>(c.ple_eos_token) * c.ple_multipliers[j];
      Check(rows[h] == mixed % divisor, "config divisor mutation");
    }
  }
}

void TestBf16Bits() {
  TemporaryDirectory temp("qwen38-bf16-bits");
  const auto path = temp.path() / "rows.bin";
  constexpr std::uint32_t dim = 17;  // vector plus scalar tail
  constexpr std::uint32_t count = (65536 + dim - 1) / dim;
  {
    std::ofstream file(path, std::ios::binary);
    file.put(0);  // unaligned vector loads
    for (std::uint32_t i = 0; i < count * dim; ++i) {
      const auto bits = static_cast<std::uint16_t>(i);
      file.write(reinterpret_cast<const char*>(&bits), 2);
    }
  }
  std::string error;
  auto table =
      OpenTable(path, 1, count, dim, gufo::core::GgmlType::kBF16, &error);
  Check(table != nullptr, error.c_str());
  if (!table)
    return;
  std::vector<std::uint32_t> ids(count);
  for (std::uint32_t i = 0; i < count; ++i)
    ids[i] = i;
  std::vector<float> out(count * dim);
  for (int pass = 0; pass < 2; ++pass) {
    Check(table->Read(ids, out), "exhaustive BF16 cold and cached read");
    for (std::uint32_t i = 0; i < count * dim; ++i)
      Check(
          std::bit_cast<std::uint32_t>(out[i]) ==
              (static_cast<std::uint32_t>(static_cast<std::uint16_t>(i)) << 16),
          "BF16 preserves every bit pattern");
  }
}

// A BF16 table where row r holds r + i/1000 in column i; reads through the
// platform read path must return exactly those values, duplicates included.
void TestTable() {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "qwen4_35b_a3b_ngram_test.bin";
  const std::uint32_t dim = 160;
  const std::uint64_t rows = 2049;
  const std::uint64_t offset = 4096 + 90;  // deliberately unaligned
  {
    std::ofstream out(path, std::ios::binary);
    std::vector<char> pad(offset, 0);
    out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint32_t i = 0; i < dim; ++i) {
        const float v = static_cast<float>(r) + static_cast<float>(i) / 1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
        out.write(reinterpret_cast<const char*>(&bf), 2);
      }
    }
  }
  std::string error;
  auto mapped = gufo::platform::ReadOnlyMappedFile::Open(path, &error);
  Check(mapped.valid(), "table file remains mapped during row reads");
  auto table = q::NgramTable::Open(mapped.PlatformHandle(), offset, rows, dim,
                                   gufo::core::GgmlType::kBF16, &error);
  Check(table != nullptr, error.c_str());
  if (table) {
    table->ReserveGather(32769);
    const std::vector<std::uint32_t> ids{7, rows - 1, 7, 0, 128, rows - 1};
    std::vector<float> out(ids.size() * dim);
    Check(table->Read(ids, out), "table read");
    for (std::size_t j = 0; j < ids.size(); ++j) {
      for (std::uint32_t i = 0; i < dim; i += 37) {
        const float v =
            static_cast<float>(ids[j]) + static_cast<float>(i) / 1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        bits &= 0xFFFF0000U;
        float expected = 0.0F;
        std::memcpy(&expected, &bits, 4);
        Check(out[j * dim + i] == expected, "table row value");
      }
    }
    const std::vector<std::uint32_t> bad{rows};
    Check(!table->Read(bad, out), "out-of-range row rejected");
    const auto expected = out;
    std::fill(out.begin(), out.end(), -1.0F);
    Check(table->StartRead(ids, out), "asynchronous gather starts");
    Check(!table->StartRead(ids, out), "overlapping gather rejected");
    bool reserve_rejected = false;
    try {
      table->ReserveGather(65536);
    } catch (const std::logic_error&) {
      reserve_rejected = true;
    }
    Check(reserve_rejected, "scratch reservation rejects an active gather");
    Check(table->WaitRead(), "asynchronous gather completes");
    Check(out == expected, "asynchronous rows and duplicates match");
    Check(!table->WaitRead(), "completed gather cannot be consumed twice");
    Check(table->Read({}, {}), "empty gather completes");
    Check(!table->StartRead(ids, std::span<float>(out).first(dim)),
          "short output rejected");
    Check(table->Read(ids, out), "reader remains usable after rejection");
    // More distinct rows than the reader's batching threshold, shuffled
    // with duplicates. File-order reads must preserve every output slot.
    std::vector<std::uint32_t> wide_ids(rows * 2 + 17);
    for (std::size_t i = 0; i < wide_ids.size(); ++i) {
      wide_ids[i] = static_cast<std::uint32_t>((i * 109 + 19) % rows);
    }
    constexpr std::size_t guard = 16;
    const std::size_t wide_size = wide_ids.size() * dim;
    std::vector<float> wide(wide_size + guard, -123.0F);
    Check(table->Read(wide_ids, std::span<float>(wide).first(wide_size)),
          "batched gather completes");
    for (std::size_t j = 0; j < wide_ids.size(); ++j) {
      for (std::uint32_t i = 0; i < dim; ++i) {
        const float v =
            static_cast<float>(wide_ids[j]) + static_cast<float>(i) / 1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        bits &= 0xFFFF0000U;
        float expected_value = 0.0F;
        std::memcpy(&expected_value, &bits, 4);
        Check(wide[j * dim + i] == expected_value, "batched output slot");
      }
    }
    for (std::size_t i = wide_size; i < wide.size(); ++i) {
      Check(wide[i] == -123.0F, "batched output guard");
    }
    // Reuse deduplication scratch across wide repetitive gathers, a tiny
    // decode, and a larger gather. Old first-occurrence indices must never
    // survive a change in input order or active table size.
    for (const std::size_t count : {32768U, 3U, 32769U}) {
      std::vector<std::uint32_t> repeated(count);
      for (std::size_t i = 0; i < count; ++i)
        repeated[i] = static_cast<std::uint32_t>((i * 197 + count) % 17);
      std::vector<float> gathered(count * dim + guard, -123.0F);
      Check(table->Read(repeated, std::span(gathered).first(count * dim)),
            "reused gather scratch completes");
      for (std::size_t j = 0; j < count; ++j) {
        for (std::uint32_t i = 0; i < dim; i += 31) {
          const float value =
              static_cast<float>(repeated[j]) + static_cast<float>(i) / 1000.0F;
          std::uint32_t bits = 0;
          std::memcpy(&bits, &value, sizeof(bits));
          bits &= 0xFFFF0000U;
          float expected_value = 0;
          std::memcpy(&expected_value, &bits, sizeof(expected_value));
          Check(gathered[j * dim + i] == expected_value,
                "reused scratch preserves duplicate output slots");
        }
      }
      Check(std::all_of(gathered.end() - guard, gathered.end(),
                        [](float value) { return value == -123.0F; }),
            "reused scratch preserves output guard");
    }
    std::fill(out.begin(), out.end(), -1.0F);
    Check(table->StartRead(ids, out), "final gather starts");
    table.reset();
    Check(out == expected, "destruction drains the outstanding gather");

    // Valid row metadata with a truncated backing file must fail at the
    // read boundary, then allow another gather to use the same readers.
    auto truncated = OpenTable(path, offset, rows + 1, dim,
                               gufo::core::GgmlType::kBF16, &error);
    Check(truncated != nullptr, error.c_str());
    if (truncated) {
      Check(truncated->StartRead(bad, out), "missing row gather starts");
      Check(!truncated->WaitRead(), "truncated row read fails");
      Check(truncated->Read(ids, out), "reader recovers after failed I/O");
      Check(out == expected, "failed I/O does not corrupt later rows");
      wide_ids[333] = rows;
      Check(!truncated->Read(wide_ids, std::span<float>(wide).first(wide_size)),
            "failed batched read drains outstanding jobs");
      Check(truncated->Read(ids, out), "reader recovers after batched failure");
      Check(out == expected, "batched failure preserves subsequent reads");
    }
  }
  mapped.Close();
  std::filesystem::remove(path);
}

// The production IQ4_NL format must decode identically on a cold read, a
// cached gather and a mixed cached/disk gather, including duplicate slots.
void TestQuantizedRows() {
  const auto path =
      std::filesystem::temp_directory_path() / "qwen4_35b_a3b_ngram_iq4.bin";
  constexpr std::uint32_t dim = 160;
  constexpr std::uint32_t rows = 129;
  constexpr std::uint64_t offset = 4096 + 90;
  constexpr std::array<int, 16> values{
      -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  {
    std::ofstream file(path, std::ios::binary);
    file.seekp(offset);
    for (std::uint32_t row = 0; row < rows; ++row) {
      for (std::uint32_t block = 0; block < dim / 32; ++block) {
        // Exactly representable half scales: 0.5 and -2.
        const std::uint16_t scale = row % 2 == 0 ? 0x3800 : 0xC000;
        file.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
        for (std::uint32_t col = 0; col < 16; ++col) {
          const auto packed =
              static_cast<std::uint8_t>(((row + block + col) % 16) |
                                        (((row + block + col + 7) % 16) << 4));
          file.put(static_cast<char>(packed));
        }
      }
    }
    Check(file.good(), "IQ4_NL fixture written");
  }
  std::string error;
  auto table =
      OpenTable(path, offset, rows, dim, gufo::core::GgmlType::kIQ4_NL, &error);
  Check(table != nullptr, error.c_str());
  if (table) {
    const auto gather = [&](std::span<const std::uint32_t> ids) {
      std::vector<float> out(ids.size() * dim + 16, -123.0F);
      Check(table->Read(ids, std::span(out).first(ids.size() * dim)),
            "IQ4_NL gather completes");
      for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::uint32_t col = 0; col < dim; ++col) {
          const auto index =
              (ids[i] + col / 32 + col % 16 + (col % 32 >= 16 ? 7 : 0)) % 16;
          const float scale = ids[i] % 2 == 0 ? 0.5F : -2.0F;
          Check(out[i * dim + col] == scale * values[index],
                "IQ4_NL exact decoded value");
        }
      }
      for (std::size_t i = ids.size() * dim; i < out.size(); ++i) {
        Check(out[i] == -123.0F, "IQ4_NL output guard");
      }
    };
    const std::array<std::uint32_t, 6> warm{0, 7, 128, 7, 0, 32};
    gather(warm);
    gather(warm);
    const std::array<std::uint32_t, 7> mixed{128, 3, 7, 64, 3, 32, 1};
    gather(mixed);
    // The cached path must not need the backing file after successful reads.
    std::filesystem::resize_file(path, 0);
    gather(warm);
    gather(mixed);
  }
  table.reset();
  std::filesystem::remove(path);
}

// A Q8_0 table (the source converter's format) decodes exactly through the
// same cold, cached and mixed gathers.
void TestQ8Rows() {
  const auto path =
      std::filesystem::temp_directory_path() / "qwen4_35b_a3b_ngram_q8.bin";
  constexpr std::uint32_t dim = 160;
  constexpr std::uint32_t rows = 129;
  constexpr std::uint64_t offset = 4096 + 90;
  const auto quant = [](std::uint32_t row, std::uint32_t col) {
    return static_cast<int>((row * 7 + col * 3) % 255) - 127;
  };
  {
    std::ofstream file(path, std::ios::binary);
    file.seekp(offset);
    for (std::uint32_t row = 0; row < rows; ++row) {
      for (std::uint32_t block = 0; block < dim / 32; ++block) {
        // Exactly representable half scales: 0.5 and -2.
        const std::uint16_t scale = row % 2 == 0 ? 0x3800 : 0xC000;
        file.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
        for (std::uint32_t col = 0; col < 32; ++col)
          file.put(static_cast<char>(
              static_cast<std::int8_t>(quant(row, block * 32 + col))));
      }
    }
    Check(file.good(), "Q8_0 fixture written");
  }
  std::string error;
  auto table =
      OpenTable(path, offset, rows, dim, gufo::core::GgmlType::kQ8_0, &error);
  Check(table != nullptr, error.c_str());
  if (table) {
    const auto gather = [&](std::span<const std::uint32_t> ids) {
      std::vector<float> out(ids.size() * dim + 16, -123.0F);
      Check(table->Read(ids, std::span(out).first(ids.size() * dim)),
            "Q8_0 gather completes");
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const float scale = ids[i] % 2 == 0 ? 0.5F : -2.0F;
        for (std::uint32_t col = 0; col < dim; ++col)
          Check(out[i * dim + col] == scale * quant(ids[i], col),
                "Q8_0 exact decoded value");
      }
      for (std::size_t i = ids.size() * dim; i < out.size(); ++i)
        Check(out[i] == -123.0F, "Q8_0 output guard");
    };
    const std::array<std::uint32_t, 6> warm{0, 7, 128, 7, 0, 32};
    gather(warm);
    gather(warm);
    const std::array<std::uint32_t, 7> mixed{128, 3, 7, 64, 3, 32, 1};
    gather(mixed);
  }
  table.reset();
  std::filesystem::remove(path);
}

// Widely spaced rows exercise cache eviction, including simultaneous readers
// whose compressed rows map to the same bounded-cache slot.
void TestDistantRows() {
  const auto path = std::filesystem::temp_directory_path() /
                    "qwen4_35b_a3b_ngram_distant.bin";
  constexpr std::uint32_t dim = 160;
  constexpr std::uint32_t stride = 65536;
  constexpr std::uint64_t offset = 4096 + 90;
  constexpr std::uint32_t last = 7 * stride;
  {
    std::ofstream file(path, std::ios::binary);
    for (std::uint32_t r = 0; r < 8; ++r) {
      file.seekp(offset + static_cast<std::uint64_t>(r * stride) * dim * 2);
      for (std::uint32_t col = 0; col < dim; ++col) {
        const float value = static_cast<float>(r) + 1.25F +
                            static_cast<float>(col % 16) / 16.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        const auto bf = static_cast<std::uint16_t>(bits >> 16);
        file.write(reinterpret_cast<const char*>(&bf), sizeof(bf));
      }
    }
    Check(file.good(), "sparse row fixture written");
  }
  std::string error;
  auto table = OpenTable(path, offset, last + 2, dim,
                         gufo::core::GgmlType::kBF16, &error);
  Check(table != nullptr, error.c_str());
  if (table) {
    std::vector<std::uint32_t> ids(80);
    std::vector<float> out(ids.size() * dim + 16, -123.0F);
    for (std::uint32_t round = 0; round < 4; ++round) {
      for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<std::uint32_t>((i * 3 + round) % 8) * stride;
      }
      Check(table->Read(ids, std::span<float>(out).first(ids.size() * dim)),
            "colliding row gather completes");
      for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::uint32_t col = 0; col < dim; ++col) {
          const float expected = static_cast<float>(ids[i] / stride) + 1.25F +
                                 static_cast<float>(col % 16) / 16.0F;
          Check(out[i * dim + col] == expected,
                "evicted row retains exact bytes");
        }
      }
      const std::array<std::uint32_t, 1> missing{last + 1};
      Check(!table->Read(missing, out), "incomplete row is not cached");
    }
    for (std::size_t i = ids.size() * dim; i < out.size(); ++i) {
      Check(out[i] == -123.0F, "colliding gather output guard");
    }
  }
  table.reset();
  std::filesystem::remove(path);
}

void TestReplacedPath() {
  TemporaryDirectory temp("qwen-ngram-bound");
  const auto bound = temp.path() / "bound";
  const auto next = temp.path() / "next";
  {
    std::ofstream initial(bound, std::ios::binary);
    const std::uint16_t value = 0x3f80;  // BF16 1.0
    initial.write(reinterpret_cast<const char*>(&value), sizeof(value));
    Check(initial.good(), "write bound row");
  }
  const auto file = gufo::platform::OpenReadFile(bound);
  Check(gufo::platform::FileValid(file), "open bound table");
  if (!gufo::platform::FileValid(file))
    return;
  {
    std::ofstream replacement(next, std::ios::binary);
    const std::uint16_t other = 0x4000;
    replacement.write(reinterpret_cast<const char*>(&other), sizeof(other));
  }
  std::error_code ec;
  gufo::platform::Directory dir;
  Check(dir.Open(temp.path(), ec) &&
            gufo::platform::Rename(dir, "bound", dir, "retired", ec) &&
            gufo::platform::Rename(dir, "next", dir, "bound", ec),
        "replace bound path while descriptor stays open");
  std::string error;
  auto table =
      q::NgramTable::Open(file, 0, 1, 1, gufo::core::GgmlType::kBF16, &error);
  gufo::platform::CloseFile(file);
  Check(table != nullptr, "open original descriptor after path replacement");
  std::array<std::uint32_t, 1> ids{0};
  std::array<float, 1> output{};
  if (table)
    Check(table->Read(ids, output) && output[0] == 1.0F,
          "PLE reads original weights after replacement and descriptor close");
}

// Gathers attribute every row to the sequence that requested it: copied from
// a duplicate in the same gather, a row-cache hit or a disk read.
void TestCounters() {
  const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                     "qwen4_35b_a3b_ngram_counters.bin";
  const std::uint32_t dim = 4;
  const std::uint64_t rows = 4096;
  {
    std::ofstream out(path, std::ios::binary);
    const std::vector<char> zeros(rows * dim * 2, 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
  std::string error;
  auto table =
      OpenTable(path, 0, rows, dim, gufo::core::GgmlType::kBF16, &error);
  Check(table != nullptr, error.c_str());
  if (table) {
    const auto balanced = [](const q::NgramTotals& t) {
      return t.rows == t.dedup_rows + t.cache_hits + t.disk_reads;
    };
    q::NgramCounters first, second;
    const std::vector<std::uint32_t> ids{5, 6, 5, 9, 6, 9, 10};
    std::vector<float> out(ids.size() * dim);
    const std::array owners{q::NgramGatherOwner{4, &first},
                            q::NgramGatherOwner{3, &second}};
    Check(table->StartRead(ids, out, owners) && table->WaitRead(),
          "owned gather completes");
    const auto a = first.Load(), b = second.Load();
    Check(a.rows == 4 && a.dedup_rows == 1 && a.cache_hits == 0 &&
              a.disk_reads == 3,
          "first owner pays its own reads");
    Check(b.rows == 3 && b.dedup_rows == 2 && b.cache_hits == 0 &&
              b.disk_reads == 1,
          "second owner copies rows the first one read");

    const std::array whole{q::NgramGatherOwner{ids.size(), &first}};
    Check(table->Read(ids, out) && table->StartRead(ids, out, whole) &&
              table->WaitRead(),
          "repeated gather completes");
    const auto repeated = first.Load();
    Check(repeated.rows == 11 && repeated.dedup_rows == 4 &&
              repeated.cache_hits + repeated.disk_reads == 7 &&
              repeated.disk_reads >= 3,
          "repeated rows hit the row cache");
    Check(balanced(repeated) && second.Load().rows == 3,
          "unowned gathers are not counted");

    // Large gathers read on the worker pool.
    std::vector<std::uint32_t> wide(3000);
    for (std::size_t i = 0; i < wide.size(); ++i)
      wide[i] = static_cast<std::uint32_t>((i * 7) % 2048 + 1024);
    std::vector<float> wide_out(wide.size() * dim);
    q::NgramCounters pooled;
    const std::array pooled_owner{q::NgramGatherOwner{wide.size(), &pooled}};
    Check(table->StartRead(wide, wide_out, pooled_owner) && table->WaitRead(),
          "pooled gather completes");
    const auto p = pooled.Load();
    Check(p.rows == wide.size() && p.dedup_rows == wide.size() - 2048 &&
              balanced(p),
          "pooled gather balances");

    const std::array short_owner{q::NgramGatherOwner{ids.size() - 1, &first}};
    Check(!table->StartRead(ids, out, short_owner),
          "owners must cover the gather");
    Check(first.Load().rows == repeated.rows, "rejected gather is uncounted");
  }
  table.reset();
  std::filesystem::remove(path);
}

// A resident table loads every row during Open and serves all later reads
// from RAM: the backing file may vanish, and every gather is a memory hit.
void TestResidentTable() {
  const auto path =
      std::filesystem::temp_directory_path() / "qwen4_ngram_resident.bin";
  constexpr std::uint32_t dim = 160;
  constexpr std::uint64_t rows = 512;
  constexpr std::uint64_t offset = 4096 + 90;
  {
    std::ofstream out(path, std::ios::binary);
    const std::vector<char> pad(offset, 0);
    out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint32_t i = 0; i < dim; ++i) {
        const float v = static_cast<float>(r) + static_cast<float>(i) / 1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
        out.write(reinterpret_cast<const char*>(&bf), 2);
      }
    }
  }
  std::string error;
  auto table =
      OpenTable(path, offset, rows, dim, gufo::core::GgmlType::kBF16, &error,
                /*resident=*/true);
  Check(table != nullptr, error.c_str());
  if (table) {
    // The table kept no handle: the file may go away entirely.
    std::filesystem::remove(path);
    const std::vector<std::uint32_t> ids{7, rows - 1, 7, 0, 256, rows - 1};
    std::vector<float> out(ids.size() * dim + 8, -123.0F);
    q::NgramCounters counters;
    const std::array owner{q::NgramGatherOwner{ids.size(), &counters}};
    Check(table->StartRead(ids, std::span<float>(out).first(ids.size() * dim),
                           owner) &&
              table->WaitRead(),
          "resident gather completes");
    for (std::size_t j = 0; j < ids.size(); ++j) {
      for (std::uint32_t i = 0; i < dim; i += 37) {
        const float v =
            static_cast<float>(ids[j]) + static_cast<float>(i) / 1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        bits &= 0xFFFF0000U;
        float expected = 0.0F;
        std::memcpy(&expected, &bits, 4);
        Check(out[j * dim + i] == expected, "resident row value");
      }
    }
    Check(std::all_of(out.end() - 8, out.end(),
                      [](float v) { return v == -123.0F; }),
          "resident gather output guard");
    const std::vector<std::uint32_t> bad{static_cast<std::uint32_t>(rows)};
    Check(!table->Read(bad, std::span<float>(out).first(dim)),
          "resident out-of-range row rejected");
    const auto totals = counters.Load();
    Check(totals.rows == ids.size() && totals.dedup_rows == 2 &&
              totals.cache_hits == ids.size() - 2 && totals.disk_reads == 0,
          "resident gathers count as memory hits");
  }
  // A resident open that cannot read every row fails instead of serving
  // partial rows from disk.
  {
    std::ofstream out(path, std::ios::binary);
    const std::vector<char> pad(offset + (rows - 1) * dim * 2 + 2, 0);
    out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
  }
  Check(OpenTable(path, offset, rows, dim, gufo::core::GgmlType::kBF16, &error,
                  /*resident=*/true) == nullptr,
        "resident open fails on a short file");
  std::filesystem::remove(path);
}

// The reader path of a resident OpenEncoded table loads every split row
// through the source's reader once, then serves gathers from memory.
void TestResidentReaderRows() {
  TemporaryDirectory temp("qwen-ngram-resident-reader");
  const auto path = temp.path() / "split_rows.bin";
  constexpr std::uint32_t dim = 32;
  constexpr std::uint32_t rows = 64;
  constexpr std::size_t row_bytes = sizeof(float) + dim;
  constexpr std::uint64_t scale_off = 128;
  constexpr std::uint64_t data_off = 4096;
  {
    std::ofstream file(path, std::ios::binary);
    std::vector<char> pad(data_off + rows * dim, 0);
    file.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    file.seekp(scale_off);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float sc = (r % 2 == 0) ? 0.5F : -1.25F;
      file.write(reinterpret_cast<const char*>(&sc), sizeof(sc));
    }
    file.seekp(data_off);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t c = 0; c < dim; ++c) {
        const auto v = static_cast<std::uint8_t>((r * 5 + c * 3) % 256);
        file.put(static_cast<char>(v));
      }
    }
    Check(file.good(), "resident split fixture written");
  }
  const auto file = gufo::platform::OpenReadFile(path);
  Check(gufo::platform::FileValid(file), "open resident split file");
  if (!gufo::platform::FileValid(file))
    return;
  std::atomic<std::uint32_t> read_calls{0};
  const auto read_exact = [](gufo::platform::PlatformFile f, std::uint64_t off,
                             std::uint8_t* dst, std::size_t n) {
    std::error_code ec;
    std::size_t done = 0;
    while (done < n) {
      const std::size_t got =
          gufo::platform::ReadAt(f, off + done, dst + done, n - done, ec);
      if (got == 0 && ec == std::errc::interrupted)
        continue;
      if (got == 0)
        return false;
      done += got;
    }
    return true;
  };
  auto reader = [&](gufo::platform::PlatformFile f, std::uint32_t row,
                    std::uint8_t* dst, std::size_t rb) -> bool {
    read_calls.fetch_add(1, std::memory_order_relaxed);
    if (rb < row_bytes)
      return false;
    return read_exact(f, scale_off + std::uint64_t{row} * sizeof(float), dst,
                      sizeof(float)) &&
           read_exact(f, data_off + std::uint64_t{row} * dim,
                      dst + sizeof(float), dim);
  };
  auto decoder = [](const std::uint8_t* src, std::uint32_t, float* dst) {
    float sc = 0.0F;
    std::memcpy(&sc, src, sizeof(sc));
    for (std::uint32_t c = 0; c < dim; ++c)
      dst[c] = sc * static_cast<float>(
                        static_cast<int>(src[sizeof(float) + c]) - 128);
  };
  std::string error;
  auto table = q::NgramTable::OpenEncoded(file, scale_off, rows, dim, row_bytes,
                                          decoder, &error, reader,
                                          /*resident=*/true);
  gufo::platform::CloseFile(file);
  Check(table != nullptr, error.c_str());
  if (table) {
    Check(read_calls.load() == rows,
          "resident open reads every split row once");
    // The table kept no handle: the file may go away entirely.
    std::filesystem::remove(path);
    const std::array<std::uint32_t, 5> ids{0, 17, 63, 17, 5};
    std::vector<float> out(ids.size() * dim, -77.0F);
    Check(table->Read(ids, out), "resident reader gather completes");
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const float sc = (ids[i] % 2 == 0) ? 0.5F : -1.25F;
      for (std::uint32_t c = 0; c < dim; ++c) {
        const float expected =
            sc * static_cast<float>(
                     static_cast<int>((ids[i] * 5 + c * 3) % 256) - 128);
        Check(out[i * dim + c] == expected, "resident reader decoded value");
      }
    }
    Check(read_calls.load() == rows, "resident gathers never re-read rows");
  }
}

// The placement rule: only slow storage goes resident, and only when the
// table fits beyond what the host keeps free and the sessions claim.
void TestPlacement() {
  using gufo::platform::StorageMedium;
  using std::chrono::microseconds;
  const auto storage = [](StorageMedium medium,
                          std::optional<microseconds> median = std::nullopt) {
    q::NgramStorage s;
    s.storage.medium = medium;
    s.storage.device = "test";
    if (median.has_value())
      s.probe = gufo::platform::ReadLatency{.median = *median, .reads = 32};
    return s;
  };
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  constexpr std::uint64_t table = 11 * kGiB;
  constexpr std::uint64_t available = 64 * kGiB;
  constexpr std::uint64_t needed = 20 * kGiB;
  const auto is = [](const q::NgramPlacement& p, bool resident,
                     std::string_view reason) {
    return p.resident == resident && p.reason == reason;
  };
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState), table,
                                   available, needed),
           false, "solid_state"),
        "solid state reads on demand");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kRotational), table,
                                   available, needed),
           true, "rotational"),
        "a spinning disk goes resident");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kUnknown), table,
                                   available, needed),
           false, "unknown_storage"),
        "unknown storage without a probe reads on demand");
  Check(is(q::ChooseNgramPlacement(
               storage(StorageMedium::kUnknown, microseconds(120)), table,
               available, needed),
           false, "probe_fast"),
        "a fast probe reads on demand");
  Check(is(q::ChooseNgramPlacement(
               storage(StorageMedium::kUnknown, q::kSlowNgramStorageLatency),
               table, available, needed),
           true, "probe_slow"),
        "a probe at the threshold goes resident");
  Check(is(q::ChooseNgramPlacement(
               storage(StorageMedium::kUnknown, microseconds(9000)), table,
               available, needed),
           true, "probe_slow"),
        "a disk-like probe goes resident");
  // A forced threshold turns flash-speed reads into slow storage.
  Check(is(q::ChooseNgramPlacement(
               storage(StorageMedium::kUnknown, microseconds(80)), table,
               available, needed, microseconds(50)),
           true, "probe_slow"),
        "a forced threshold selects residency");
  // The memory guard.
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kRotational), table,
                                   needed + table, needed),
           true, "rotational"),
        "an exact fit goes resident");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kRotational), table,
                                   needed + table - 1, needed),
           false, "no_room"),
        "one byte short reads on demand");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kRotational), table,
                                   needed / 2, needed),
           false, "no_room"),
        "a host already below its need reads on demand");
  Check(is(q::ChooseNgramPlacement(
               storage(StorageMedium::kUnknown, microseconds(9000)), table,
               available, std::numeric_limits<std::uint64_t>::max()),
           false, "no_room"),
        "a saturated need reads on demand");
  // Opt-in forced residency overrides storage medium but preserves the exact
  // memory headroom guard (returning "no_room", never falling through to
  // "solid_state").
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState), table,
                                   available, needed,
                                   q::kSlowNgramStorageLatency, true),
           true, "env_forced"),
        "forced residency promotes solid state when headroom fits");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kUnknown), table,
                                   available, needed,
                                   q::kSlowNgramStorageLatency, true),
           true, "env_forced"),
        "forced residency promotes unknown storage when headroom fits");
  Check(is(q::ChooseNgramPlacement(
               storage(StorageMedium::kUnknown, microseconds(120)), table,
               available, needed, q::kSlowNgramStorageLatency, true),
           true, "env_forced"),
        "forced residency promotes fast-probe storage when headroom fits");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState), table,
                                   needed + table, needed,
                                   q::kSlowNgramStorageLatency, true),
           true, "env_forced"),
        "forced residency accepts exact headroom fit");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState), table,
                                   needed + table - 1, needed,
                                   q::kSlowNgramStorageLatency, true),
           false, "no_room"),
        "forced residency refuses one byte short without solid_state fallback");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState), table,
                                   needed / 2, needed,
                                   q::kSlowNgramStorageLatency, true),
           false, "no_room"),
        "forced residency refuses host below needed floor");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState), table,
                                   available,
                                   std::numeric_limits<std::uint64_t>::max(),
                                   q::kSlowNgramStorageLatency, true),
           false, "no_room"),
        "forced residency refuses saturated host_needed");
  Check(is(q::ChooseNgramPlacement(storage(StorageMedium::kSolidState),
                                   std::numeric_limits<std::uint64_t>::max(),
                                   available, 0, q::kSlowNgramStorageLatency,
                                   true),
           false, "no_room"),
        "forced residency refuses overflowing table_bytes");
}

void TestPleResidentEnvParsing() {
  using q::PleResidentSetting;
  Check(q::ParsePleResidentEnv(nullptr) == PleResidentSetting::kAuto,
        "unset GUFO_PLE_RESIDENT selects auto");
  Check(q::ParsePleResidentEnv("") == PleResidentSetting::kAuto,
        "empty GUFO_PLE_RESIDENT selects auto");
  Check(q::ParsePleResidentEnv("0") == PleResidentSetting::kAuto,
        "GUFO_PLE_RESIDENT=0 selects auto");
  Check(q::ParsePleResidentEnv("1") == PleResidentSetting::kForceResident,
        "GUFO_PLE_RESIDENT=1 forces resident placement");
  for (const char* bad :
       {"10", "1abc", " 1", "1 ", "true", "yes", "-1", "2", "01"}) {
    Check(q::ParsePleResidentEnv(bad) == PleResidentSetting::kInvalid,
          "invalid GUFO_PLE_RESIDENT value is rejected");
  }
}

// A table opened on demand becomes resident after load, keeps its values,
// and falls back to on-demand reads when the load fails.
void TestPromoteAfterOpen() {
  TemporaryDirectory temp("qwen-ngram-promote");
  const auto path = temp.path() / "rows.bin";
  constexpr std::uint32_t dim = 64;
  constexpr std::uint64_t rows = 300;
  constexpr std::uint64_t offset = 8192 + 6;
  const auto value = [](std::uint64_t r, std::uint32_t i) {
    const float v = static_cast<float>(r) * 2.0F + static_cast<float>(i);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    return static_cast<std::uint16_t>(bits >> 16);
  };
  const auto expected = [&](std::uint64_t r, std::uint32_t i) {
    const std::uint32_t bits = std::uint32_t{value(r, i)} << 16;
    float f = 0.0F;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  const auto write = [&](std::uint64_t written_rows) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const std::vector<char> pad(offset, 0);
    out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    for (std::uint64_t r = 0; r < written_rows; ++r)
      for (std::uint32_t i = 0; i < dim; ++i) {
        const auto bf = value(r, i);
        out.write(reinterpret_cast<const char*>(&bf), 2);
      }
  };
  write(rows);
  std::string error;
  auto table =
      OpenTable(path, offset, rows, dim, gufo::core::GgmlType::kBF16, &error);
  Check(table != nullptr, error.c_str());
  if (!table)
    return;
  Check(!table->Resident(), "a table opens on demand");
  Check(table->EncodedBytes() == rows * dim * 2, "encoded table bytes");
  const auto storage = table->DescribeStorage();
  std::printf(
      "ngram test storage: %s on %s probe=%s\n",
      std::string(gufo::platform::StorageMediumName(storage.storage.medium))
          .c_str(),
      storage.storage.device.c_str(),
      storage.probe.has_value()
          ? std::to_string(storage.probe->median.count()).c_str()
          : "none");
  Check(table->LoadResident(&error), error.c_str());
  Check(table->Resident(), "the table is resident after the load");
  std::filesystem::remove(path);
  const std::vector<std::uint32_t> ids{0, 299, 150, 0};
  std::vector<float> out(ids.size() * dim, -1.0F);
  q::NgramCounters counters;
  const std::array owner{q::NgramGatherOwner{ids.size(), &counters}};
  Check(table->StartRead(ids, out, owner) && table->WaitRead(),
        "promoted gather completes");
  bool same = true;
  for (std::size_t j = 0; j < ids.size(); ++j)
    for (std::uint32_t i = 0; i < dim; ++i)
      same = same && out[j * dim + i] == expected(ids[j], i);
  Check(same, "promoted rows keep their values");
  Check(counters.Load().disk_reads == 0, "promoted gathers read no disk");

  // A short file fails the load; the table still serves the rows it has.
  write(rows - 1);
  table =
      OpenTable(path, offset, rows, dim, gufo::core::GgmlType::kBF16, &error);
  Check(table != nullptr, error.c_str());
  if (!table)
    return;
  error.clear();
  Check(!table->LoadResident(&error) && !error.empty(),
        "a short table fails its resident load");
  Check(!table->Resident(), "a failed load stays on demand");
  const std::vector<std::uint32_t> some{3, 298};
  std::vector<float> got(some.size() * dim, -1.0F);
  Check(table->Read(some, got), "on-demand reads continue after a failed load");
  Check(got[dim + 5] == expected(298, 5),
        "on-demand value after a failed load");
  const std::vector<std::uint32_t> missing{299};
  Check(!table->Read(missing, std::span<float>(got).first(dim)),
        "the missing row still fails");
}

// Split rows fetched by an OpenEncoded row reader must decode
// identically across cold, duplicate, cached, and error-recovery gathers.
void TestReaderRows() {
  TemporaryDirectory temp("qwen-ngram-custom");
  const auto path = temp.path() / "split_rows.bin";
  constexpr std::uint32_t dim = 32;
  constexpr std::uint32_t rows = 64;
  constexpr std::size_t row_bytes = sizeof(float) + dim;
  constexpr std::uint64_t scale_off = 128;
  constexpr std::uint64_t data_off = 4096;
  {
    std::ofstream file(path, std::ios::binary);
    std::vector<char> pad(data_off + rows * dim, 0);
    file.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    file.seekp(scale_off);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float sc = (r % 2 == 0) ? 0.5F : -1.25F;
      file.write(reinterpret_cast<const char*>(&sc), sizeof(sc));
    }
    file.seekp(data_off);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t c = 0; c < dim; ++c) {
        const auto v = static_cast<std::uint8_t>((r * 5 + c * 3) % 256);
        file.put(static_cast<char>(v));
      }
    }
    Check(file.good(), "custom split fixture written");
  }

  const auto file = gufo::platform::OpenReadFile(path);
  Check(gufo::platform::FileValid(file), "open custom split file");
  if (!gufo::platform::FileValid(file))
    return;

  std::atomic<std::uint32_t> read_calls{0};
  std::atomic<bool> fail_reads{false};
  auto read_exact = [](gufo::platform::PlatformFile f, std::uint64_t off,
                       std::uint8_t* dst, std::size_t n) -> bool {
    std::size_t done = 0;
    std::error_code ec;
    while (done < n) {
      const std::size_t got =
          gufo::platform::ReadAt(f, off + done, dst + done, n - done, ec);
      if (got == 0 && ec == std::errc::interrupted)
        continue;
      if (got == 0)
        return false;
      done += got;
    }
    return true;
  };
  auto reader = [&](gufo::platform::PlatformFile f, std::uint32_t row,
                    std::uint8_t* dst, std::size_t rb) -> bool {
    read_calls.fetch_add(1, std::memory_order_relaxed);
    if (fail_reads.load(std::memory_order_relaxed) || rb < row_bytes)
      return false;
    return read_exact(f, scale_off + std::uint64_t{row} * sizeof(float), dst,
                      sizeof(float)) &&
           read_exact(f, data_off + std::uint64_t{row} * dim,
                      dst + sizeof(float), dim);
  };
  auto decoder = [](const std::uint8_t* src, std::uint32_t, float* dst) {
    float sc = 0.0F;
    std::memcpy(&sc, src, sizeof(sc));
    for (std::uint32_t c = 0; c < dim; ++c)
      dst[c] = sc * static_cast<float>(
                        static_cast<int>(src[sizeof(float) + c]) - 128);
  };

  std::string error;
  Check(q::NgramTable::OpenEncoded(file, 0, rows, dim, row_bytes, {}, &error,
                                   reader) == nullptr,
        "OpenEncoded reader rejects empty decoder");
  Check(q::NgramTable::OpenEncoded(file, 0, rows, 0, row_bytes, decoder, &error,
                                   reader) == nullptr,
        "OpenEncoded reader rejects zero dim");
  Check(q::NgramTable::OpenEncoded(file, 0, rows, dim, 0, decoder, &error,
                                   reader) == nullptr,
        "OpenEncoded reader rejects zero row_bytes");

  auto table = q::NgramTable::OpenEncoded(file, scale_off, rows, dim, row_bytes,
                                          decoder, &error, reader);
  gufo::platform::CloseFile(file);
  Check(table != nullptr, error.c_str());
  if (table) {
    const auto verify_ids = [&](std::span<const std::uint32_t> ids) {
      std::vector<float> out(ids.size() * dim + 8, -77.0F);
      Check(table->Read(ids, std::span(out).first(ids.size() * dim)),
            "OpenEncoded reader gather completes");
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const float sc = (ids[i] % 2 == 0) ? 0.5F : -1.25F;
        for (std::uint32_t c = 0; c < dim; ++c) {
          const float expected =
              sc * static_cast<float>(
                       static_cast<int>((ids[i] * 5 + c * 3) % 256) - 128);
          Check(out[i * dim + c] == expected,
                "OpenEncoded reader decoded value");
        }
      }
      for (std::size_t i = ids.size() * dim; i < out.size(); ++i)
        Check(out[i] == -77.0F, "OpenEncoded reader output guard");
    };

    const std::array<std::uint32_t, 6> warm{0, 17, 63, 17, 0, 5};
    verify_ids(warm);
    Check(read_calls.load() == 4,
          "OpenEncoded reader deduplicates cold gather");
    verify_ids(warm);
    Check(read_calls.load() == 4,
          "OpenEncoded reader serves repeat gather from cache");

    const std::array<std::uint32_t, 1> oob{rows};
    std::vector<float> tmp(dim);
    Check(!table->Read(oob, tmp),
          "OpenEncoded reader rejects out-of-range row");

    fail_reads.store(true);
    const std::array<std::uint32_t, 1> uncached{33};
    Check(!table->Read(uncached, tmp),
          "OpenEncoded reader propagates reader failure");
    fail_reads.store(false);
    verify_ids(uncached);
    table.reset();
  }
}
}  // namespace

int main() {
  TestReplacedPath();
  TestHash();
  TestRemainders();
  TestBf16Bits();
  TestTable();
  TestQuantizedRows();
  TestQ8Rows();
  TestDistantRows();
  TestCounters();
  TestResidentTable();
  TestResidentReaderRows();
  TestPlacement();
  TestPleResidentEnvParsing();
  TestPromoteAfterOpen();
  TestReaderRows();
  if (failures != 0) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
