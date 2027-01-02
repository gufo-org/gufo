// Shape matching for Inkling 2 Mini GGUF tensors. No GPU, no model files.

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

#include "src/models/inkling2/tests/gguf_builder.hpp"
#include "src/models/inkling2/weights.hpp"
#include "tests/support/doctest.hpp"

namespace {

using gufo::models::inkling2::ShapeMatches;
using inkling2_test::BuildGguf;
using inkling2_test::Kv;
using inkling2_test::TensorSpec;
using Dims = std::vector<std::uint64_t>;

bool Matches(std::initializer_list<std::uint64_t> actual,
             std::initializer_list<std::uint64_t> expected) {
  return ShapeMatches(
      std::span<const std::uint64_t>(actual.begin(), actual.size()),
      std::span<const std::uint64_t>(expected.begin(), expected.size()));
}

TEST_CASE("ShapeMatches accepts trailing dimensions of 1") {
  // Exact shapes across 1-D, 2-D and 3-D tensors.
  CHECK(Matches({2304}, {2304}));
  CHECK(Matches({128}, {128}));
  CHECK(Matches({2304, 201024}, {2304, 201024}));
  CHECK(Matches({2304, 2304, 128}, {2304, 2304, 128}));

  // Trailing 1s from GGML writers that pad every tensor to four dimensions
  // (GgufReader keeps at least two dimensions, so 1-D arrives as [n, 1]).
  CHECK(Matches({2304, 1}, {2304}));
  CHECK(Matches({2304, 1, 1, 1}, {2304}));
  CHECK(Matches({128, 1}, {128}));
  CHECK(Matches({1, 1}, {1}));
  CHECK(Matches({2304, 3, 1, 1}, {2304, 3}));
  CHECK(Matches({2304, 2304, 128, 1}, {2304, 2304, 128}));
  CHECK(Matches({2304, 1, 1}, {2304, 1}));
}

TEST_CASE("ShapeMatches rejects mismatched lengths and ranks") {
  // Wrong 1-D length, with or without trailing 1s.
  CHECK_FALSE(Matches({1024}, {2304}));
  CHECK_FALSE(Matches({1024, 1}, {2304}));
  CHECK_FALSE(Matches({1024, 1, 1, 1}, {2304}));

  // Non-unit extra dimension or transposed leading 1.
  CHECK_FALSE(Matches({2304, 2}, {2304}));
  CHECK_FALSE(Matches({2304, 2, 1}, {2304}));
  CHECK_FALSE(Matches({2304, 1, 2}, {2304}));
  CHECK_FALSE(Matches({1, 2304}, {2304}));
  CHECK_FALSE(Matches({1, 2304, 1}, {2304}));

  // Fewer dimensions than expected (never pad actual up to expected).
  CHECK_FALSE(Matches({2304}, {2304, 1}));
  CHECK_FALSE(Matches({2304}, {2304, 3}));
  CHECK_FALSE(Matches({1}, {1, 1}));
  CHECK_FALSE(Matches({2304, 2304}, {2304, 2304, 1}));

  // Swapped 2-D dimensions and empty shapes.
  CHECK_FALSE(Matches({201024, 2304}, {2304, 201024}));
  CHECK_FALSE(Matches({}, {2304}));
  CHECK_FALSE(Matches({2304}, {}));
}

TEST_CASE("GgufReader padded 1-D tensors match Inkling 2 shapes") {
  const std::vector<Kv> kvs = {
      {"general.architecture", std::string("inkling2_loop")},
  };
  const std::vector<TensorSpec> tensors = {
      {"exact_1d", {8}, 0, 8 * sizeof(float)},
      {"padded_1d", {8, 1, 1, 1}, 0, 8 * sizeof(float)},
      {"two_col", {8, 2, 1, 1}, 0, 16 * sizeof(float)},
      {"wrong_len", {4, 1, 1, 1}, 0, 4 * sizeof(float)},
      {"leading_one", {1, 8, 1, 1}, 0, 8 * sizeof(float)},
  };
  const auto image = BuildGguf(kvs, tensors);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
  REQUIRE_MESSAGE(reader != nullptr, error);

  const Dims expect_1d = {8};
  const Dims expect_2d = {8, 3};

  const auto* exact = reader->FindTensor("exact_1d");
  REQUIRE(exact != nullptr);
  CHECK(exact->dimensions == Dims{8});
  CHECK(ShapeMatches(exact->dimensions, expect_1d));
  CHECK_FALSE(ShapeMatches(exact->dimensions, expect_2d));

  const auto* padded = reader->FindTensor("padded_1d");
  REQUIRE(padded != nullptr);
  // GgufReader drops trailing 1s down to 2 dimensions (#2663).
  CHECK(padded->dimensions == Dims{8, 1});
  CHECK(ShapeMatches(padded->dimensions, expect_1d));
  CHECK_FALSE(ShapeMatches(padded->dimensions, expect_2d));

  const auto* two_col = reader->FindTensor("two_col");
  REQUIRE(two_col != nullptr);
  CHECK(two_col->dimensions == Dims{8, 2});
  CHECK_FALSE(ShapeMatches(two_col->dimensions, expect_1d));

  const auto* wrong_len = reader->FindTensor("wrong_len");
  REQUIRE(wrong_len != nullptr);
  CHECK(wrong_len->dimensions == Dims{4, 1});
  CHECK_FALSE(ShapeMatches(wrong_len->dimensions, expect_1d));

  const auto* leading_one = reader->FindTensor("leading_one");
  REQUIRE(leading_one != nullptr);
  CHECK(leading_one->dimensions == Dims{1, 8});
  CHECK_FALSE(ShapeMatches(leading_one->dimensions, expect_1d));
}

}  // namespace
