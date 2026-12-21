// Checks the safetensors header reader (src/formats/safetensors) through its
// C++ interface, gufo::safetensors::Parse, with expected results. The
// crate's Rust tests check generated headers, every truncation and
// deterministic mutations against the format's rules, each rule, the check
// order and the C ABI. Safetensors files given as arguments must open and
// are timed.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/safetensors/cpp/safetensors.hpp"
#include "src/platform/os/mapped_file.hpp"

namespace {

namespace st = gufo::safetensors;
using Bytes = std::vector<std::byte>;

int failures = 0;

void Fail(const std::string& message) {
  if (++failures <= 25)
    std::cerr << "FAIL: " << message << '\n';
}

void Check(bool condition, const std::string& what) {
  if (!condition)
    Fail(what);
}

Bytes File(std::uint64_t length, std::string_view header,
           std::uint64_t payload) {
  Bytes file(8 + header.size() + payload);
  for (unsigned index = 0; index < 8; ++index)
    file[index] = static_cast<std::byte>(length >> (index * 8U));
  std::memcpy(file.data() + 8, header.data(), header.size());
  for (std::uint64_t index = 0; index < payload; ++index)
    file[8 + header.size() + index] = static_cast<std::byte>(index * 7 + 1);
  return file;
}

Bytes File(std::string_view header, std::uint64_t payload) {
  return File(header.size(), header, payload);
}

std::string Entry(std::string_view dtype, std::string_view shape,
                  std::string_view offsets) {
  std::string entry = "{";
  for (auto [key, value] : {std::pair{"dtype", dtype},
                            {"shape", shape},
                            {"data_offsets", offsets}}) {
    if (value.empty())
      continue;
    if (entry.size() > 1)
      entry += ',';
    entry.append("\"").append(key).append("\":").append(value);
  }
  return entry + "}";
}

std::string Offsets(std::uint64_t begin, std::uint64_t end) {
  return "[" + std::to_string(begin) + "," + std::to_string(end) + "]";
}

// Every type the reader knows, in value order.
std::vector<st::Dtype> Dtypes() {
  std::vector<st::Dtype> dtypes;
  for (unsigned index = 0; !st::Name(static_cast<st::Dtype>(index)).empty();
       ++index)
    dtypes.push_back(static_cast<st::Dtype>(index));
  return dtypes;
}

void Interface() {
  const std::string header =
      "{\"b\":" + Entry("\"F32\"", "[2]", "[2,10]") +
      ",\"__metadata__\":{\"k\":\"v\",\"format\":\"pt\"},\"a\":" +
      Entry("\"U8\"", "[2]", "[0,2]") + "}";
  const auto file = File(header, 10);
  const auto parsed = st::Parse(file);
  Check(parsed.payload_offset == 8 + header.size(), "payload offset");
  Check(parsed.tensors.size() == 2 && parsed.tensors[0].name == "b" &&
            parsed.tensors[0].dtype == st::Dtype::kF32 &&
            parsed.tensors[0].shape == std::vector<std::uint64_t>{2} &&
            parsed.tensors[0].begin == 2 && parsed.tensors[0].end == 10 &&
            parsed.tensors[1].name == "a",
        "tensors in header order");
  Check(parsed.metadata ==
            std::vector<std::pair<std::string, std::string>>{{"k", "v"},
                                                             {"format", "pt"}},
        "metadata in header order");
  // The same through the two steps a reader without a mapping takes.
  const auto length = st::HeaderLength(std::span(file).first(8), file.size());
  const auto stepped =
      st::ParseHeader(std::span(file).subspan(8, length), file.size());
  Check(length == header.size() && stepped.tensors.size() == 2,
        "header length and parse");
  // A tensor without elements holds no bytes, here at the end of the
  // payload.
  try {
    const auto empty =
        st::Parse(File("{\"a\":" + Entry("\"U8\"", "[2]", "[0,2]") +
                           ",\"e\":" + Entry("\"F32\"", "[3,0]", "[2,2]") + "}",
                       2));
    Check(empty.tensors.size() == 2 &&
              empty.tensors[1].shape == std::vector<std::uint64_t>{3, 0} &&
              empty.tensors[1].begin == 2 && empty.tensors[1].end == 2,
          "tensor without elements");
  } catch (const st::Error& error) {
    Fail(std::string("tensor without elements: ") + error.what());
  }
  // Names and sizes as the Rust reader knows them, for all 22 types of
  // safetensors 0.8: 8 elements of each type take exactly its bits in bytes.
  const auto dtypes = Dtypes();
  Check(dtypes.size() == 22 && dtypes.back() == st::Dtype::kF8E5M2Fnuz,
        "22 types");
  for (const auto dtype : dtypes) {
    const auto bits = st::Bits(dtype);
    const auto typed =
        File("{\"t\":" +
                 Entry("\"" + std::string(st::Name(dtype)) + "\"", "[8]",
                       Offsets(0, bits)) +
                 "}",
             bits);
    try {
      const auto read = st::Parse(typed);
      Check(read.tensors.size() == 1 && read.tensors[0].dtype == dtype,
            "type " + std::string(st::Name(dtype)));
    } catch (const st::Error& error) {
      Fail("type " + std::string(st::Name(dtype)) + ": " + error.what());
    }
  }
  // A value that names no type has no name and no size.
  Check(st::Name(static_cast<st::Dtype>(255)).empty() &&
            st::Bits(static_cast<st::Dtype>(255)) == 0 &&
            st::Name(static_cast<st::Dtype>(dtypes.size())).empty(),
        "unknown type value");
  const auto expect = [](std::span<const std::byte> bad, st::Reason reason,
                         std::string_view name, std::string_view what) {
    try {
      (void)st::Parse(bad);
      Fail("accepted " + std::string(what));
    } catch (const st::Error& error) {
      Check(error.reason() == reason && error.name() == name &&
                error.what() == what,
            "error: " + std::string(error.what()));
    }
  };
  const auto unknown =
      File("{\"t\":" + Entry("\"Q4\"", "[1]", "[0,1]") + "}", 1);
  // The reader says what is wrong; the crate's tests cover each message.
  expect(unknown, st::Reason::kDtype, "t",
         "invalid safetensors header: t: unsupported dtype \"Q4\"");
  expect(File("{\"t\":" + Entry("\"U8\"", "[1]", "[0,1]") + "}", 2),
         st::Reason::kTrailing, "",
         "invalid safetensors header: payload continues after the last tensor");
  expect(File("{\"a\":" + Entry("\"U8\"", "[2]", "[0,2]") +
                  ",\"b\":" + Entry("\"U8\"", "[1]", "[1,2]") + "}",
              2),
         st::Reason::kOverlap, "b",
         "invalid safetensors header: b: data overlaps that of a");
  expect(File("{\"a\":" + Entry("\"U8\"", "[2]", "[0,2]") +
                  ",\"e\":" + Entry("\"F32\"", "[0]", "[1,1]") + "}",
              2),
         st::Reason::kOverlap, "e",
         "invalid safetensors header: e: offset lies inside the data of a");
  expect(File("[1]", 0), st::Reason::kNotObject, "",
         "invalid safetensors header: not a JSON object");
  expect(Bytes(4), st::Reason::kFile, "",
         "invalid safetensors file: shorter than the 8-byte header length");
  try {
    (void)st::Parse(File("{\"t\":", 0));
    Fail("accepted broken JSON");
  } catch (const st::Error& error) {
    Check(error.reason() == st::Reason::kJson &&
              std::string_view(error.what())
                  .starts_with("invalid safetensors header: not JSON: "),
          "JSON error: " + std::string(error.what()));
  }
}

// Opens the files given as arguments and times their headers: the best of
// `rounds` runs of the reader.
void Files(int argc, char** argv) {
  constexpr int kRounds = 30;
  std::cout << "file\theader KiB\ttensors\treader us\n";
  for (int index = 1; index < argc; ++index) {
    gufo::platform::RawMappedFile mapped;
    if (!mapped.Open(argv[index])) {
      Fail(std::string("cannot map ") + argv[index]);
      continue;
    }
    const std::span file(static_cast<const std::byte*>(mapped.data),
                         mapped.size);
    double best = 1e300;
    std::size_t tensors = 0;
    std::size_t header = 0;
    for (int round = 0; round < kRounds; ++round) {
      const auto start = std::chrono::steady_clock::now();
      try {
        const auto parsed = st::Parse(file);
        tensors = parsed.tensors.size();
        header = parsed.payload_offset - 8;
      } catch (const st::Error& error) {
        Fail(std::string(argv[index]) + ": " + error.what());
        tensors = 0;
        break;
      }
      best = std::min(best, std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - start)
                                .count());
    }
    if (tensors != 0)
      std::cout << argv[index] << '\t' << static_cast<double>(header) / 1024
                << '\t' << tensors << '\t' << best << '\n';
    mapped.Close();
  }
}
}  // namespace

int main(int argc, char** argv) {
  Files(argc, argv);
  Interface();
  if (failures != 0) {
    std::cerr << failures << " failures\n";
    return 1;
  }
  return 0;
}
