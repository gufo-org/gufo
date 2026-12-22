// Portable trace sink checks. The full-disk rollback needs RLIMIT_FSIZE and
// lives in trace_posix_test.cpp.

#include "src/runtime/logging/trace.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/env.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

using gufo::server::Trace;
namespace fs = std::filesystem;

void WriteRecord(std::string_view event, std::string_view text) {
  auto record = Trace::Record(event, "r1");
  record["text"] = std::string(text);
  Trace::Write(record);
}

std::vector<std::string> Lines(const fs::path& path) {
  std::vector<std::string> lines;
  std::ifstream input(path);
  for (std::string line; std::getline(input, line);) {
    lines.push_back(line);
  }
  return lines;
}

// Each record is one JSON line; reopening appends after earlier records, and
// records written after Close are dropped.
void TestRecordsAppendAsJsonLines() {
  const TemporaryDirectory directory("gufo-trace");
  const auto path = directory.path() / "trace.jsonl";

  assert(!Trace::Enabled());
  assert(!Trace::Open(path.string()).has_value());
  assert(Trace::Enabled());
  WriteRecord("first", "one");
  Trace::Close();
  assert(!Trace::Enabled());
  WriteRecord("dropped", "closed");

  assert(!Trace::Open(path.string()).has_value());
  WriteRecord("second", std::string(4096, 'x'));
  Trace::Close();

  const auto lines = Lines(path);
  assert(lines.size() == 2);
  const auto first = gufo::json::parse(lines[0]);
  assert(first.member_str("event") == "first");
  assert(first.member_str("request") == "r1");
  assert(first.member_str("text") == "one");
  assert(!first.member_str("time").empty());
  const auto second = gufo::json::parse(lines[1]);
  assert(second.member_str("event") == "second");
  assert(second.member_str("text") == std::string(4096, 'x'));
}

// A path that cannot be opened reports why and leaves the sink disabled.
void TestOpenFailureReportsReason() {
  const TemporaryDirectory directory("gufo-trace-missing");
  const auto path = directory.path() / "missing" / "trace.jsonl";
  const auto error = Trace::Open(path.string());
  assert(error.has_value() && !error->empty());
  assert(!Trace::Enabled());
}

}  // namespace

int main() {
  gufo::platform::SetEnv("NO_COLOR", "1");
  TestRecordsAppendAsJsonLines();
  TestOpenFailureReportsReason();
  std::cout << "Trace sink checks passed.\n";
}
