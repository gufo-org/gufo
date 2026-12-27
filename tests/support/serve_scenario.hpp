#pragma once

// Records what fixed scenarios of a `gufo serve` modality do and compares the
// transcript with a golden. A golden is recorded from the service a Rust
// crate replaced, with `--record`.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>

namespace gufo::test {

namespace fs = std::filesystem;

inline std::ostringstream transcript;

/// Starts a section, which a golden compares on its own.
inline void Section(std::string_view name) {
  transcript << "=== " << name << " ===\n";
}

inline void Write(const fs::path& path, std::string_view text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

/// Records what a launch logged, without the clock, this machine's memory
/// and queues, and the scratch directory `base`.
inline void RecordLog(std::string log, const fs::path& base) {
  log = std::regex_replace(
      log, std::regex(R"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d )"), "");
  log =
      std::regex_replace(log, std::regex(R"((\w+_(?:mib|ms|us))=\d+)"), "$1=N");
  // Other processes' queues can add a warning.
  log = std::regex_replace(
      log, std::regex(R"([^\n]*event=queue_budget_exceeded[^\n]*\n)"), "");
  // Depends on the locked-memory limit of the machine.
  log = std::regex_replace(
      log, std::regex(R"([^\n]*cannot pin host memory[^\n]*\n)"), "");
  log = std::regex_replace(log, std::regex(R"(event=queue_budget[^\n]*)"),
                           "event=queue_budget ...");
  // GPU memory fields depend on the build and the driver.
  log = std::regex_replace(log, std::regex(R"( (?:gpu|gtt)_\w+=N)"), "");
  std::ranges::replace(log, '\\', '/');
  const std::string root = base.generic_string();
  for (auto at = log.find(root); at != std::string::npos; at = log.find(root))
    log.replace(at, root.size(), "<base>");
  std::istringstream lines(log);
  for (std::string line; std::getline(lines, line);)
    transcript << "  | " << line << '\n';
}

/// The sections of a golden, by name.
inline std::map<std::string, std::string> Sections(std::istream& golden) {
  std::map<std::string, std::string> sections;
  std::string* current = nullptr;
  for (std::string line; std::getline(golden, line);) {
    if (line.ends_with('\r'))
      line.pop_back();
    if (line.starts_with("=== "))
      current = &sections[line];
    else if (current != nullptr)
      *current += line + '\n';
  }
  return sections;
}

inline int Compare(std::istream& golden) {
  const auto expected = Sections(golden);
  std::istringstream recorded(transcript.str());
  int failures = 0;
  for (const auto& [name, actual] : Sections(recorded)) {
    const auto found = expected.find(name);
    if (found == expected.end()) {
      std::cerr << name << " has no expected transcript\n";
      ++failures;
      continue;
    }
    std::istringstream want_lines(found->second);
    std::istringstream got_lines(actual);
    for (int number = 1;; ++number) {
      std::string want;
      std::string got;
      const bool more_want = static_cast<bool>(std::getline(want_lines, want));
      const bool more_got = static_cast<bool>(std::getline(got_lines, got));
      if (!more_want && !more_got)
        break;
      if (more_want != more_got || want != got) {
        std::cerr << name << " differs at line " << number
                  << "\n  expected: " << (more_want ? want : "<end>")
                  << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
        ++failures;
        break;
      }
    }
  }
  return failures;
}

/// Ends a test's `main`: prints the transcript for `--record`, else compares
/// it with the golden.
inline int Finish(int argc, char** argv, std::string_view test,
                  const fs::path& golden_path) {
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(golden_path, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << test << ": " << failures << " section(s) differ\n";
    return 1;
  }
  std::cout << test << ": ok\n";
  return 0;
}

}  // namespace gufo::test
