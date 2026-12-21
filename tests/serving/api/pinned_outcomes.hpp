// Expected outcomes for the request tests, which replaced comparisons with
// frozen copies of the C++ handlers the Rust decoders replaced. A test pins
// the outcome of each fixed edge body and the count of each class of
// outcomes of its generated bodies. Run with --record, it prints them for
// tests/serving/api/record_outcomes.py instead of checking them.
#pragma once

#include <cstddef>
#include <cstdio>
#include <exception>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/api_routes.hpp"

namespace gufo::test {

inline std::string Printable(std::string_view text, std::size_t limit = 600) {
  std::string out;
  for (const unsigned char c : text.substr(0, limit)) {
    if (c < 0x20 || c >= 0x7F) {
      char escape[8];
      std::snprintf(escape, sizeof(escape), "\\x%02x", c);
      out += escape;
    } else {
      out += static_cast<char>(c);
    }
  }
  if (text.size() > limit)
    out += "...";
  return out;
}

inline std::string Hex(std::string_view text) {
  std::string out;
  for (const unsigned char c : text) {
    char digits[3];
    std::snprintf(digits, sizeof(digits), "%02x", c);
    out += digits;
  }
  return out;
}

// The status of a response, with its error's code and message when its body
// is a JSON error object, or the start of its body otherwise.
inline std::string StatusOutcome(const server::HttpResponse& response) {
  std::ostringstream out;
  out << response.status;
  if (response.status == 200)
    return out.str();
  try {
    const json::Value root = json::parse(response.body);
    const json::Value* error = root.find("error");
    if (error != nullptr && error->is_object()) {
      out << ' ' << error->member_str("code") << ": "
          << error->member_str("message");
      return out.str();
    }
  } catch (const std::exception&) {
  }
  out << " body: " << Printable(response.body, 300);
  return out.str();
}

// Fisher-Yates with `random() % bound`, the same on every standard library,
// unlike std::shuffle.
template<class Items, class Random>
void Shuffle(Items& items, Random& random) {
  for (std::size_t index = items.size(); index > 1; --index)
    std::swap(items[index - 1], items[random() % index]);
}

// The first line of an outcome, or "200" for any accepted one: the class
// generated bodies are counted by.
inline std::string ClassOf(const std::string& outcome) {
  return outcome.starts_with("200") ? "200"
                                    : outcome.substr(0, outcome.find('\n'));
}

class PinnedOutcomes {
public:
  PinnedOutcomes(int argc, char** argv, std::span<const std::string_view> edges,
                 std::span<const std::pair<std::string_view, int>> classes)
      : print_(argc > 1 && std::string_view(argv[1]) == "--record"),
        edges_(edges) {
    for (const auto& [name, count] : classes)
      expected_.emplace(name, count);
  }

  // The outcome of the next fixed edge body.
  void Edge(std::string_view body, const std::string& outcome) {
    const std::size_t index = edge_++;
    if (print_) {
      std::printf("EDGE %s\n", Hex(outcome).c_str());
    } else if (index >= edges_.size()) {
      Fail("edge body " + std::to_string(index) + " has no outcome");
    } else if (outcome != edges_[index]) {
      Fail("edge body " + std::to_string(index) + ": " + Printable(body) +
           "\nexpected: " + Printable(edges_[index], 2000) +
           "\nactual: " + Printable(outcome, 2000));
    }
  }

  // The class of a generated body's outcome, such as ClassOf gives.
  void Generated(const std::string& class_name) {
    ++classes_[class_name];
    ++generated_;
  }

  // Compares the counts, or prints them; the exit status.
  int Finish() {
    if (print_) {
      for (const auto& [name, count] : classes_)
        std::printf("CLASS %d %s\n", count, Hex(name).c_str());
      return 0;
    }
    if (edge_ != edges_.size())
      Fail(std::to_string(edge_) + " edge bodies, " +
           std::to_string(edges_.size()) + " outcomes");
    for (const auto& [name, count] : classes_) {
      const auto found = expected_.find(name);
      const int want = found == expected_.end() ? 0 : found->second;
      if (count != want)
        Fail(std::to_string(count) + " generated bodies, expected " +
             std::to_string(want) + ": " + Printable(name));
    }
    for (const auto& [name, count] : expected_)
      if (!classes_.contains(name))
        Fail("no generated body, expected " + std::to_string(count) + ": " +
             Printable(name));
    std::printf("%zu edge bodies, %d generated, %d failures\n", edge_,
                generated_, failures_);
    return failures_ == 0 ? 0 : 1;
  }

private:
  void Fail(const std::string& message) {
    if (++failures_ <= 20)
      std::printf("FAIL: %s\n", message.c_str());
  }

  bool print_;
  std::span<const std::string_view> edges_;
  std::map<std::string, int> expected_;
  std::map<std::string, int> classes_;
  std::size_t edge_ = 0;
  int generated_ = 0;
  int failures_ = 0;
};

}  // namespace gufo::test
