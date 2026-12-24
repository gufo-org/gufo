// Times the grammar engine over a real vocabulary, and records what it admits.
//
//   constraint_bench time VOCAB qwen|dsml [REPS]
//   constraint_bench record VOCAB SCHEMAS.jsonl [STEPS]
//
// VOCAB holds a little-endian u32 token count, then per token a u8 stop flag,
// a u32 length and that many bytes. `time` prints one line per case: the cost
// per token of accepting it, of its mask while the cache is empty and once it
// is filled, and of the forced tokens; `compile` builds the grammar. `record`
// reads one JSON object per line ({"schema":...} and optional "texts") and
// prints, per grammar, a digest of the compiled rules, then for each step of
// its texts and of a seeded walk over admitted tokens a digest of the mask,
// the forced bytes and tokens, and any error. Two builds that print the same
// text admit the same output.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/constraint/json_constraint_describe.hpp"
#include "tests/runtime/constraint/typed_tagged_syntax.hpp"

namespace {

using namespace gufo::sampling;
using gufo::json::parse;
using Clock = std::chrono::steady_clock;
using Grammar = std::shared_ptr<const JsonConstraint>;

struct Vocabulary {
  std::vector<ConstraintVocabulary::Piece> pieces;
  std::unordered_map<std::string_view, std::uint32_t> ids;
  std::size_t longest{0};
  std::shared_ptr<const ConstraintVocabulary> trie;

  explicit Vocabulary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const auto u32 = [&] {
      unsigned char b[4]{};
      in.read(reinterpret_cast<char*>(b), 4);
      return b[0] | b[1] << 8U | b[2] << 16U |
             static_cast<unsigned>(b[3]) << 24U;
    };
    const auto count = u32();
    if (!in || count == 0)
      throw std::runtime_error("cannot read vocabulary " + path);
    for (std::uint32_t i = 0; i < count; ++i) {
      const bool stop = in.get() != 0;
      std::string text(u32(), '\0');
      in.read(text.data(), static_cast<std::streamsize>(text.size()));
      pieces.push_back({std::move(text), stop});
    }
    if (!in)
      throw std::runtime_error("truncated vocabulary " + path);
    for (std::uint32_t i = 0; i < count; ++i) {
      longest = std::max(longest, pieces[i].text.size());
      if (!pieces[i].stop && !pieces[i].text.empty())
        ids.emplace(pieces[i].text, i);
    }
    trie = std::make_shared<const ConstraintVocabulary>(
        count, [&](std::uint32_t id) { return pieces[id]; });
  }

  // Longest match first: valid tokens, if not always the model's own.
  std::vector<std::uint32_t> Tokens(std::string_view text) const {
    std::vector<std::uint32_t> out;
    while (!text.empty()) {
      auto length = std::min(longest, text.size());
      while (length && !ids.contains(text.substr(0, length)))
        --length;
      if (!length)
        throw std::runtime_error("text has no tokens");
      out.push_back(ids.at(text.substr(0, length)));
      text.remove_prefix(length);
    }
    return out;
  }
};

std::uint64_t Hash(std::string_view bytes) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const unsigned char byte : bytes)
    hash = (hash ^ byte) * 1099511628211ULL;
  return hash;
}

template<class Mask>
std::uint64_t MaskHash(const Mask& mask) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < mask.size(); ++i)
    if (mask[i] != 0)
      hash = (hash ^ i) * 1099511628211ULL;
  return hash;
}

JsonConstraint::WhitespaceStyle Compact() {
  JsonConstraint::WhitespaceStyle style;
  style.has_open = style.has_colon = style.has_comma = style.has_close = true;
  return style;
}

JsonConstraint::WhitespaceStyle Pretty() {
  auto style = Compact();
  style.after_open = style.after_comma = "\n  ";
  style.after_colon = " ";
  style.before_close = "\n";
  return style;
}

// ---- time ----

double Nanoseconds(Clock::duration time, std::size_t count) {
  return std::chrono::duration<double, std::nano>(time).count() /
         static_cast<double>(std::max<std::size_t>(count, 1));
}

double Median(std::vector<double> values) {
  std::ranges::sort(values);
  return values[values.size() / 2];
}

void Time(const char* name, const Vocabulary& vocabulary,
          const std::function<Grammar(int)>& build, std::string_view text,
          int reps) {
  std::vector<double> compile, accept, cold, warm, forced;
  const auto tokens = vocabulary.Tokens(text);
  const auto style = Compact();
  std::size_t forced_tokens = 0;
  std::uint64_t digest = 0;
  for (int rep = 0; rep < reps; ++rep) {
    auto start = Clock::now();
    const auto grammar = build(rep);
    compile.push_back(Nanoseconds(Clock::now() - start, 1));
    TokenConstraint constraint;
    constraint.grammar = grammar;
    constraint.vocabulary = vocabulary.trie;
    std::vector<JsonConstraint::State> states{grammar->Start()};
    start = Clock::now();
    for (const auto token : tokens)
      states.push_back(vocabulary.trie->Accept(*grammar, states.back(), token));
    accept.push_back(Nanoseconds(Clock::now() - start, tokens.size()));
    for (auto* times : {&cold, &warm}) {
      start = Clock::now();
      for (const auto& state : states)
        digest += constraint.Allowed(state)->size();
      times->push_back(Nanoseconds(Clock::now() - start, states.size()));
    }
    forced_tokens = 0;
    start = Clock::now();
    for (std::size_t i = 0; i < states.size(); ++i) {
      const char last = i ? vocabulary.pieces[tokens[i - 1]].text.back() : '\0';
      const auto bytes = grammar->ForcedPrefix(states[i], 128, &style, last);
      if (!bytes.empty())
        forced_tokens +=
            vocabulary.trie
                ->TokenizeForcedPrefix(*grammar, states[i], bytes, 16)
                .size();
    }
    forced.push_back(Nanoseconds(Clock::now() - start, states.size()));
  }
  std::printf(
      "%-14s tokens %5zu  accept %9.0f ns  mask-cold %11.0f ns  mask-warm "
      "%8.0f ns  forced %8.0f ns (%zu)  compile %8.0f us  [%llu]\n",
      name, tokens.size(), Median(accept), Median(cold), Median(warm),
      Median(forced), forced_tokens, Median(compile) / 1000,
      static_cast<unsigned long long>(digest));
  std::fflush(stdout);
}

// One call of a tool in the dialect's own syntax.
std::string Call(test::Dialect dialect, const std::string& name,
                 const std::vector<std::pair<std::string, std::string>>& args,
                 const std::vector<bool>& raw) {
  const auto& syntax = test::Syntax(dialect);
  const auto& tags = *syntax.tagged;
  std::string out =
      syntax.open + syntax.name_prefix + name + syntax.name_suffix;
  for (std::size_t i = 0; i < args.size(); ++i)
    out += tags.parameter_open + args[i].first +
           (raw[i] ? tags.raw_value_open : tags.typed_value_open) +
           args[i].second + tags.Close(args[i].first) +
           tags.parameter_separator;
  return out + syntax.close + syntax.block_close;
}

int RunTime(const Vocabulary& vocabulary, test::Dialect dialect, int reps) {
  const auto tool = [&](const std::string& name, const std::string& schema) {
    return [=](int rep) {
      // A description the grammar ignores keeps each compile uncached.
      auto value = parse(schema);
      value["description"] = std::to_string(rep);
      return test::WithTools(
          nullptr, {{name, test::ToolParameters(value, false, dialect)}}, true,
          false, dialect);
    };
  };
  const std::string simple =
      R"({"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]},"days":{"type":"integer","minimum":1,"maximum":14}},"required":["city"],"additionalProperties":false})";
  Time("simple-tool", vocabulary, tool("get_weather", simple),
       Call(dialect, "get_weather",
            {{"city", "Porto Alegre"}, {"unit", "celsius"}, {"days", "7"}},
            {true, true, false}),
       reps);

  std::string large = R"({"type":"object","properties":{)", order;
  std::vector<std::pair<std::string, std::string>> args;
  std::vector<bool> raw;
  for (int i = 0; i < 40; ++i) {
    const auto field = "field_" + std::to_string(i);
    large +=
        std::string(i ? "," : "") + "\"" + field +
        R"(":{"type":"object","properties":{"id":{"type":"string","pattern":"^[A-Z]{2}[0-9]{4}$"},"state":{"type":"string","enum":["open","closed","pending","rejected"]},"score":{"type":"number","minimum":0,"maximum":100},"tags":{"type":"array","items":{"type":"string","maxLength":32},"maxItems":8}},"required":["id","state"],"additionalProperties":false})";
    if (i % 4 == 0) {
      args.emplace_back(
          field,
          R"({"id": "AB1234", "state": "pending", "score": 42.5, "tags": ["red", "blue"]})");
      raw.push_back(false);
    }
  }
  large +=
      R"(},"required":["field_0","field_4"],"additionalProperties":false})";
  Time("large-tool", vocabulary, tool("update_records", large),
       Call(dialect, "update_records", args, raw), reps);

  std::string json = "{\"items\": [";
  for (int i = 0; i < 20; ++i)
    json += std::string(i ? ", " : "") + "{\"name\": \"entry " +
            std::to_string(i) +
            "\", \"value\": 3.25, \"ok\": true, \"next\": null}";
  json += "]}";
  Time(
      "free-json", vocabulary, [](int) { return JsonConstraint::Object(); },
      json, reps);

  std::string prose;
  while (prose.size() < 12000)
    prose +=
        "The quick brown fox jumps over the lazy dog, while 42 owls "
        "watch from the old oak tree. ";
  Time(
      "long-string", vocabulary,
      [](int rep) {
        auto schema = parse(
            R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})");
        schema["description"] = std::to_string(rep);
        return JsonConstraint::Compile(schema, false, true);
      },
      "{\"text\": \"" + prose + "\"}", reps);
  Time(
      "long-argument", vocabulary,
      tool(
          "write_file",
          R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})"),
      Call(dialect, "write_file", {{"path", "/tmp/a.txt"}, {"content", prose}},
           {true, true}),
      reps);
  return 0;
}

// ---- record ----

std::string Error(const std::exception& error) {
  const char* kind =
      dynamic_cast<const ConstraintRuntimeError*>(&error)  ? "runtime"
      : dynamic_cast<const std::invalid_argument*>(&error) ? "invalid"
                                                           : "other";
  return std::string("error ") + kind + ": " + error.what();
}

class Recorder {
public:
  Recorder(const Vocabulary& vocabulary, int steps)
      : vocabulary_(vocabulary), steps_(steps) {}

  // Also what a schema costs its request, and what comes of it when the
  // request has less left. Small budgets come first: a cached grammar is not
  // compiled again.
  using Work = JsonConstraint::RequestWork;
  void Record(const std::string& name,
              const std::function<Grammar(Work*)>& build,
              const std::vector<std::string>& texts) {
    const auto spend = [&](std::uint64_t budget) {
      Work work;
      work.left = budget;
      std::string outcome;
      try {
        const auto grammar = build(&work);
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%016llx",
                      Hex(Hash(DescribeJsonConstraint(*grammar))));
        outcome = buffer;
      } catch (const std::exception& error) {
        outcome = Error(error);
      }
      const auto used = budget - work.left;
      std::printf("%s.work %llu used %llu %s\n", name.c_str(), Hex(budget),
                  Hex(used), outcome.c_str());
      return used;
    };
    for (const std::uint64_t budget : {0, 20000, 60000, 200000, 1000000})
      spend(budget);
    const auto used = spend(Work().left);
    // Now from the cache, where it was compiled at all.
    spend(Work().left);
    spend(used);
    spend(used + 1);
    Record(name, [&] { return build(nullptr); }, texts);
  }

  void Record(const std::string& name, const std::function<Grammar()>& build,
              const std::vector<std::string>& texts) {
    Grammar grammar;
    try {
      grammar = build();
    } catch (const std::exception& error) {
      std::printf("%s %s\n", name.c_str(), Error(error).c_str());
      return;
    }
    if (!grammar) {
      std::printf("%s null\n", name.c_str());
      return;
    }
    std::printf("%s grammar %016llx prompt %016llx\n", name.c_str(),
                Hex(Hash(DescribeJsonConstraint(*grammar))),
                Hex(Hash(grammar->prompt())));
    TokenConstraint constraint;
    constraint.grammar = grammar;
    constraint.vocabulary = vocabulary_.trie;
    for (std::size_t i = 0; i < texts.size(); ++i)
      Walk(name + ".text" + std::to_string(i), constraint, texts[i]);
    for (std::uint64_t seed = 1; seed <= 2; ++seed)
      Walk(name + ".walk" + std::to_string(seed), constraint, std::nullopt,
           seed * 0x9e3779b97f4a7c15ULL);
  }

private:
  static unsigned long long Hex(std::uint64_t value) { return value; }

  void Walk(const std::string& name, const TokenConstraint& constraint,
            const std::optional<std::string>& text, std::uint64_t random = 0) {
    const auto& grammar = *constraint.grammar;
    const auto& trie = *constraint.vocabulary;
    std::vector<std::uint32_t> tokens;
    if (text)
      tokens = vocabulary_.Tokens(*text);
    std::string line = name;
    try {
      auto state = grammar.Start();
      char last = '\0';
      const auto limit = text ? tokens.size() + 1 : std::size_t(steps_);
      for (std::size_t step = 0; step < limit; ++step) {
        const auto mask = constraint.Allowed(state);
        const auto bits = constraint.LookupCachedBitmask(state);
        std::size_t count = 0, packed = 0;
        for (std::size_t i = 0; i < mask->size(); ++i) {
          count += (*mask)[i] != 0;
          packed += (bits->words[i / 32] >> (i % 32)) & 1U;
        }
        char buffer[96];
        std::snprintf(
            buffer, sizeof(buffer), " %016llx:%zu%s%s", Hex(MaskHash(*mask)),
            count, grammar.Complete(state) ? "c" : "",
            packed == count && bits->restricts == (count != mask->size())
                ? ""
                : "!bits");
        line += buffer;
        std::uint64_t forced = 0;
        std::size_t forced_tokens = 0;
        const auto compact = Compact(), pretty = Pretty();
        for (const JsonConstraint::WhitespaceStyle* style :
             {static_cast<const JsonConstraint::WhitespaceStyle*>(nullptr),
              &compact, &pretty}) {
          const auto bytes = grammar.ForcedPrefix(state, 128, style, last);
          forced = forced * 31 + Hash(bytes);
          for (const auto token :
               trie.TokenizeForcedPrefix(grammar, state, bytes, 16)) {
            forced = forced * 31 + token;
            ++forced_tokens;
          }
        }
        if (forced_tokens) {
          std::snprintf(buffer, sizeof(buffer), "+%zu.%08llx", forced_tokens,
                        Hex(forced & 0xffffffffULL));
          line += buffer;
        }
        std::uint32_t token = 0;
        if (text) {
          if (step == tokens.size())
            break;
          token = tokens[step];
        } else {
          random = random * 6364136223846793005ULL + 1442695040888963407ULL;
          auto pick = (random >> 33U) % count;
          while ((*mask)[token] == 0 || pick-- > 0)
            ++token;
        }
        if (trie.Allows(grammar, state, token) != ((*mask)[token] != 0))
          line += "!allows";
        const bool stop = vocabulary_.pieces[token].stop;
        state = trie.Accept(grammar, state, token);
        if (stop) {
          line += " stop";
          break;
        }
        if (!vocabulary_.pieces[token].text.empty())
          last = vocabulary_.pieces[token].text.back();
      }
    } catch (const std::exception& error) {
      line += " " + Error(error);
    }
    std::printf("%s\n", line.c_str());
  }

  const Vocabulary& vocabulary_;
  int steps_;
};

std::vector<std::pair<std::string, JsonConstraint::ToolSyntax>> Syntaxes() {
  using Syntax = JsonConstraint::ToolSyntax;
  using Tags = JsonConstraint::TaggedArguments;
  std::vector<std::pair<std::string, Syntax>> out;
  out.emplace_back("qwen",
                   JsonConstraint::Syntax(JsonConstraint::ToolFormat::kQwen));
  out.emplace_back("typed", test::TypedTaggedBlockSyntax());
  out.emplace_back("keyed", Syntax{.open = "<call>",
                                   .name_prefix = "<invoke name=\"",
                                   .name_suffix = "\">",
                                   .close = "</invoke>",
                                   .block_close = "</call>",
                                   .tagged = Tags{.parameter_open = "<",
                                                  .raw_value_open = ">",
                                                  .typed_value_open = ">",
                                                  .value_close_prefix = "</",
                                                  .value_close_suffix = ">",
                                                  .xml_item = "item"}});
  out.emplace_back("bare", Syntax{.open = "<|call>",
                                  .name_prefix = "call:",
                                  .close = "<call|>",
                                  .name_delimiters = "{",
                                  .values = {.string_open = "<|\"|>",
                                             .string_close = "<|\"|>",
                                             .bare_keys = true,
                                             .whitespace = false,
                                             .sorted_keys = true}});
  out.emplace_back("any-order", Syntax{.open = "[CALLS]",
                                       .name_suffix = "[ARGS]",
                                       .name_delimiters = "[{",
                                       .values = {.any_order_root = true}});
  out.emplace_back("keywords", Syntax{.open = "<|start|>[",
                                      .name_suffix = "(",
                                      .close = ")",
                                      .call_separator = ", ",
                                      .block_close = "]<|end|>",
                                      .name_delimiters = "( ",
                                      .values = {.string_open = "'",
                                                 .string_close = "'",
                                                 .keyword_root = true}});
  return out;
}

int RunRecord(const Vocabulary& vocabulary, const char* path, int steps) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error(std::string("cannot read ") + path);
  Recorder recorder(vocabulary, steps);
  const auto syntaxes = Syntaxes();
  std::string line;
  for (std::size_t row = 0; std::getline(in, line); ++row) {
    const auto input = parse(line);
    const auto& schema = *input.find("schema");
    std::vector<std::string> texts;
    if (const auto* list = input.find("texts"))
      for (const auto& text : list->items())
        texts.push_back(text.str());
    const auto name = std::to_string(row);
    for (const bool strict : {false, true}) {
      const std::string mode = strict ? ".strict" : ".loose";
      for (const bool open : {false, true})
        recorder.Record(
            name + mode + (open ? ".open" : ""),
            [&](Recorder::Work* work) {
              return JsonConstraint::Compile(schema, strict, open, work);
            },
            texts);
      recorder.Record(name + mode + ".json-tool",
                      [&](Recorder::Work* work) {
                        return JsonConstraint::ToolParameters(
                            schema, strict, JsonConstraint::ToolFormat::kJson,
                            work);
                      },
                      {});
      for (const auto& [label, syntax] : syntaxes)
        recorder.Record(name + mode + "." + label,
                        [&](Recorder::Work* work) {
                          return JsonConstraint::ToolParameters(schema, strict,
                                                                syntax, work);
                        },
                        {});
    }
    // The envelope, reasoning phases and combinations, for some schemas.
    if (row % 8 != 0)
      continue;
    const auto answer = [&]() -> Grammar {
      try {
        return JsonConstraint::Compile(schema, false, true);
      } catch (const std::invalid_argument&) {
        return JsonConstraint::Object();
      }
    }();
    for (const auto& [label, syntax] : syntaxes) {
      const auto tools = [&, &syntax = syntax] {
        return std::vector<JsonConstraint::Tool>{
            {"first", JsonConstraint::ToolParameters(schema, false, syntax)},
            {"second", JsonConstraint::OpenToolParameters(syntax)}};
      };
      for (int mode = 0; mode < 8; ++mode) {
        const auto build = [&, &syntax = syntax] {
          return JsonConstraint::WithTools((mode & 1) != 0 ? answer : nullptr,
                                           tools(), (mode & 2) != 0,
                                           (mode & 4) != 0, syntax);
        };
        const auto id = name + ".tools." + label + "." + std::to_string(mode);
        recorder.Record(id, build, {});
        recorder.Record(id + ".think",
                        [&] { return JsonConstraint::WithReasoning(build()); },
                        {"plan</think>", "a `<tool_call>` b"});
        recorder.Record(id + ".opener",
                        [&] {
                          return JsonConstraint::WithReasoning(
                              build(), "</think>", "<think>", mode & 1 ? 0 : 3,
                              (mode & 2) != 0);
                        },
                        {"<think>x</thi"});
      }
      recorder.Record(name + ".none." + label,
                      [&, &syntax = syntax] {
                        return JsonConstraint::WithoutTools(
                            syntax, row % 16 ? "<|end|>" : "");
                      },
                      {"a < b <", "<|end|"});
    }
    for (int mode = 0; mode < 8; ++mode)
      recorder.Record(name + ".tools.json." + std::to_string(mode),
                      [&] {
                        return JsonConstraint::WithTools(
                            (mode & 1) != 0 ? answer : nullptr,
                            {{"first", JsonConstraint::ToolParameters(
                                           schema, false,
                                           JsonConstraint::ToolFormat::kJson)}},
                            (mode & 2) != 0, (mode & 4) != 0);
                      },
                      {});
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  try {
    if (argc >= 4 && mode == "time")
      return RunTime(Vocabulary(argv[2]),
                     std::string_view(argv[3]) == "dsml"
                         ? test::Dialect::kTypedTagged
                         : test::Dialect::kQwen,
                     argc > 4 ? std::atoi(argv[4]) : 9);
    if (argc >= 4 && mode == "record")
      return RunRecord(Vocabulary(argv[2]), argv[3],
                       argc > 4 ? std::atoi(argv[4]) : 12);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "constraint_bench: %s\n", error.what());
    return 1;
  }
  std::fprintf(stderr,
               "usage: constraint_bench time VOCAB qwen|dsml [REPS]\n"
               "       constraint_bench record VOCAB SCHEMAS.jsonl [STEPS]\n");
  return 2;
}
