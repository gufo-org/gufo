// The grammars that put tool calls around compiled argument grammars.

#include <algorithm>
#include <array>
#include <bitset>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/constraint/json_constraint_limits.hpp"

namespace gufo::sampling {
using namespace detail;
namespace {
[[noreturn]] void Invalid(std::string_view message) {
  throw std::invalid_argument("JSON Schema: " + std::string(message));
}
}  // namespace

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, ToolFormat format) {
  return BuildTools(std::move(answer), std::move(tools), required, parallel,
                    format == ToolFormat::kJson ? nullptr : &Syntax(format));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, const ToolSyntax& syntax) {
  const bool ends_itself = !syntax.name_suffix.empty() && !syntax.tagged &&
                           !syntax.values.keyword_root;  // NAME[ARGS]{...}
  if (syntax.open.empty() || (syntax.close.empty() && !ends_itself))
    Invalid("a tool syntax needs open and close literals");
  return BuildTools(std::move(answer), std::move(tools), required, parallel,
                    &syntax);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    ToolFormat format, std::string_view end) {
  return BuildTools(nullptr, {}, false, false,
                    format == ToolFormat::kJson ? nullptr : &Syntax(format),
                    /*forbid_calls=*/true, end);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    const ToolSyntax& syntax, std::string_view end) {
  if (syntax.open.empty())
    Invalid("a tool syntax needs an open literal");
  return BuildTools(nullptr, {}, false, false, &syntax, /*forbid_calls=*/true,
                    end);
}

// Without a syntax, calls use the JSON envelope a non-native model is
// instructed to write.
std::shared_ptr<const JsonConstraint> JsonConstraint::BuildTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, const ToolSyntax* syntax, bool forbid_calls,
    std::string_view forbid_end) {
  if (tools.empty() && !forbid_calls)
    return answer;
  using Key =
      std::tuple<std::shared_ptr<const JsonConstraint>, std::vector<Tool>, bool,
                 bool, std::optional<ToolSyntax>, bool, std::string>;
  static std::mutex mutex;
  static std::map<Key, std::shared_ptr<const JsonConstraint>> cache;
  const Key key{answer,
                std::move(tools),
                required,
                parallel,
                syntax ? std::optional<ToolSyntax>(*syntax) : std::nullopt,
                forbid_calls,
                std::string(forbid_end)};
  {
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
  }
  const bool plain_answer = !answer;
  auto grammar = std::shared_ptr<JsonConstraint>(
      new JsonConstraint(answer ? *answer : *Object()));
  grammar->stop_only_when_complete_ = !plain_answer && !parallel;
  grammar->automatic_tools_ = plain_answer && !required;
  Rule alternatives;
  if (!required && answer)
    alternatives.push_back({answer->root_});
  auto check_capacity = [&](std::size_t rules, std::size_t classes,
                            std::size_t lexemes,
                            std::size_t argument_sets = 0) {
    auto fits = [](std::size_t current, std::size_t extra) {
      return current <= kMaxRules && extra <= kMaxRules - current;
    };
    if (!fits(grammar->rules_.size(), rules) ||
        !fits(grammar->classes_.size(), classes) ||
        !fits(grammar->lexemes_.size(), lexemes) ||
        !fits(grammar->argument_sets_.size(), argument_sets))
      Invalid("combined tool grammar exceeds its resource budget");
  };
  auto literal = [&](std::string_view text) {
    check_capacity(1, 0, 0);
    Sequence bytes;
    for (unsigned char byte : text)
      bytes.push_back(kTerminal | byte);
    const auto id = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({std::move(bytes)});
    return id;
  };
  const bool tagged = syntax && syntax->tagged;
  // Tagged calls in one shared block (DeepSeek's) or one block each (Qwen's).
  const bool block = syntax && !syntax->block_close.empty();
  const std::string separator = syntax ? syntax->call_separator : "";
  const std::string_view marker =
      syntax ? std::string_view(syntax->open) : "<tool_call>";
  const auto end =
      literal(syntax ? std::string_view(syntax->close) : "}</tool_call>");
  // llama.cpp SPACE_RULE: empty, one space, or 1–2 newlines followed by up to
  // 20 spaces/tabs (common/json-schema-to-grammar.cpp).
  auto space_rule = [&] {
    const auto space = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    const auto single_space = literal(" ");
    const auto newline = literal("\n");
    const auto double_newline = literal("\n\n");
    std::bitset<256> indentation;
    indentation.set(' ');
    indentation.set('\t');
    const auto indent =
        static_cast<std::uint32_t>(kTerminal | grammar->classes_.size());
    grammar->classes_.push_back(indentation);
    auto padding = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    for (unsigned count = 0; count < 20; ++count) {
      const auto next = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back({{}, {indent, padding}});
      padding = next;
    }
    grammar->rules_[space].push_back({single_space});
    grammar->rules_[space].push_back({newline, padding});
    grammar->rules_[space].push_back({double_newline, padding});
    return space;
  };
  const auto calls = static_cast<std::uint32_t>(grammar->rules_.size());
  grammar->rules_.push_back({});
  // In tool-only mode ordinary text remains unconstrained until a canonical
  // call marker. The small prefix automaton is carried by the request grammar,
  // including across tokens, speculative rollback and sampler copies.
  auto text = [&](std::uint32_t target) {
    check_capacity(marker.size(), marker.size() * 256, 0);
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + marker.size());
    for (std::size_t prefix = 0; prefix < marker.size(); ++prefix) {
      grammar->rules_[base + prefix].push_back({});
      std::vector<std::bitset<256>> transitions(marker.size() + 1);
      for (unsigned byte = 0; byte < 256; ++byte) {
        std::string candidate(marker.substr(0, prefix));
        candidate += static_cast<char>(byte);
        auto matched = std::min(candidate.size(), marker.size());
        while (matched && !candidate.ends_with(marker.substr(0, matched)))
          --matched;
        transitions[matched].set(byte);
      }
      for (std::size_t matched = 0; matched <= marker.size(); ++matched) {
        if (transitions[matched].none() ||
            (matched == marker.size() && target == UINT32_MAX))
          continue;
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(transitions[matched]);
        grammar->rules_[base + prefix].push_back(
            {static_cast<std::uint32_t>(terminal),
             matched == marker.size()
                 ? target
                 : base + static_cast<std::uint32_t>(matched)});
      }
    }
    return base;
  };
  const auto prose = plain_answer && !forbid_calls ? text(calls) : UINT32_MAX;
  if (forbid_calls) {
    // Text whose automaton never completes the marker; a complete
    // `forbid_end` ends it. The states are the proper prefixes of both
    // literals, each byte moving to the longest suffix that is one.
    std::vector<std::string> states{""};
    for (const std::string_view literal : {marker, forbid_end})
      for (std::size_t length = 1; length < literal.size(); ++length)
        if (std::ranges::find(states, literal.substr(0, length)) ==
            states.end())
          states.emplace_back(literal.substr(0, length));
    check_capacity(states.size() + 1, states.size() * 256, 0);
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + states.size());
    const auto ended = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    for (std::size_t state = 0; state < states.size(); ++state) {
      grammar->rules_[base + state].push_back({});
      std::map<std::uint32_t, std::bitset<256>> transitions;
      for (unsigned byte = 0; byte < 256; ++byte) {
        const auto candidate = states[state] + static_cast<char>(byte);
        if (candidate.ends_with(marker))
          continue;
        if (!forbid_end.empty() && candidate.ends_with(forbid_end)) {
          transitions[ended].set(byte);
          continue;
        }
        std::size_t next = 0;
        for (std::size_t other = 1; other < states.size(); ++other)
          if (states[other].size() > states[next].size() &&
              candidate.ends_with(states[other]))
            next = other;
        transitions[base + static_cast<std::uint32_t>(next)].set(byte);
      }
      for (const auto& [target, bytes] : transitions) {
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(bytes);
        grammar->rules_[base + state].push_back(
            {static_cast<std::uint32_t>(terminal), target});
      }
    }
    grammar->root_ = base;
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
    if (cache.size() >= 16)
      cache.erase(cache.begin());
    return cache.emplace(key, std::move(grammar)).first->second;
  }
  // As in llama.cpp's DeepSeek V4 and Qwen3-Coder parsers, calls end the
  // output: parallel calls share one DeepSeek block, Qwen calls may follow
  // each other, and no text may follow them. Text after a call is where
  // echoed framing used to leak into content (#383, #438).
  const bool qwen = tagged && !block;
  const bool ends_output = tagged || block || !plain_answer;
  auto after = ends_output ? static_cast<std::uint32_t>(grammar->rules_.size())
               : parallel  ? prose
                           : text(UINT32_MAX);
  if (ends_output) {
    grammar->rules_.push_back({{}});
    if (qwen) {
      const auto space = space_rule();
      grammar->rules_[after] = {{space}};
      if (parallel)
        grammar->rules_[after].push_back(
            {space, literal(separator + std::string(marker)), calls});
    } else if (parallel && !block) {
      const auto begin = literal(separator + std::string(marker));
      grammar->rules_[after].push_back({begin, calls});
    }
  }
  if (block) {
    const auto finish = literal(syntax->block_close);
    const auto tail = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{finish, after}});
    if (parallel) {
      if (separator.empty())
        grammar->rules_[tail].push_back({calls});
      else
        grammar->rules_[tail].push_back({literal(separator), calls});
    }
    after = tail;
  }
  std::map<const JsonConstraint*, std::uint32_t> imported;
  if (answer)
    imported.emplace(answer.get(), answer->root_);
  // Native headers may end the reasoning phase.
  const bool reasoning_header = syntax && syntax->reasoning_header;
  if (reasoning_header) {
    grammar->reasoning_tool_prefix_ = syntax->open + syntax->name_prefix;
    grammar->reasoning_tool_root_ = grammar->rules_.size();
    grammar->rules_.push_back({});
  }
  for (const auto& [name, arguments] : std::get<std::vector<Tool>>(key)) {
    if (syntax &&
        name.find_first_of(syntax->name_delimiters) != std::string::npos)
      Invalid("function name cannot be written in this tool syntax: " + name);
    const std::string repeated =
        syntax && (!syntax->repeat_prefix.empty() ||
                   !syntax->repeat_suffix.empty())
            ? syntax->repeat_prefix + name + syntax->repeat_suffix
            : std::string();
    const auto begin = literal(
        syntax ? syntax->name_prefix + name + syntax->name_suffix + repeated
               : "{\"name\":" + json::Value(name).dump() + ",\"arguments\":");
    const auto header_tail =
        syntax ? name + syntax->name_suffix + repeated : name;
    if (const auto found = imported.find(arguments.get());
        found != imported.end()) {
      grammar->rules_[calls].push_back({begin, found->second, end, after});
      if (reasoning_header) {
        const auto named = literal(header_tail);
        grammar->rules_[grammar->reasoning_tool_root_].push_back(
            {named, found->second, end, after});
      }
      continue;
    }
    check_capacity(arguments->rules_.size(), arguments->classes_.size(),
                   arguments->lexemes_.size(),
                   arguments->argument_sets_.size());
    const auto rules = grammar->rules_.size();
    const auto classes = grammar->classes_.size();
    const auto lexemes = grammar->lexemes_.size();
    const auto argument_sets = grammar->argument_sets_.size();
    grammar->classes_.insert(grammar->classes_.end(),
                             arguments->classes_.begin(),
                             arguments->classes_.end());
    grammar->lexemes_.insert(grammar->lexemes_.end(),
                             arguments->lexemes_.begin(),
                             arguments->lexemes_.end());
    for (auto set : arguments->argument_sets_) {
      for (auto& member : set.members)
        member += rules;
      grammar->argument_sets_.push_back(std::move(set));
    }
    for (auto rule : arguments->rules_) {
      for (auto& sequence : rule)
        for (auto& symbol : sequence)
          symbol = (symbol & kTerminal)
                       ? kTerminal | ((symbol & ~kTerminal) + classes)
                   : (symbol & kLexeme)
                       ? kLexeme | ((symbol & ~kLexeme) + lexemes)
                   : (symbol & kArguments)
                       ? kArguments | ((symbol & ~kArguments) + argument_sets)
                       : symbol + rules;
      grammar->rules_.push_back(std::move(rule));
    }
    const auto root = static_cast<std::uint32_t>(arguments->root_ + rules);
    imported.emplace(arguments.get(), root);
    grammar->work_ += arguments->work_;
    grammar->rules_[calls].push_back({begin, root, end, after});
    if (reasoning_header) {
      const auto named = literal(header_tail);
      grammar->rules_[grammar->reasoning_tool_root_].push_back(
          {named, root, end, after});
    }
  }
  if (plain_answer && !required)
    alternatives.push_back({prose});
  else if (syntax)
    // A provider call starts at its marker. Unbounded whitespace would let a
    // model refuse a required call with newlines until its token limit.
    alternatives.push_back({space_rule(), literal(marker), calls});
  else
    alternatives.push_back({literal(marker), calls});
  check_capacity(1, 0, 0);
  grammar->root_ = grammar->rules_.size();
  grammar->rules_.push_back(std::move(alternatives));
  const std::lock_guard lock(mutex);
  if (const auto found = cache.find(key); found != cache.end())
    return found->second;
  // The cache keeps its tools' grammars alive too: bound their total size.
  auto kept = grammar->work_;
  for (const auto& [_, combined] : cache)
    kept += combined->work_;
  while (!cache.empty() && (cache.size() >= 16 || kept > kMaxCachedWork)) {
    kept -= cache.begin()->second->work_;
    cache.erase(cache.begin());
  }
  return cache.emplace(key, std::move(grammar)).first->second;
}

}  // namespace gufo::sampling
