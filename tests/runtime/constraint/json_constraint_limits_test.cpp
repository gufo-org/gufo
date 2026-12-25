#include "src/runtime/constraint/constraint_error.hpp"
#include "tests/runtime/constraint/json_constraint_test_support.hpp"
#include "tests/support/doctest.hpp"

// Every way a schema becomes a grammar: response formats (strict or not,
// closed or open objects) and tool parameters in each built-in syntax.
std::vector<std::string> GrammarDigests(const gufo::json::Value& schema) {
  using Format = Dialect;
  const auto digest = [](const std::string& text) {
    std::uint64_t hash = 14695981039346656037ull;
    for (unsigned char byte : text)
      hash = (hash ^ byte) * 1099511628211ull;
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i, hash >>= 4)
      out[static_cast<std::size_t>(i)] = kHex[hash & 15];
    return out;
  };
  const auto describe = [&](const auto& build) {
    try {
      return digest(DescribeJsonConstraint(*build()));
    } catch (const std::exception& error) {
      return digest(std::string("error ") + error.what());
    }
  };
  std::vector<std::string> digests;
  for (const bool strict : {false, true})
    for (const bool open : {false, true})
      digests.push_back(describe(
          [&] { return JsonConstraint::Compile(schema, strict, open); }));
  for (const bool strict : {false, true})
    for (const auto format :
         {Format::kJson, Format::kQwen, Format::kTypedTagged})
      digests.push_back(
          describe([&] { return ToolParameters(schema, strict, format); }));
  return digests;
}

// Compiled grammars stay byte-identical across compiler changes that must
// not alter them. The fixture holds the schemas of these tests, of
// openai_chat_test, of the llama.cpp goldens and seeded generated unions,
// intersections and references, each with the digest of every grammar built
// from it. --write-grammar-digests records them again after an intended
// grammar change.
void TestGrammarDigests(bool write) {
  std::ifstream in(GUFO_JSON_CONSTRAINT_GRAMMARS);
  assert(in && "grammar digests are present");
  const auto fixture =
      parse(std::string(std::istreambuf_iterator<char>(in), {}));
  in.close();
  std::size_t index = 0, grammars = 0, differences = 0;
  std::vector<gufo::json::Value> rows;
  for (const auto& row : fixture.find("schemas")->items()) {
    const auto digests = GrammarDigests(*row.find("schema"));
    if (write) {
      auto list = gufo::json::Value::array();
      for (const auto& digest : digests)
        list.push_back(digest);
      rows.push_back(row);
      rows.back()["digests"] = std::move(list);
    } else {
      const auto& expected = row.find("digests")->items();
      assert(expected.size() == digests.size());
      for (std::size_t mode = 0; mode < digests.size(); ++mode, ++grammars)
        if (expected[mode].str() != digests[mode]) {
          std::cerr << "grammar digest mismatch: schema " << index << " mode "
                    << mode << " " << row.find("schema")->dump() << "\n";
          ++differences;
        }
    }
    ++index;
  }
  if (write) {
    std::ofstream out(GUFO_JSON_CONSTRAINT_GRAMMARS);
    out << "{\"note\":" << fixture.find("note")->dump() << ",\"schemas\":[\n";
    for (std::size_t i = 0; i < rows.size(); ++i)
      out << (i ? ",\n" : "") << rows[i].dump();
    out << "\n]}\n";
    return;
  }
  assert(differences == 0);
  assert(grammars >= 6000);
}

// A definition whose union or intersection names itself several times once
// cost branches^8 visits to classify each parameter's value kinds, before
// any grammar was built: 32 branches would take about 10^12 visits. A chain
// of definitions that each name the next several times, reached through a
// `$ref` or `anyOf` with sibling constraints, once expanded into
// branches^length intersections: 21 s and 6.4 GB per compile for a 2.6 KB
// schema. The chains now stop at the intersection budget, which strict
// compilation reports; non-strict native arguments fall back as other
// over-budget schemas do. Work is bounded by those outcomes; the Rust
// tests bound the memory of the same schemas. The generous time limit only
// guards against a hang.
TEST_CASE("TestRecursiveCombinatorsCompileQuickly") {
  using Format = Dialect;
#ifdef __SANITIZE_ADDRESS__
  constexpr auto kHang = std::chrono::seconds(120);  // Several times slower.
#else
  constexpr auto kHang = std::chrono::seconds(30);
#endif
  const auto bounded = [&](const gufo::json::Value& schema) {
    const auto start = std::chrono::steady_clock::now();
    for (const auto format :
         {Format::kJson, Format::kQwen, Format::kTypedTagged})
      for (const bool strict : {false, true})
        try {
          (void)ToolParameters(schema, strict, format);
        } catch (const std::invalid_argument&) {
          assert(strict);
        }
    for (const bool strict : {false, true})
      try {
        (void)JsonConstraint::Compile(schema, strict);
      } catch (const std::invalid_argument&) {
      }
    assert(std::chrono::steady_clock::now() - start < kHang);
  };
  const auto references = [](const std::string& target, int count) {
    std::string parts;
    for (int i = 0; i < count; ++i)
      parts +=
          std::string(i ? "," : "") + R"({"$ref":"#/$defs/)" + target + R"("})";
    return parts;
  };
  for (const std::string kind : {"allOf", "anyOf", "oneOf"})
    for (const int branches : {2, 12, 32})
      bounded(parse(R"({"type":"object","$defs":{"a":{")" + kind + R"(":[)" +
                    references("a", branches) +
                    R"(]}},"properties":{"x":{"$ref":"#/$defs/a"}}})"));
  constexpr int branches = 16, length = 6;
  for (const bool through_any_of : {false, true}) {
    std::string defs;
    for (int i = 0; i < length; ++i)
      defs += "\"d" + std::to_string(i) + R"(":{"anyOf":[)" +
              references("d" + std::to_string(i + 1), branches) + "]},";
    defs += "\"d" + std::to_string(length) + R"(":{"type":"string"})";
    const std::string value =
        through_any_of ? R"({"anyOf":[)" + references("d0", branches) +
                             R"(],"minLength":1})"
                       : R"({"$ref":"#/$defs/d0","minLength":1})";
    const auto schema = parse(
        R"({"type":"object","$defs":{)" + defs + R"(},"properties":{"x":)" +
        value + R"(},"required":["x"],"additionalProperties":false})");
    const auto start = std::chrono::steady_clock::now();
    if (!through_any_of)
      (void)ToolParameters(schema, false, Format::kQwen);
    try {
      (void)JsonConstraint::Compile(schema, true);
      assert(false);
    } catch (const std::invalid_argument& error) {
      assert(std::string_view(error.what()) ==
             "JSON Schema: schema intersection exceeds its resource budget");
    }
    assert(std::chrono::steady_clock::now() - start < kHang);
  }
}

TEST_CASE("TestForcedPrefixAndTrieTokenization") {
  const auto schema = parse(R"({
    "type": "object",
    "properties": {
      "act": {"type": "string", "enum": ["schedule", "decline"]},
      "urgent": {"type": "boolean"},
      "note": {"type": "string"}
    },
    "required": ["act", "urgent", "note"],
    "additionalProperties": false
  })");
  const auto grammar = JsonConstraint::Compile(schema, true);
  const auto advance_all = [&](std::string_view text) {
    auto state = grammar->Start();
    for (unsigned char byte : text) {
      state = grammar->Advance(state, byte);
      assert(!state.empty());
    }
    return state;
  };

  // Strict mode (no whitespace bridging) stops at optional whitespace,
  // while still extracting forced literal key/enum/boolean spans.
  assert(grammar->ForcedPrefix(advance_all("{\"")) == "act\"");
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"s")) == "chedule\"");
  assert(grammar->ForcedPrefix(
             advance_all("{\"act\":\"schedule\",\"urgent\":t")) == "rue");
  // Choice states return empty.
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"")).empty());
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"schedule\",\"urgent\":"))
             .empty());
  // Complete states return empty.
  assert(grammar
             ->ForcedPrefix(advance_all(
                 "{\"act\":\"schedule\",\"urgent\":true,\"note\":\"ok\"}"))
             .empty());

  // Compact whitespace style bridges across ':' and ',' into subsequent keys.
  JsonConstraint::WhitespaceStyle compact;
  compact.has_open = true;
  compact.has_colon = true;
  compact.has_comma = true;
  compact.has_close = true;
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"s"), 128, &compact,
                               's') == "chedule\",\"urgent\":");
  assert(
      grammar->ForcedPrefix(advance_all("{\"act\":\"schedule\",\"urgent\":t"),
                            128, &compact, 't') == "rue,\"note\":\"");
  assert(
      grammar->ForcedPrefix(
          advance_all("{\"act\":\"schedule\",\"urgent\":true,\"note\":\"ok\""),
          128, &compact, '"') == "}");

  // Pretty-printed style bridges with observed indentation and colon space.
  JsonConstraint::WhitespaceStyle pretty;
  pretty.after_open = "\n  ";
  pretty.after_colon = " ";
  pretty.after_comma = "\n  ";
  pretty.before_close = "\n";
  pretty.has_open = true;
  pretty.has_colon = true;
  pretty.has_comma = true;
  pretty.has_close = true;
  assert(grammar->ForcedPrefix(advance_all("{\n  \"act\": \"s"), 128, &pretty,
                               's') == "chedule\",\n  \"urgent\": ");
  assert(grammar->ForcedPrefix(
             advance_all("{\n  \"act\": \"schedule\",\n  \"urgent\": true,\n"
                         "  \"note\": \"ok\""),
             128, &pretty, '"') == "\n}");

  // Reasoning phase returns empty until reasoning closes.
  const auto with_reasoning =
      JsonConstraint::WithReasoning(grammar, "</think>");
  assert(with_reasoning->ForcedPrefix(with_reasoning->Start(), 128, &compact)
             .empty());

  // Native Qwen tool tags have strictly forced bytes (no optional JSON ws).
  const auto qwen_syntax =
      JsonConstraint::Syntax(JsonConstraint::ToolFormat::kQwen);
  const auto tool_schema = parse(R"({"type":"object","properties":{
    "city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  std::vector<JsonConstraint::Tool> tools;
  tools.emplace_back("book_visit", JsonConstraint::ToolParameters(
                                       tool_schema, true, qwen_syntax));
  const auto tool_grammar = JsonConstraint::WithTools(nullptr, std::move(tools),
                                                      true, false, qwen_syntax);
  auto tstate = tool_grammar->Start();
  tstate = tool_grammar->Advance(tstate, '<');
  const std::string forced_tag = tool_grammar->ForcedPrefix(tstate);
  assert(forced_tag.starts_with("tool_call>\n<function=book_visit>\n"));

  // Greedy trie tokenization picks longest valid BPE tokens.
  const std::vector<ConstraintVocabulary::Piece> pieces = {
      {"", true},          // 0: stop
      {"c", false},        // 1
      {"chedule", false},  // 2
      {"\"", false},       // 3
      {",", false},        // 4
      {"\",\"", false},    // 5
      {"urgent", false},   // 6
      {":", false},        // 7
      {"\":", false},      // 8
  };
  ConstraintVocabulary vocab(static_cast<std::uint32_t>(pieces.size()),
                             [&](std::uint32_t id) { return pieces[id]; });
  const auto state = advance_all("{\"act\":\"s");
  const std::string literal = grammar->ForcedPrefix(state, 128, &compact, 's');
  const auto toks = vocab.TokenizeForcedPrefix(*grammar, state, literal, 8);
  assert((toks == std::vector<std::uint32_t>{2, 5, 6, 8}));
  // Respects max_tokens cap.
  const auto capped = vocab.TokenizeForcedPrefix(*grammar, state, literal, 2);
  assert((capped == std::vector<std::uint32_t>{2, 5}));

  // Viterbi BPE rank prefers lower token IDs among equal-count splits
  // (`customer` + `_record` over late-merged `customer_r` + `ecord`) and
  // refuses to cross a JSON quote/letter boundary (`"customer`).
  const auto bpe_schema = parse(R"({"type":"object","properties":{
    "customer_record":{"type":"boolean"}},
    "required":["customer_record"],"additionalProperties":false})");
  const auto bpe_grammar = JsonConstraint::Compile(bpe_schema, true);
  const std::vector<ConstraintVocabulary::Piece> bpe_pieces = {
      {"", true},             // 0: stop
      {"customer", false},    // 1: low-rank canonical merge
      {"_record", false},     // 2: low-rank canonical merge
      {"\":", false},         // 3
      {"\"", false},          // 4
      {"ecord", false},       // 5
      {"customer_r", false},  // 6: high-rank greedy trap
      {"\"customer", false},  // 7: crosses quote->letter boundary
  };
  ConstraintVocabulary bpe_vocab(
      static_cast<std::uint32_t>(bpe_pieces.size()),
      [&](std::uint32_t id) { return bpe_pieces[id]; });
  auto bpe_state = bpe_grammar->Start();
  bpe_state = bpe_grammar->Advance(bpe_state, '{');
  JsonConstraint::WhitespaceStyle bpe_compact;
  bpe_compact.has_open = true;
  bpe_compact.has_colon = true;
  const std::string bpe_lit =
      bpe_grammar->ForcedPrefix(bpe_state, 128, &bpe_compact, '{');
  assert(bpe_lit == "\"customer_record\":");
  const auto bpe_toks =
      bpe_vocab.TokenizeForcedPrefix(*bpe_grammar, bpe_state, bpe_lit, 8);
  assert((bpe_toks == std::vector<std::uint32_t>{4, 1, 2, 3}));
}

// Under CTest each case runs in its own process, so the process-wide caches
// start empty here. Other cases fill them, so the case fails after them in
// one process (there is no reset): exclude it from a random-order run.
TEST_CASE("TestSchemaCacheReuse") {
  const auto exercise = [](const auto& compile) {
    const auto get = [&](unsigned id, bool strict = false) {
      const auto name = "field" + std::to_string(1000 + id);
      return compile(parse(R"({"type":"object","properties":{")" + name +
                           R"(":{"type":"string"}},"required":[")" + name +
                           R"("],"additionalProperties":false})"),
                     strict);
    };
    // Holding the previous object prevents address reuse from hiding misses.
    // A tool list one entry over capacity must not miss on every request.
    std::array<std::shared_ptr<const JsonConstraint>, 17> previous;
    for (unsigned round = 0; round < 3; ++round) {
      unsigned hits = 0;
      for (unsigned i = 0; i < previous.size(); ++i) {
        // Adjacent tools share a schema, but have different strictness.
        auto current = get(100 + i / 2, i % 2 != 0);
        assert(current);
        hits += current == previous[i];
        previous[i] = std::move(current);
      }
      if (round)
        assert(hits >= 15);
    }

    // A frequently repeated schema can arrive after the cache fills. Even
    // when it sorts first, one-off schemas must not displace it indefinitely.
    get(0);
    get(200);
    const auto hot = get(0);
    assert(hot);
    for (unsigned i = 1; i <= 32; ++i) {
      get(200 + i);
      assert(get(0) == hot);
    }
  };
  exercise([](const auto& schema, bool strict) {
    return JsonConstraint::Compile(schema, strict, true);
  });
  for (const auto format :
       {JsonConstraint::ToolFormat::kJson, JsonConstraint::ToolFormat::kQwen})
    exercise([&](const auto& schema, bool strict) {
      return JsonConstraint::ToolParameters(schema, strict, format);
    });
}

// Each limit fires at an exact count. Two hosts that decode one request
// together must refuse it at the same token, so a change here is a change of
// behavior.
TEST_CASE("TestLimitsAreExact") {
  const auto failure = [](const auto& call) -> std::string {
    try {
      call();
      return {};
    } catch (const gufo::sampling::ConstraintRuntimeError& error) {
      return error.what();
    }
  };

  // How deep a value nests before its stack of 16384 symbols is full.
  const auto depth = [&](const char* items, std::string_view level) {
    const auto grammar = JsonConstraint::Compile(
        parse(std::string(R"({"type":"object","$defs":{"l":)") + items +
              R"(},"properties":{"a":{"$ref":"#/$defs/l"}},"required":["a"],)" +
              R"("additionalProperties":false})"),
        false);
    auto state = grammar->Start();
    for (const unsigned char byte : std::string_view("{\"a\":"))
      state = grammar->Advance(state, byte);
    int levels = 0;
    const auto error = failure([&] {
      for (;; ++levels)
        for (const unsigned char byte : level) {
          state = grammar->Advance(state, byte);
          assert(!state.empty());
        }
    });
    assert(error == "JSON grammar stack limit exceeded");
    return levels;
  };
  const int arrays =
      depth(R"({"type":"array","items":{"$ref":"#/$defs/l"}})", "[");
  const int objects =
      depth(R"({"type":"object","properties":{"b":{"$ref":"#/$defs/l"}},)"
            R"("additionalProperties":false})",
            "{\"b\":");

  assert(arrays == 4093 && objects == 5457);

  // How many optional members in any order fit in 8192 states. A value that
  // may be text or JSON takes two.
  const auto members = [&](int count) {
    std::string properties;
    for (int i = 0; i < count; ++i)
      properties += (i ? ",\"p" : "\"p") + std::to_string(i) +
                    R"(":{"type":["string","integer"]})";
    return failure([&] {
      (void)ToolParameters(
          parse(R"({"type":"object","properties":{)" + properties + "}}"),
          false, Dialect::kTypedTagged)
          ->Start();
    });
  };
  int fits = 1, exceeds = 5000;
  while (exceeds - fits > 1) {
    const int middle = (fits + exceeds) / 2;
    const auto error = members(middle);
    assert(error.empty() || error == "JSON grammar state limit exceeded");
    (error.empty() ? fits : exceeds) = middle;
  }
  assert(fits == 4095);

  // A mask visits the root and each distinct prefix of a token once. Tokens are
  // three digits, which make 1 + 36 + 36^2 + 36^3 prefixes, and a tail.
  const auto visits = [&](std::uint32_t prefixes) {
    constexpr std::string_view kDigits = "0123456789abcdefghijklmnopqrstuvwxyz";
    constexpr std::uint32_t kTokens = 36 * 36 * 36;
    const auto tails = prefixes - (1 + 36 + 36 * 36 + kTokens);
    const ConstraintVocabulary vocabulary(kTokens, [&](std::uint32_t token) {
      std::string text;
      for (auto rest = token; text.size() < 3; rest /= 36)
        text += kDigits[rest % 36];
      text.append(tails / kTokens + (token < tails % kTokens), '-');
      return ConstraintVocabulary::Piece{text, false};
    });
    const auto grammar = JsonConstraint::Compile(
        parse(R"({"type":"object","properties":{"a":{"type":"string"}},)"
              R"("required":["a"],"additionalProperties":false})"),
        true);
    auto state = grammar->Start();
    for (const unsigned char byte : std::string_view("{\"a\":\""))
      state = grammar->Advance(state, byte);
    return failure([&] { (void)vocabulary.Allowed(*grammar, state); });
  };
  assert(visits(2000000).empty());
  assert(visits(2000001) == "JSON token mask work limit exceeded");
}

TEST_CASE("TestGrammarDigests") {
  TestGrammarDigests(false);
}

namespace {

int WriteGrammarDigests(int, char**) {
  TestGrammarDigests(true);
  return 0;
}

// Batch probes for the independent Python JSON Schema validator. This
// exercises the production byte matcher without requiring model weights.
int Probe(int, char**) {
  std::string line;
  while (std::getline(std::cin, line)) {
    auto output = gufo::json::Value::object();
    try {
      const auto input = parse(line);
      const auto* strict = input.find("strict");
      const auto* open = input.find("open");
      const auto grammar = JsonConstraint::Compile(*input.find("schema"),
                                                   !strict || strict->as_bool(),
                                                   open && open->as_bool());
      output["accepted"] = gufo::json::Value::array();
      for (const auto& text : input.find("texts")->items())
        output["accepted"].push_back(Accepts(*grammar, text.str()));
      if (const auto* prefixes = input.find("prefixes")) {
        output["viable"] = gufo::json::Value::array();
        for (const auto& text : prefixes->items()) {
          auto state = grammar->Start();
          for (unsigned char byte : text.str())
            state = grammar->Advance(state, byte);
          output["viable"].push_back(!state.empty());
        }
      }
    } catch (const std::exception& error) {
      output["error"] = error.what();
    }
    std::cout << output.dump() << '\n';
  }
  return 0;
}

const gufo::test::Command kWriteGrammarDigests("--write-grammar-digests",
                                               WriteGrammarDigests);
const gufo::test::Command kProbe("--probe", Probe);

}  // namespace

namespace {

std::string Repeated(std::string_view text, int count) {
  std::string out;
  for (int i = 0; i < count; ++i)
    out += text;
  return out;
}

gufo::json::Value PatternProperties(int count, const std::string& pattern) {
  auto schema = parse(R"({"type":"object","additionalProperties":false})");
  auto properties = gufo::json::Value::object();
  auto required = gufo::json::Value::array();
  for (int i = 0; i < count; ++i) {
    const auto name = "p" + std::to_string(i);
    auto property = parse(R"({"type":"string"})");
    property["pattern"] = "^" + pattern + std::to_string(i) + "$";
    properties[name] = std::move(property);
    required.push_back(name);
  }
  schema["properties"] = std::move(properties);
  schema["required"] = std::move(required);
  return schema;
}

std::string Refusal(const auto& build) {
  try {
    (void)build();
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return {};
}

}  // namespace

// Each of these patterns is cheap; the schema pays for all of them.
TEST_CASE("TestPatternsShareTheSchemaBudget") {
  const auto pattern = Repeated("a?", 150);
  CHECK(Refusal([&] {
          return JsonConstraint::Compile(PatternProperties(4, pattern), true);
        }).empty());
  CHECK(Refusal([&] {
          return JsonConstraint::Compile(PatternProperties(400, pattern), true);
        }) == "JSON Schema: regex work budget exceeded");
}

// Every pair of branches is one intersection.
TEST_CASE("TestIntersectionsShareTheSchemaBudget") {
  std::string left, right;
  for (int i = 0; i < 800; ++i) {
    const auto name = std::to_string(i);
    left += (i ? "," : "") + (R"({"type":"object","properties":{"k)" + name) +
            R"(":{"type":"string"}},"required":["k)" + name +
            R"("],"additionalProperties":false})";
    right += (i ? "," : "") + (R"({"properties":{"z)" + name) +
             R"(":{"type":"string"}}})";
  }
  const auto schema = parse(
      R"({"type":"object","properties":{"x":{"$ref":"#/$defs/a","anyOf":[)" +
      right + R"(]}},"required":["x"],"additionalProperties":false,)" +
      R"("$defs":{"a":{"anyOf":[)" + left + "]}}}");
  CHECK(Refusal([&] { return JsonConstraint::Compile(schema, true); }) ==
        "JSON Schema: schema intersection exceeds its resource budget");
}

// The schemas of a request share one budget, in their order. What each of them
// gets depends on the request alone, not on the grammars cached before it: the
// ranks of a model must agree.
TEST_CASE("TestSchemasShareTheRequestBudget") {
  const auto open =
      JsonConstraint::OpenToolParameters(JsonConstraint::ToolFormat::kQwen);
  // Per tool: compiled, open or refused.
  const auto request = [&](bool strict, int tools) {
    JsonConstraint::RequestWork work;
    std::string outcome;
    for (int i = 0; i < tools; ++i) {
      const auto schema =
          PatternProperties(1, Repeated("a?", 200) + std::to_string(i));
      const auto refusal = Refusal([&] {
        const auto grammar = JsonConstraint::ToolParameters(
            schema, strict, JsonConstraint::ToolFormat::kQwen, &work);
        outcome += grammar == open ? 'o' : 'c';
      });
      if (!refusal.empty()) {
        CHECK(refusal ==
              "JSON Schema: the request's schemas exceed their work budget");
        outcome += 'r';
      }
    }
    return outcome;
  };
  for (const bool strict : {true, false}) {
    const auto cold = request(strict, 24);
    const auto compiled = cold.find_first_not_of('c');
    REQUIRE(compiled != std::string::npos);
    CHECK(compiled > 1);
    CHECK(cold.substr(compiled) ==
          std::string(24 - compiled, strict ? 'r' : 'o'));
    // Now some, and after a shorter request all, of the grammars are cached.
    CHECK(request(strict, 24) == cold);
    (void)request(strict, static_cast<int>(compiled));
    CHECK(request(strict, 24) == cold);
  }
}

// Whether a schema fits in what is left depends on its cost alone, for every
// amount: the compile itself must not need more for a moment, and a cached
// grammar must not get by with less.
TEST_CASE("TestSchemasFitByTheirCostAlone") {
  using Format = JsonConstraint::ToolFormat;
  const auto schema =
      parse(R"({"type":"object","properties":{"left":{"type":"string"}},)"
            R"("required":["left"],"additionalProperties":false})");
  const auto exercise = [&](const auto& compile) {
    // The outcome, and what it leaves of the budget.
    const auto outcome = [&](std::uint64_t left) {
      JsonConstraint::RequestWork work;
      work.left = left;
      std::shared_ptr<const JsonConstraint> grammar;
      const auto refusal = Refusal([&] { grammar = compile(schema, &work); });
      return std::tuple(grammar, refusal, work.left);
    };
    // Another key of the same length has the same cost.
    const auto twin =
        parse(R"({"type":"object","properties":{"twin":{"type":"string"}},)"
              R"("required":["twin"],"additionalProperties":false})");
    JsonConstraint::RequestWork whole;
    const auto before = whole.left;
    (void)compile(twin, &whole);
    const auto cost = before - whole.left;
    REQUIRE(cost > 0);
    // The schema enters the cache only once it fits, with the last budget.
    std::vector<decltype(outcome(0))> cold;
    for (std::uint64_t left = 0; left <= cost + 1; ++left)
      cold.push_back(outcome(left));
    const auto& [grammar, refusal, left] = cold.back();
    CHECK(refusal.empty());
    CHECK(left == 1);
    CHECK(grammar != std::get<0>(cold.front()));
    CHECK(std::get<0>(cold[cold.size() - 2]) == std::get<0>(cold.front()));
    std::uint64_t differs = 0;
    for (std::uint64_t left = 0; left < cold.size(); ++left)
      differs += outcome(left) != cold[left];
    CHECK(differs == 0);
  };
  for (const bool strict : {true, false}) {
    exercise([&](const auto& value, auto* work) {
      return JsonConstraint::Compile(value, strict, false, work);
    });
    for (const auto format : {Format::kJson, Format::kQwen})
      exercise([&](const auto& value, auto* work) {
        return JsonConstraint::ToolParameters(value, strict, format, work);
      });
  }
}

// The price of a schema, the shared JSON rules included. It may change, but not
// unnoticed: all ranks of a model must charge the same.
TEST_CASE("TestSchemaCost") {
  JsonConstraint::RequestWork work;
  const auto before = work.left;
  (void)JsonConstraint::Compile(
      parse(R"({"type":"object","properties":{"cost":{"type":"string"}},)"
            R"("required":["cost"],"additionalProperties":false})"),
      true, false, &work);
  CHECK(before - work.left == 17090);
}

// 256 references may follow one another, at the root and below it. A response
// format compiles the definitions first and does not follow them again, so its
// chain below the root starts at the first definition, one reference later.
TEST_CASE("TestNestedReferencesHaveALimit") {
  const auto chain = [](int count, bool root) {
    std::string text = R"("$defs":{)";
    for (int i = 1; i < count; ++i)
      text += "\"d" + std::to_string(i) + R"(":{"$ref":"#/$defs/d)" +
              std::to_string(i + 1) + "\"},";
    text += "\"d" + std::to_string(count) +
            R"(":{"type":"object","properties":{},)"
            R"("additionalProperties":false}})";
    const std::string first = R"("$ref":"#/$defs/d1")";
    return parse(root ? "{" + first + "," + text + "}"
                      : R"({"type":"object","properties":{"x":{)" + first +
                            R"(}},"required":["x"],)"
                            R"("additionalProperties":false,)" +
                            text + "}");
  };
  for (const bool root : {true, false}) {
    const auto compile = [&](int count) {
      return Refusal(
          [&] { return JsonConstraint::Compile(chain(count, root), true); });
    };
    const auto tool = [&](int count) {
      return Refusal([&] {
        return JsonConstraint::ToolParameters(
            chain(count, root), true, JsonConstraint::ToolFormat::kQwen);
      });
    };
    const std::string refusal =
        "JSON Schema: references are nested more than 256 levels deep";
    const int first = root ? 0 : 1;
    CHECK(compile(first + 256).empty());
    CHECK(tool(256).empty());
    CHECK(compile(first + 257) == refusal);
    CHECK(tool(257) == refusal);
    CHECK(compile(20000) == refusal);
    CHECK(tool(20000) == refusal);
  }
}

// Each schema names one part of itself many times: by reference, by a union of
// itself, by a list searched in a list. The work is bounded whatever the shape;
// the Rust tests bound the memory of the same schemas, and of the caches;
// the time limit only guards against a hang.
TEST_CASE("TestRepeatedPartsShareTheSchemaBudget") {
  const auto references = [](int count, const std::string& sibling,
                             const std::string& definitions) {
    std::string text = R"({"type":"object","properties":{)";
    for (int i = 0; i < count; ++i)
      text += (i ? ",\"p" : "\"p") + std::to_string(i) +
              R"(":{"$ref":"#/$defs/d0")" + sibling + "}";
    return text + R"(},"$defs":{)" + definitions + "}}";
  };
  const auto levels = [](int count, const std::string& keyword) {
    std::string text;
    for (int i = 0; i < count; ++i) {
      const auto next = R"({"$ref":"#/$defs/d)" + std::to_string(i + 1) + "\"}";
      text += "\"d" + std::to_string(i) + R"(":{")" + keyword + "\":[" + next +
              "," + next + "]},";
    }
    return text + "\"d" + std::to_string(count) + R"(":{"type":"integer"})";
  };
  std::string chain;
  for (int i = 0; i < 50000; ++i)
    chain += "\"d" + std::to_string(i) + R"(":{"$ref":"#/$defs/d)" +
             std::to_string(i + 1) + "\"},";
  chain += R"("d50000":{"type":"object","properties":{}})";
  std::string many = R"({"type":"object","properties":{)", names;
  for (int i = 0; i < 30000; ++i) {
    many += (i ? ",\"j" : "\"j") + std::to_string(i) + "\":{}";
    names += (i ? ",\"j" : "\"j") + std::to_string(i) + "\"";
  }
  many += "},\"required\":[" + names + "]}";
  const std::vector<std::string> schemas{
      // Copies of a long description.
      references(4000, R"(,"minLength":1)",
                 R"("d0":{"type":"string","description":")" +
                     std::string(200000, 'x') + "\"}"),
      // Walks that branch at each level.
      references(3, "", levels(40, "anyOf")),
      references(3, "", levels(40, "oneOf")),
      references(3, "", levels(40, "allOf")),
      // Lookups in a long list.
      R"({"$ref":"#/$defs/d0","$defs":{)" + chain + "}}",
      many,
      // A closing tag matched against itself.
      R"({"type":"object","properties":{")" + std::string(100000, 'a') +
          R"(":{"type":"string"}}})",
  };
  JsonConstraint::ToolSyntax keyed;
  keyed.open = "<call>";
  keyed.close = "</call>";
  keyed.tagged = JsonConstraint::TaggedArguments{};
  keyed.tagged->parameter_open = "<";
  keyed.tagged->raw_value_open = keyed.tagged->typed_value_open = ">";
  keyed.tagged->value_close = "";
  keyed.tagged->value_close_prefix = "</";
  keyed.tagged->value_close_suffix = ">";
  keyed.tagged->xml_item = "item";
  for (const auto& text : schemas) {
    const auto schema = parse(text);
    for (const bool strict : {false, true}) {
      const auto start = std::chrono::steady_clock::now();
      (void)Refusal([&] { return JsonConstraint::Compile(schema, strict); });
      (void)Refusal([&] {
        return JsonConstraint::ToolParameters(
            schema, strict, JsonConstraint::ToolFormat::kQwen);
      });
      (void)Refusal([&] {
        return JsonConstraint::ToolParameters(schema, strict, keyed);
      });
      CHECK(std::chrono::steady_clock::now() - start <
            std::chrono::seconds(30));
    }
  }
}
