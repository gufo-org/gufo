// Expected results of the generation parser (src/serving/text/generation_parse,
// through the C ABI and
// src/serving/text/generation_parse/cpp/generation_parse.hpp) over the corpus
// in tests/fixtures/generation_parse, with the real Qwen scanner and tool
// grammar and a registered extension dialect.
//
// Each case's events at its recorded token boundaries, buffered, and from
// the whole-response parse must equal tests/fixtures/generation_parse/
// expected/<corpus>.json. Split one byte at a time and at two-piece splits,
// and under deterministic mutations (truncation, quoting, malformed UTF-8,
// Python literals), what a client assembles must not depend on the split
// except in the documented ways counted in the expected file, and a
// stream's final events must equal the whole-response parse.
//
// Usage: generation_parse_test CORPUS_FILE_OR_DIR [--exhaustive | --write]
//        generation_parse_test --unenforced
// --exhaustive splits and truncates long responses at every byte too, not
// only at a stride, and does not check the split-dependence counts. --write
// rewrites the expected files from the current parser; review the diff.
// --unenforced checks calls whose values fit no declared type instead.

#include "src/serving/text/generation_parse/cpp/generation_parse.hpp"

#include <gufo/generation_parse.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "tests/support/ledger_tool_dialect.hpp"

namespace {

using Initial = gufo::server::TextGenerationBackend::InitialOutputState;
using Choice = gufo::server::ChatRequest::ToolChoice;
// Of GufoGenerationEvent.
enum class EventKind : std::uint8_t {
  kReasoningDelta = GUFO_GENERATION_REASONING_DELTA,
  kContentDelta = GUFO_GENERATION_CONTENT_DELTA,
  kToolDelta = GUFO_GENERATION_TOOL_DELTA,
  kFinalReasoning = GUFO_GENERATION_FINAL_REASONING,
  kFinalContent = GUFO_GENERATION_FINAL_CONTENT,
  kFinalCall = GUFO_GENERATION_FINAL_CALL,
  kFinalEnd = GUFO_GENERATION_FINAL_END,
};

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

using gufo::test::kLedgerClose;
using gufo::test::kLedgerOpen;
using gufo::test::LedgerSyntax;
using gufo::test::RegisterLedgerToolDialect;

// A tagged dialect whose values carry no type, as MiniMax-M3.1's
// `<days>3</days>`: <<tag:NAME>><KEY>VALUE</KEY>...<</tag>>, with nested
// values as elements (`<item>`). Its scanner guesses as such an extension
// does: nested elements and a value that parses whole as JSON are JSON,
// anything else a string. The declared schema then decides.
constexpr std::string_view kTagOpen = "<<tag:";
constexpr std::string_view kTagClose = "<</tag>>";

bool ParsesAsJson(std::string_view text) {
  try {
    (void)gufo::json::parse(std::string(text));
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// Nested elements, `<KEY>VALUE</KEY>` separated by whitespace, read back as
// JSON: `<item>` children are an array, others an object's members, and a
// leaf is JSON when it parses as JSON. Repeated tags of one name do not nest.
bool ReadTaggedElements(std::string_view text, gufo::json::Value* out) {
  const auto skip = [&](std::size_t at) {
    while (at < text.size() &&
           std::string_view(" \t\r\n").find(text[at]) != std::string_view::npos)
      ++at;
    return at;
  };
  std::vector<std::pair<std::string, gufo::json::Value>> elements;
  for (auto at = skip(0); at < text.size(); at = skip(at)) {
    const auto key_end = text.find('>', at);
    if (text[at] != '<' || key_end == std::string_view::npos ||
        text[at + 1] == '/')
      return false;
    const auto key = std::string(text.substr(at + 1, key_end - at - 1));
    const auto closer = "</" + key + ">";
    const auto end = text.find(closer, key_end + 1);
    if (end == std::string_view::npos)
      return false;
    const auto inner = text.substr(key_end + 1, end - key_end - 1);
    gufo::json::Value value;
    if (!ReadTaggedElements(inner, &value))
      value = ParsesAsJson(inner) ? gufo::json::parse(std::string(inner))
                                  : gufo::json::Value(std::string(inner));
    elements.emplace_back(key, std::move(value));
    at = end + closer.size();
  }
  if (elements.empty())
    return false;
  const bool items = std::ranges::all_of(
      elements, [](const auto& element) { return element.first == "item"; });
  *out = items ? gufo::json::Value::array() : gufo::json::Value::object();
  for (auto& [key, value] : elements) {
    if (items)
      out->push_back(std::move(value));
    else
      out->append_member(key, std::move(value));
  }
  return true;
}

void ScanTaggedToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  Expect(markers.size() == 1 && markers.front() == kTagOpen,
         "the scanner receives its own markers");
  const auto guess = [](std::string name, std::string value) {
    gufo::json::Value nested;
    if (ReadTaggedElements(value, &nested))
      return gufo::ext::ScannedToolArgument{
          .name = std::move(name), .value = nested.dump(), .is_string = false};
    return gufo::ext::ScannedToolArgument{.name = std::move(name),
                                          .value = value,
                                          .is_string = !ParsesAsJson(value)};
  };
  std::size_t cursor = 0;
  while ((cursor = text.find(kTagOpen, cursor)) != std::string_view::npos) {
    const auto begin = cursor;
    const auto name_end = text.find(">>", begin + kTagOpen.size());
    if (name_end == std::string_view::npos)
      return;
    gufo::ext::ScannedToolCall call;
    call.name = std::string(text.substr(begin + kTagOpen.size(),
                                        name_end - begin - kTagOpen.size()));
    auto at = name_end + 2;
    while (true) {
      const auto rest = text.substr(at);
      if (rest.starts_with(kTagClose)) {
        call.valid = call.complete = true;
        cursor = at + kTagClose.size();
        if (spans)
          spans->emplace_back(begin, cursor);
        calls->push_back(std::move(call));
        break;
      }
      const auto key_end = rest.find('>');
      if (rest.empty() || kTagClose.starts_with(rest) || rest.front() != '<' ||
          key_end == std::string_view::npos) {
        // A call later text could still complete is reported unfinished.
        if (partial && (rest.empty() || rest.front() == '<'))
          calls->push_back(std::move(call));
        return;
      }
      const auto key = std::string(rest.substr(1, key_end - 1));
      const auto closer = "</" + key + ">";
      const auto value_end = rest.find(closer, key_end + 1);
      if (value_end == std::string_view::npos) {
        if (partial) {
          // Hold back a closer that may be arriving, so the value only grows.
          auto value = rest.substr(key_end + 1);
          value = value.substr(0, value.find('<'));
          call.unfinished = gufo::ext::ScannedToolArgument{
              .name = key, .value = std::string(value), .is_string = true};
          calls->push_back(std::move(call));
        }
        return;
      }
      call.arguments.push_back(guess(
          key, std::string(rest.substr(key_end + 1, value_end - key_end - 1))));
      at += value_end + closer.size();
    }
  }
}

void RegisterTaggedToolDialect() {
  gufo::ext::RegisterToolDialect({
      .markers = {kTagOpen},
      .closers = {kTagClose},
      .scan_tool_calls = &ScanTaggedToolCalls,
      .id = "tagged",
      .syntax =
          gufo::sampling::JsonConstraint::ToolSyntax{
              .open = std::string(kTagOpen),
              .name_suffix = ">>",
              .close = std::string(kTagClose),
              .name_delimiters = ">",
              .tagged =
                  gufo::sampling::JsonConstraint::TaggedArguments{
                      .parameter_open = "<",
                      .raw_value_open = ">",
                      .typed_value_open = ">",
                      .value_close_prefix = "</",
                      .value_close_suffix = ">",
                      .xml_item = "item",
                  },
          },
  });
}

/// The request as the parser reads it.
struct Setup {
  std::optional<std::string> dialect;
  gufo::ext::ReasoningMarkup reasoning;
  Initial initial{Initial::kContent};
  bool response_format{false};
  bool constrained_tools{false};
  Choice choice{Choice::kAuto};
  std::vector<gufo::tokenization::ChatTool> tools;
  bool track_spans{false};
  bool buffered{false};
  bool unenforced{false};
};

struct Case {
  std::string name;
  Setup setup;
  bool interrupted{false};
  std::vector<std::string> pieces;
};

/// One parser event, owning its text.
struct Event {
  EventKind kind{EventKind::kFinalEnd};
  std::string text;
  std::string name;
  std::string arguments;
  std::vector<gufo::server::TextSourceSpan> spans;
  std::size_t index{0};
  bool begin{false};
  bool complete{false};
  bool hide_tool_markup{false};
};

/// How a parse ended: completely, with tool_choice required unmet (no call
/// produced, or a constrained call not completed), or with a streamed call
/// the final parse did not accept.
enum class Outcome : std::uint8_t {
  kComplete,
  kNotProduced,
  kNotCompleted,
  kUnsafeStream,
};

struct Run {
  Outcome outcome{Outcome::kComplete};
  std::vector<Event> events;
};

std::string Hex(std::string_view text) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  for (const unsigned char byte : text) {
    out += kDigits[byte >> 4];
    out += kDigits[byte & 15];
  }
  return out;
}

std::string Unhex(std::string_view hex) {
  const auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
  std::string out;
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
    out += static_cast<char>(digit(hex[i]) * 16 + digit(hex[i + 1]));
  return out;
}

bool ValidUtf8(std::string_view text) {
  for (std::size_t i = 0; i < text.size();) {
    const auto byte = static_cast<unsigned char>(text[i]);
    std::size_t length = 1;
    std::uint32_t point = byte;
    if (byte >= 0xf0 && byte <= 0xf4) {
      length = 4;
      point = byte & 0x07;
    } else if (byte >= 0xe0) {
      length = byte <= 0xef ? 3 : 0;
      point = byte & 0x0f;
    } else if (byte >= 0xc2) {
      length = 2;
      point = byte & 0x1f;
    } else if (byte >= 0x80) {
      length = 0;
    }
    if (length == 0 || i + length > text.size())
      return false;
    for (std::size_t k = 1; k < length; ++k) {
      const auto next = static_cast<unsigned char>(text[i + k]);
      if ((next & 0xc0) != 0x80)
        return false;
      point = (point << 6) | (next & 0x3f);
    }
    if ((length == 3 &&
         (point < 0x800 || (point >= 0xd800 && point <= 0xdfff))) ||
        (length == 4 && (point < 0x10000 || point > 0x10ffff)))
      return false;
    i += length;
  }
  return true;
}

// Text as a JSON string, or {"hex": ...} when it is not UTF-8, as pieces are
// stored in the corpus.
gufo::json::Value Text(std::string_view text) {
  if (ValidUtf8(text))
    return gufo::json::Value(std::string(text));
  auto hex = gufo::json::Value::object();
  hex["hex"] = Hex(text);
  return hex;
}

std::string_view Name(EventKind kind) {
  static constexpr std::array<std::string_view, 7> kNames{
      "reasoning",     "content",    "tool",     "final_reasoning",
      "final_content", "final_call", "final_end"};
  return kNames[static_cast<std::size_t>(kind)];
}

std::string_view Name(Outcome outcome) {
  switch (outcome) {
    case Outcome::kComplete:
      return "complete";
    case Outcome::kNotProduced:
      return "tool call not produced";
    case Outcome::kNotCompleted:
      return "tool call not completed";
    case Outcome::kUnsafeStream:
      return "unsafe stream";
  }
  return "?";
}

// One event as the expected files spell it: [kind, fields..., spans].
// Reasoning and content: [kind, text]; tool deltas: ["tool", index, name,
// arguments, "begin"?, "complete"?]; final calls: ["final_call", index, name,
// arguments]; ["final_end", "hide" | "show"]. Source spans follow as
// [[begin, size], ...] when there are any.
gufo::json::Value Json(const Event& event) {
  auto out = gufo::json::Value::array();
  out.push_back(std::string(Name(event.kind)));
  switch (event.kind) {
    case EventKind::kToolDelta:
    case EventKind::kFinalCall:
      out.push_back(event.index);
      out.push_back(Text(event.name));
      out.push_back(Text(event.arguments));
      if (event.begin)
        out.push_back("begin");
      if (event.complete)
        out.push_back("complete");
      break;
    case EventKind::kFinalEnd:
      out.push_back(event.hide_tool_markup ? "hide" : "show");
      break;
    default:
      out.push_back(Text(event.text));
  }
  if (!event.spans.empty()) {
    auto spans = gufo::json::Value::array();
    for (const auto& span : event.spans) {
      auto pair = gufo::json::Value::array();
      pair.push_back(span.begin);
      pair.push_back(span.size);
      spans.push_back(std::move(pair));
    }
    out.push_back(std::move(spans));
  }
  return out;
}

// A run's events, then ["error", outcome] unless it completed.
gufo::json::Value Json(const Run& run) {
  auto out = gufo::json::Value::array();
  for (const auto& event : run.events)
    out.push_back(Json(event));
  if (run.outcome != Outcome::kComplete) {
    auto error = gufo::json::Value::array();
    error.push_back("error");
    error.push_back(std::string(Name(run.outcome)));
    out.push_back(std::move(error));
  }
  return out;
}

std::string Show(const Event& event) {
  return Json(event).dump();
}

gufo::server::GenerationSetup Production(const Setup& setup) {
  auto markup = gufo::server::SelectGenerationMarkup(setup.dialect);
  markup.unenforced_values = setup.unenforced;
  return {
      .initial = setup.initial,
      .reasoning = setup.reasoning,
      .markup = markup,
      .response_format = setup.response_format,
      .constrained_tools = setup.constrained_tools,
      .tool_choice = setup.choice,
      .tools = setup.tools,
      .track_spans = setup.track_spans,
      .buffered = setup.buffered,
  };
}

// What the C callbacks of a run fill.
struct Receiver {
  Run run;
  bool completed{true};

  static int Receive(void* context, const GufoGenerationEvent* raw) noexcept {
    const auto text = [](GufoGenerationBytes bytes) {
      return std::string(reinterpret_cast<const char*>(bytes.data), bytes.len);
    };
    auto& self = *static_cast<Receiver*>(context);
    if (raw->kind == GUFO_GENERATION_UNSATISFIED) {
      self.completed = raw->complete == 0;
      return 0;
    }
    Event event{.kind = static_cast<EventKind>(raw->kind),
                .text = text(raw->text),
                .name = text(raw->name),
                .arguments = text(raw->arguments),
                .index = raw->index,
                .begin = raw->begin != 0,
                .complete = raw->complete != 0,
                .hide_tool_markup = raw->hide_tool_markup != 0};
    for (const auto& span : std::span(raw->spans, raw->span_count))
      event.spans.push_back({span.begin, span.size});
    self.run.events.push_back(std::move(event));
    return 0;
  }
};

Run Drive(const Setup& setup, const std::vector<std::string_view>& pieces,
          bool streamed, bool enforce_required, bool interrupted) {
  const auto production = Production(setup);
  const gufo::server::GenerationParse parse(production);
  std::vector<GufoGenerationBytes> views;
  for (const auto piece : pieces)
    views.push_back(
        {reinterpret_cast<const std::uint8_t*>(piece.data()), piece.size()});
  Receiver receiver;
  const auto status = gufo_generation_parse(
      &parse.config(), views.data(), views.size(), streamed, enforce_required,
      interrupted, &Receiver::Receive, &receiver);
  parse.Rethrow();
  switch (status) {
    case GUFO_GENERATION_COMPLETE:
      break;
    case GUFO_GENERATION_TOOL_CHOICE_UNSATISFIED:
      receiver.run.outcome =
          receiver.completed ? Outcome::kNotProduced : Outcome::kNotCompleted;
      break;
    case GUFO_GENERATION_UNSAFE_STREAM:
      receiver.run.outcome = Outcome::kUnsafeStream;
      break;
    default:
      Expect(false, "the parser runs");
  }
  return std::move(receiver.run);
}

// Streams `pieces` as the Chat, Responses and Messages handlers do, then
// finishes with enforce_required = !interrupted.
Run Stream(const Setup& setup, const std::vector<std::string_view>& pieces,
           bool interrupted) {
  return Drive(setup, pieces, true, !interrupted, interrupted);
}

// Parses a whole response as the buffered Chat handler does.
Run Parse(const Setup& setup, std::string_view text, bool enforce_required) {
  return Drive(setup, {text}, false, enforce_required, false);
}

// What Assembled leaves out, for the explanations below.
struct Leave {
  bool reasoning_whitespace{false};
  std::set<std::size_t> tools;
};

// What a client assembles from a stream: the joined deltas and the final
// events. Equal across splits of one response.
std::string Assembled(const Run& run, const Leave& leave = {}) {
  std::string reasoning;
  std::string content;
  struct Tool {
    std::string name;
    std::string arguments;
    bool complete{false};
  };
  std::map<std::size_t, Tool> tools;
  std::ostringstream out;
  out << Name(run.outcome) << "\n";
  for (const auto& event : run.events) {
    switch (event.kind) {
      case EventKind::kReasoningDelta:
        reasoning += event.text;
        break;
      case EventKind::kContentDelta:
        content += event.text;
        break;
      case EventKind::kToolDelta: {
        auto& tool = tools[event.index];
        if (event.begin)
          tool.name = event.name;
        tool.arguments += event.arguments;
        tool.complete = event.complete;
        break;
      }
      default: {
        auto copy = event;
        copy.spans.clear();
        out << Show(copy) << "\n";
      }
    }
  }
  if (leave.reasoning_whitespace)
    reasoning.erase(reasoning.find_last_not_of(" \t\r\n") + 1);
  out << "reasoning " << Text(reasoning).dump() << "\n";
  out << "content " << Text(content).dump() << "\n";
  for (const auto& [index, tool] : tools)
    if (!leave.tools.contains(index))
      out << "tool #" << index << " " << Text(tool.name).dump() << " "
          << Text(tool.arguments).dump() << (tool.complete ? " complete" : "")
          << "\n";
  return out.str();
}

// The final events of a stream, which must equal the whole-response parse.
Run Finals(const Run& run) {
  Run finals{.outcome = run.outcome};
  for (const auto& event : run.events)
    if (event.kind >= EventKind::kFinalReasoning)
      finals.events.push_back(event);
  return finals;
}

// Responses longer than this are split and truncated at every `Stride`-th
// byte rather than at all of them, unless --exhaustive is given.
constexpr std::size_t kExhaustiveBytes = 96;
bool exhaustive = false;

std::size_t Stride(std::size_t size) {
  return exhaustive || size <= kExhaustiveBytes ? 1 : size / 48;
}

struct Totals {
  std::size_t cases{0};
  std::size_t runs{0};
  std::vector<std::string> failures;
};

// Why a stream assembles differently from the whole response, when that is
// by design; nothing when it is unexplained.
std::optional<std::string> Explained(const Case& item, const Run& whole,
                                     const Run& run) {
  // Partial calls stream only from multi-piece input; one the final parse
  // rejects ends the stream with an error.
  if (run.outcome == Outcome::kUnsafeStream &&
      whole.outcome != Outcome::kUnsafeStream)
    return "a streamed call was retracted";
  // A stream that ends in an error is not a response; only the error must
  // agree.
  if (run.outcome != Outcome::kComplete && run.outcome == whole.outcome)
    return "failed as the whole response did";
  // An interrupted turn drops a call it had begun streaming: everything a
  // client assembled agrees once the calls missing from the final events
  // are left out.
  if (item.interrupted && run.outcome == Outcome::kComplete) {
    const auto dropped = [](const Run& stream) {
      std::set<std::size_t> finals;
      std::set<std::size_t> begun;
      for (const auto& event : stream.events) {
        if (event.kind == EventKind::kFinalCall)
          finals.insert(event.index);
        if (event.kind == EventKind::kToolDelta && event.begin)
          begun.insert(event.index);
      }
      Leave leave;
      std::ranges::set_difference(
          begun, finals, std::inserter(leave.tools, leave.tools.end()));
      return leave;
    };
    const auto leave = dropped(run);
    if (!leave.tools.empty() &&
        Assembled(run, leave) == Assembled(whole, dropped(whole)))
      return "an interrupted turn dropped a begun call";
  }
  // A marker inside a fence still open when it arrives switches the stream
  // to tool mode; the rest of the reasoning then streams from the final,
  // trimmed reasoning.
  if (Assembled(run, {.reasoning_whitespace = true}) ==
      Assembled(whole, {.reasoning_whitespace = true}))
    return "streamed reasoning lost trailing whitespace";
  return std::nullopt;
}

std::vector<std::string_view> Views(const std::vector<std::string>& pieces) {
  return {pieces.begin(), pieces.end()};
}

std::string Joined(const std::vector<std::string>& pieces) {
  std::string text;
  for (const auto& piece : pieces)
    text += piece;
  return text;
}

// A stream's final events equal the parse of the same bytes, unless the
// stream retracted a call it had streamed.
void SameFinals(const std::string& label, const Run& stream, const Run& parse,
                Totals& totals) {
  ++totals.runs;
  if (stream.outcome == Outcome::kUnsafeStream)
    return;
  const auto finals = Json(Finals(stream)).dump();
  const auto parsed = Json(parse).dump();
  if (finals != parsed)
    totals.failures.push_back(label + ": final events differ from the parse" +
                              "\n    stream " + finals + "\n    parse  " +
                              parsed);
}

using Counts = std::map<std::string, std::size_t>;

// Every split of one response: what a client assembles does not depend on
// the split except in the explained ways, counted in `explained`, and every
// stream's final events equal the parse.
void Splits(const Case& item, const std::string& prefix,
            const std::string& text, Counts& explained, Totals& totals) {
  const auto parse = Parse(item.setup, text, !item.interrupted);
  const auto whole =
      Stream(item.setup, {std::string_view(text)}, item.interrupted);
  SameFinals(item.name + " [" + prefix + "whole]", whole, parse, totals);
  const auto reference = Assembled(whole);
  std::vector<std::pair<std::string, std::vector<std::string_view>>> splits;
  if (prefix.empty())
    splits.emplace_back("recorded", Views(item.pieces));
  std::vector<std::string_view> bytes;
  for (std::size_t i = 0; i < text.size(); ++i)
    bytes.push_back(std::string_view(text).substr(i, 1));
  splits.emplace_back("bytes", std::move(bytes));
  for (std::size_t at = 1; at < text.size(); at += Stride(text.size())) {
    const std::string_view view(text);
    splits.emplace_back("split " + std::to_string(at),
                        std::vector{view.substr(0, at), view.substr(at)});
  }
  for (const auto& [name, pieces] : splits) {
    const auto label = item.name + " [" + prefix + name + "]";
    const auto run = Stream(item.setup, pieces, item.interrupted);
    SameFinals(label, run, parse, totals);
    const auto assembled = Assembled(run);
    if (assembled == reference)
      continue;
    if (const auto reason = Explained(item, whole, run)) {
      ++explained[*reason];
      continue;
    }
    totals.failures.push_back(label + ": split-dependent\n  whole:\n" +
                              reference + "  this split:\n" + assembled);
  }
}

std::string Replaced(std::string text, std::string_view from,
                     std::string_view to) {
  for (auto at = text.find(from); at != std::string::npos;
       at = text.find(from, at + to.size()))
    text.replace(at, from.size(), to);
  return text;
}

// Deterministic mutations of every case: truncation at every byte, the
// response quoted inline and in a fence, malformed UTF-8 in the middle, and
// Python literals for JSON ones.
void Mutations(const Case& item, const std::string& text, Counts& explained,
               Totals& totals) {
  auto truncated = item;
  truncated.interrupted = true;
  for (std::size_t at = 0; at < text.size(); at += Stride(text.size())) {
    const std::string_view prefix = std::string_view(text).substr(0, at);
    SameFinals(item.name + " [truncated " + std::to_string(at) + "]",
               Stream(truncated.setup, {prefix}, true),
               Parse(truncated.setup, prefix, false), totals);
  }
  const auto middle = text.size() / 2;
  const std::vector<std::pair<std::string, std::string>> variants{
      {"fenced", "```\n" + text + "\n```\n"},
      {"inline", "`" + text + "`"},
      {"malformed", text.substr(0, middle) + "\xff" + text.substr(middle)},
      {"split scalar",
       text.substr(0, middle) + "\xe2\x82" + text.substr(middle)},
      {"python literals",
       Replaced(Replaced(Replaced(text, "true", "True"), "false", "False"),
                "null", "None")},
  };
  for (const auto& [name, mutated] : variants)
    if (mutated != text)
      Splits(item, name + " ", mutated, explained, totals);
}

Initial ParseInitial(std::string_view name) {
  if (name == "auto")
    return Initial::kAuto;
  if (name == "reasoning")
    return Initial::kReasoning;
  if (name == "content")
    return Initial::kContent;
  Expect(name == "content_after_reasoning", "known initial output state");
  return Initial::kContentAfterReasoning;
}

Choice ParseChoice(std::string_view name) {
  if (name == "none")
    return Choice::kNone;
  if (name == "required")
    return Choice::kRequired;
  Expect(name == "auto", "known tool choice");
  return Choice::kAuto;
}

std::string Piece(const gufo::json::Value& value) {
  return value.is_string() ? value.get_str() : Unhex(value.member_str("hex"));
}

gufo::json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  Expect(file.good(), "readable " + path.string());
  std::stringstream text;
  text << file.rdbuf();
  return gufo::json::parse(text.str());
}

std::vector<Case> Load(const std::filesystem::path& path) {
  const auto corpus = ReadJson(path);
  std::vector<Case> cases;
  for (const auto& entry : corpus.find("cases")->items()) {
    Case item;
    item.name = entry.member_str("name");
    auto& setup = item.setup;
    if (const auto* dialect = entry.find("dialect");
        dialect && dialect->is_string())
      setup.dialect = dialect->get_str();
    const auto& reasoning = entry.find("reasoning")->items();
    setup.reasoning = {reasoning.at(0).get_str(), reasoning.at(1).get_str()};
    setup.initial = ParseInitial(entry.member_str("initial"));
    setup.response_format = entry.find("response_format")->as_bool();
    setup.constrained_tools = entry.find("constrained_tools")->as_bool();
    setup.choice = ParseChoice(entry.member_str("tool_choice"));
    const auto* tools = entry.find("tools");
    if (tools->is_number())
      tools = &corpus.find("tool_sets")->items().at(tools->as_size());
    for (const auto& tool : tools->items())
      setup.tools.push_back(
          {.name = tool.member_str("name"),
           .parameters_json = tool.member_str("parameters_json")});
    setup.track_spans = entry.find("track_spans")->as_bool();
    setup.buffered = entry.find("buffered")->as_bool();
    item.interrupted = entry.find("interrupted")->as_bool();
    for (const auto& piece : entry.find("pieces")->items())
      item.pieces.push_back(Piece(piece));
    cases.push_back(std::move(item));
  }
  return cases;
}

// The expected results of one case. "stream": its events at the recorded
// boundaries; "buffered": the same with the pieces only buffered, absent
// for a buffered case; "parse": the whole-response parse; "split_dependence":
// how many splits of it and its mutations assemble differently from the
// whole response, by documented reason.
gufo::json::Value Results(const Case& item, Totals& totals) {
  ++totals.cases;
  const auto text = Joined(item.pieces);
  auto results = gufo::json::Value::object();
  results["name"] = item.name;
  results["stream"] =
      Json(Stream(item.setup, Views(item.pieces), item.interrupted));
  if (!item.setup.buffered) {
    auto buffered = item.setup;
    buffered.buffered = true;
    results["buffered"] =
        Json(Stream(buffered, Views(item.pieces), item.interrupted));
  }
  results["parse"] = Json(Parse(item.setup, text, !item.interrupted));
  Counts explained;
  Splits(item, "", text, explained, totals);
  Mutations(item, text, explained, totals);
  auto counts = gufo::json::Value::object();
  for (const auto& [reason, count] : explained)
    counts[reason] = count;
  results["split_dependence"] = std::move(counts);
  return results;
}

std::filesystem::path ExpectedPath(const std::filesystem::path& corpus) {
  return corpus.parent_path() / "expected" / corpus.filename();
}

// One case per line, members in a fixed order.
void WriteExpected(const std::filesystem::path& path,
                   const std::vector<gufo::json::Value>& results) {
  std::ofstream out(path, std::ios::binary);
  out << "{\"cases\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    out << (i ? ",\n " : " ") << "{";
    bool first = true;
    for (const auto& [key, value] : results[i].members()) {
      out << (first ? "" : ",\n  ") << gufo::json::Value(key).dump() << ": "
          << value.dump();
      first = false;
    }
    out << "}";
  }
  out << "\n]}\n";
  Expect(out.good(), "wrote " + path.string());
}

void Check(const gufo::json::Value& results, const gufo::json::Value* expected,
           Totals& totals) {
  const auto name = results.member_str("name");
  if (!expected) {
    totals.failures.push_back(name + ": no expected results");
    return;
  }
  for (const auto& [key, value] : results.members()) {
    if (exhaustive && key == "split_dependence")
      continue;
    const auto* stored = expected->find(key);
    if (stored && stored->dump() == value.dump())
      continue;
    // The first differing event of a run, or the whole member.
    std::string want = stored ? stored->dump() : "(absent)";
    std::string got = value.dump();
    std::string where;
    if (stored && stored->is_array() && value.is_array()) {
      const auto& a = stored->items();
      const auto& b = value.items();
      std::size_t i = 0;
      while (i < a.size() && i < b.size() && a[i].dump() == b[i].dump())
        ++i;
      where = " event " + std::to_string(i);
      want = i < a.size() ? a[i].dump() : "(end)";
      got = i < b.size() ? b[i].dump() : "(end)";
    }
    totals.failures.push_back(name + " [" + key + "]" + where +
                              "\n    expected " + want + "\n    actual   " +
                              got);
  }
  if (expected->members().size() != results.members().size())
    totals.failures.push_back(name + ": expected results have other members");
}

// The final calls of `run` as `NAME ARGUMENTS` lines.
std::string FinalCalls(const Run& run) {
  std::string out;
  for (const auto& event : run.events)
    if (event.kind == EventKind::kFinalCall)
      out += event.name + " " + event.arguments + "\n";
  return out;
}

// A runner without a grammar (GenerationMarkup::unenforced_values): in every
// dialect a call whose value fits none of its declared types arrives as the
// model wrote it, whole and at every split. With a grammar the same text still
// loses the call.
void CheckUnenforced() {
  const std::string schema = R"({"type":"object","properties":{
      "name":{"type":"string"},"count":{"type":"integer"},
      "ratio":{"type":"number"},"on":{"type":"boolean"},
      "items":{"type":"array","items":{"type":"integer"}},
      "opts":{"type":"object","properties":{"n":{"type":"integer"}}},
      "size":{"enum":[1,2]}},"required":["name"]})";
  struct Row {
    std::string key;
    std::string value;
    // The arguments where the tags carry no type and where they do; the
    // latter empty when that dialect cannot spell the value.
    std::string untyped;
    std::string typed;
    // The value fits the schema as far as the parser checks it.
    bool fits{false};
  };
  const std::vector<Row> rows{
      {"count", "1.5", R"({"count":1.5})", R"({"count":1.5})"},
      {"count", "1.50", R"({"count":1.50})", R"({"count":1.50})"},
      {"count", "null", R"({"count":null})", R"({"count":null})"},
      {"count", "true", R"({"count":true})", R"({"count":true})"},
      {"count", "many", R"({"count":"many"})", ""},
      {"count", "", R"({"count":""})", ""},
      {"count", "1.2.3", R"({"count":"1.2.3"})", ""},
      {"on", "1234567890123456789012345", R"({"on":1234567890123456789012345})",
       R"({"on":1234567890123456789012345})"},
      {"on", "-0", R"({"on":-0})", R"({"on":-0})"},
      {"on", "1E5", R"({"on":1E5})", R"({"on":1E5})"},
      // Gufo's JSON reader has no such number, so it stays text.
      {"count", "1e400", R"({"count":"1e400"})", ""},
      {"items", R"({"a":[1.50,{"b":null}]})",
       R"({"items":{"a":[1.50,{"b":null}]}})", ""},
      {"items", "[1, 2", R"({"items":"[1, 2"})", ""},
      {"opts", "[1,[2.0]]", R"({"opts":[1,[2.0]]})", R"({"opts":[1,[2.0]]})"},
      {"opts", R"({"n": 1,})", R"({"opts":"{\"n\": 1,}"})", ""},
      {"size", "null", R"({"size":null})", R"({"size":null})"},
      // Read as before: a fitting value, a missing required argument (all
      // rows but one), an unknown one, and nested values, which the parser
      // never checked.
      {"count", "3", R"({"count":3})", R"({"count":3})", true},
      {"extra", "x", R"({"extra":"x"})", "", true},
      {"items", R"(["a",1.50])", R"({"items":["a",1.50]})", "", true},
  };
  const auto call = [](std::string_view dialect, const std::string& key,
                       const std::string& value) {
    if (dialect == "ledger")
      return std::string(kLedgerOpen) + "f>>{" + key + ":" + value + "}" +
             std::string(kLedgerClose);
    if (dialect == "tagged")
      return std::string(kTagOpen) + "f>><" + key + ">" + value + "</" + key +
             ">" + std::string(kTagClose);
    return "<tool_call>\n<function=f>\n<parameter=" + key + ">\n" + value +
           "\n</parameter>\n</function>\n</tool_call>";
  };
  std::size_t runs = 0;
  // JSON packages (Hermes) read Qwen's tags too; their own calls are JSON.
  for (const std::string dialect : {"qwen", "json", "ledger", "tagged"}) {
    for (const auto& row : rows) {
      const auto& want = dialect == "ledger" ? row.typed : row.untyped;
      if (want.empty())
        continue;
      const auto text = "Ordering. " + call(dialect, row.key, row.value);
      for (const bool constrained : {false, true}) {
        // A call the dialect's registered syntax opens is read alike in the
        // tool-only mode and outside it.
        Setup setup{.dialect = dialect,
                    .reasoning = {"<think>", "</think>"},
                    .constrained_tools = constrained,
                    .tools = {{.name = "f", .parameters_json = schema}},
                    .unenforced = true};
        const auto label = dialect + (constrained ? " constrained " : " ") +
                           row.key + "=" + row.value;
        const auto expect_call = [&](const Run& run, const std::string& how) {
          ++runs;
          Expect(run.outcome == Outcome::kComplete &&
                     FinalCalls(run) == "f " + want + "\n",
                 label + " (" + how + "): " + Json(run).dump());
          std::string content;
          for (const auto& event : run.events)
            if (event.kind == EventKind::kFinalContent)
              content = event.text;
          Expect(content.find('<') == std::string::npos,
                 label + " leaves no markup in the content: " + content);
        };
        expect_call(Parse(setup, text, true), "whole");
        const auto streamed = [&](const std::vector<std::string_view>& pieces,
                                  const std::string& how) {
          const auto run = Stream(setup, pieces, false);
          expect_call(run, how);
          std::string arguments;
          bool complete = false;
          for (const auto& event : run.events) {
            if (event.kind != EventKind::kToolDelta)
              continue;
            arguments += event.arguments;
            complete = event.complete;
          }
          Expect(complete && arguments == want,
                 label + " (" + how + ") streams " + arguments);
        };
        const std::string_view view(text);
        std::vector<std::string_view> bytes;
        for (std::size_t i = 0; i < view.size(); ++i)
          bytes.push_back(view.substr(i, 1));
        streamed({view}, "one piece");
        streamed(bytes, "bytes");
        for (std::size_t at = 1; at < view.size(); ++at)
          streamed({view.substr(0, at), view.substr(at)},
                   "split " + std::to_string(at));
        setup.buffered = true;
        streamed(bytes, "buffered");
        setup.buffered = false;

        // Under a grammar nothing changes.
        setup.unenforced = false;
        const auto strict = Parse(setup, text, true);
        const auto stream = Stream(setup, bytes, false);
        // The untyped dialect's scanner calls such text a string, which was
        // always kept.
        const bool kept =
            row.fits || (dialect == "tagged" && !ParsesAsJson(row.value));
        Expect(FinalCalls(strict) == (kept ? "f " + want + "\n" : ""),
               label + " with a grammar: " + Json(strict).dump());
        Expect((stream.outcome == Outcome::kComplete) ==
                   (kept || dialect == "json"),
               label + " streamed with a grammar: " + Json(stream).dump());
      }
    }
  }
  // A Hermes call's JSON was never checked against the schema.
  Setup hermes{.dialect = "json",
               .reasoning = {"<think>", "</think>"},
               .tools = {{.name = "f", .parameters_json = schema}}};
  for (const bool unenforced : {false, true}) {
    hermes.unenforced = unenforced;
    Expect(FinalCalls(Parse(hermes,
                            R"(<tool_call>{"name":"f","arguments":)"
                            R"({"count":1.50,"on":null}}</tool_call>)",
                            true)) == "f {\"count\":1.50,\"on\":null}\n",
           "a JSON call keeps its values");
    // Neither its broken JSON nor an undeclared tool makes a call.
    Expect(
        FinalCalls(
            Parse(
                hermes,
                R"(<tool_call>{"name":"f","arguments":{"count":}}</tool_call>)",
                true))
            .empty(),
        "a broken JSON call has no arguments to deliver");
  }
  Setup several{.dialect = "qwen",
                .reasoning = {"<think>", "</think>"},
                .tools = {{.name = "f", .parameters_json = schema}},
                .unenforced = true};
  const auto two =
      call("qwen", "count", "1.5") + "\n" + call("qwen", "name", "42");
  Expect(FinalCalls(Parse(several, two, true)) ==
             "f {\"count\":1.5}\nf {\"name\":\"42\"}\n",
         "the call after a kept one is read");
  // A string schema whose enum lists no string streams its value as text
  // before the value is complete, so the finished value stays text too.
  auto odd = several;
  odd.tools.front().parameters_json =
      R"({"type":"object","properties":{"v":{"type":"string","enum":[]}}})";
  const auto text = call("qwen", "v", "5");
  std::vector<std::string_view> bytes;
  for (std::size_t i = 0; i < text.size(); ++i)
    bytes.push_back(std::string_view(text).substr(i, 1));
  for (const auto& run : {Parse(odd, text, true), Stream(odd, bytes, false)})
    Expect(run.outcome == Outcome::kComplete &&
               FinalCalls(run) == "f {\"v\":\"5\"}\n",
           "a streamed string stays one: " + Json(run).dump());
  // Two values of one argument leave no safe choice, streamed or not.
  Expect(FinalCalls(Parse(several,
                          "<tool_call>\n<function=f>\n<parameter=count>\n1.5\n"
                          "</parameter>\n<parameter=count>\n2.5\n</parameter>\n"
                          "</function>\n</tool_call>",
                          true))
             .empty(),
         "a repeated argument with another value still loses the call");
  std::cout << runs << " runs without a grammar keep their calls\n";
}

}  // namespace

int main(int argc, char** argv) {
  Expect(argc >= 2,
         "usage: generation_parse_test CORPUS [--exhaustive | --write]");
  RegisterLedgerToolDialect();
  RegisterTaggedToolDialect();
  if (std::string_view(argv[1]) == "--unenforced") {
    CheckUnenforced();
    return 0;
  }
  const std::string_view mode = argc > 2 ? argv[2] : "";
  exhaustive = mode == "--exhaustive";
  const bool write = mode == "--write";
  std::vector<std::filesystem::path> files;
  if (std::filesystem::is_directory(argv[1])) {
    for (const auto& entry : std::filesystem::directory_iterator(argv[1]))
      if (entry.path().extension() == ".json")
        files.push_back(entry.path());
  } else {
    files.push_back(argv[1]);
  }
  std::ranges::sort(files);
  Expect(!files.empty(), "the corpus has files");
  Totals totals;
  for (const auto& file : files) {
    const auto cases = Load(file);
    Expect(!cases.empty(), "the corpus file has cases");
    std::vector<gufo::json::Value> results;
    for (const auto& item : cases)
      results.push_back(Results(item, totals));
    if (write) {
      WriteExpected(ExpectedPath(file), results);
      continue;
    }
    const auto expected = ReadJson(ExpectedPath(file));
    std::map<std::string, const gufo::json::Value*> by_name;
    for (const auto& entry : expected.find("cases")->items())
      by_name[entry.member_str("name")] = &entry;
    Expect(by_name.size() == cases.size(),
           "one expected entry per case in " + file.string());
    for (const auto& item : results) {
      const auto found = by_name.find(item.member_str("name"));
      Check(item, found == by_name.end() ? nullptr : found->second, totals);
    }
  }
  std::cout << "generation_parse_test: " << totals.cases << " cases, "
            << totals.runs << " runs, " << totals.failures.size()
            << " failures\n";
  for (std::size_t i = 0; i < std::min<std::size_t>(totals.failures.size(), 20);
       ++i)
    std::cerr << "FAILURE " << totals.failures[i] << "\n";
  return totals.failures.empty() ? 0 : 1;
}
