// Candidate GF0014: ScanQwenToolCall probes the entire remaining buffer for
// "<tool_call>" after every completed parameter (chat_template.cpp:728), work
// whose result the guard at cpp:729-731 can never read for framed values: the
// guard's first two clauses are the exact negation of framed_value, computed
// at cpp:674-675 on the same unmodified `body` (the advance is at cpp:744,
// after the probe), and for unframed values the guard only consumes a probe
// hit at an index < close, which no "<tool_call>" match can cross because the
// pattern's only '<' is at offset 0 while body[close] is the '<' of
// "</parameter>". Scoping the probe to !framed_value over the current value
// span must therefore reproduce every QwenToolCallScan byte for byte while
// strictly lowering scanned work (stream/mod.rs:54-67 re-parses the whole
// accumulated response per streamed piece; markup/qwen.rs:99-118 scans from
// each opener; generation_parse.cpp:184-197 maps the facade onto this
// scanner).
//
// Oracle independence: every expected value below is hand-derived from the
// documented dialect in src/families/qwen/text/chat_template.hpp (the scan
// struct at :85-95, parameter progress at :63-65, unfinished hold-back at
// :72-74) and the rule comments in the scanner (:611-622 framing, :678-684
// canonical closer, :732-736 legacy recovery). Each fixture is assembled
// from byte-counted parts, so each expected offset is the documented rule
// instantiated on a known layout, never a value read back from a run of the
// scanner.
//
// Semantic assertions only: no assertion inspects a time, a work count or a
// cost ratio, and nothing requires the baseline inefficiency to remain. The
// emitted GUFO_METRIC (wall microseconds of the bounded streaming sweep) is
// measurement, not correctness; a strictly faster scanner that preserves all
// outputs below keeps every check green.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/text/chat_template.hpp"
#include "src/platform/crypto/sha256.hpp"

namespace {

using gufo::crypto::Sha256Hasher;
using gufo::tokenization::QwenToolCallScan;
using gufo::tokenization::ScanQwenToolCall;

int g_failures = 0;

void Fail(const std::string& msg) {
  ++g_failures;
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

void Expect(bool condition, const std::string& msg) {
  if (!condition)
    Fail(msg);
}

std::string Sha256Hex(std::string_view value) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(value.data());
  return gufo::crypto::Sha256Hex({bytes, value.size()});
}

// ---------------------------------------------------------------------------
// Expected shapes, hand-written from the documented contract.
// ---------------------------------------------------------------------------

struct ExpectedParam {
  std::string name;
  std::string value;
  bool framed{false};
  std::size_t progress{0};
};

struct ExpectedScan {
  bool matched{false};
  std::size_t progress{0};
  std::size_t end{0};
  bool has_call{false};
  std::string name;
  bool native{true};
  bool canonical_header{false};
  bool complete{false};
  std::string json_payload;
  std::vector<ExpectedParam> parameters;
  bool has_unfinished{false};
  ExpectedParam unfinished;
};

void ExpectScan(const char* id, const QwenToolCallScan& got,
                const ExpectedScan& want) {
  const std::string p = std::string(id) + ": ";
  Expect(got.matched == want.matched, p + "matched");
  Expect(got.progress == want.progress,
         p + "progress " + std::to_string(got.progress) +
             " != " + std::to_string(want.progress));
  Expect(got.end == want.end, p + "end " + std::to_string(got.end) +
                                  " != " + std::to_string(want.end));
  Expect(got.call.has_value() == want.has_call, p + "call presence");
  if (!got.call.has_value() || !want.has_call)
    return;
  const auto& call = *got.call;
  Expect(call.name == want.name, p + "name '" + call.name + "'");
  Expect(call.native == want.native, p + "native");
  Expect(call.canonical_header == want.canonical_header,
         p + "canonical_header");
  Expect(call.complete == want.complete, p + "complete");
  Expect(call.json_payload == want.json_payload, p + "json_payload");
  Expect(call.parameters.size() == want.parameters.size(),
         p + "parameter count " + std::to_string(call.parameters.size()));
  const std::size_t shared =
      std::min(call.parameters.size(), want.parameters.size());
  for (std::size_t i = 0; i < shared; ++i) {
    const auto& got_parameter = call.parameters[i];
    const auto& want_parameter = want.parameters[i];
    const std::string q =
        p + "parameter[" + std::to_string(i) + "](" + want_parameter.name + ")";
    Expect(got_parameter.name == want_parameter.name, q + " name");
    Expect(got_parameter.value == want_parameter.value, q + " value");
    Expect(got_parameter.framed == want_parameter.framed, q + " framed");
    Expect(got_parameter.progress == want_parameter.progress,
           q + " progress " + std::to_string(got_parameter.progress) +
               " != " + std::to_string(want_parameter.progress));
  }
  Expect(call.unfinished.has_value() == want.has_unfinished,
         p + "unfinished presence");
  if (call.unfinished.has_value() && want.has_unfinished) {
    Expect(call.unfinished->name == want.unfinished.name,
           p + "unfinished name");
    Expect(call.unfinished->value == want.unfinished.value,
           p + "unfinished value");
    Expect(call.unfinished->framed == want.unfinished.framed,
           p + "unfinished framed");
    Expect(call.unfinished->progress == want.unfinished.progress,
           p + "unfinished progress");
  }
}

// Transcript of every observable decision, byte-framed for hashing. A faster
// scanner that preserves semantics extends the same bytes.
void AppendU64(Sha256Hasher& hasher, std::uint64_t value) {
  char buffer[24];
  const int len = std::snprintf(buffer, sizeof(buffer), "%llu",
                                static_cast<unsigned long long>(value));
  hasher.Update({reinterpret_cast<const std::uint8_t*>(buffer),
                 static_cast<std::size_t>(len)});
  hasher.Update({reinterpret_cast<const std::uint8_t*>("|"), 1});
}

void AppendBytes(Sha256Hasher& hasher, std::string_view value) {
  AppendU64(hasher, value.size());
  hasher.Update(
      {reinterpret_cast<const std::uint8_t*>(value.data()), value.size()});
}

void AppendBool(Sha256Hasher& hasher, bool value) {
  hasher.Update({reinterpret_cast<const std::uint8_t*>(value ? "T" : "F"), 1});
}

void AppendParam(Sha256Hasher& hasher,
                 const gufo::tokenization::QwenToolCallParameter& parameter) {
  AppendBytes(hasher, parameter.name);
  AppendBytes(hasher, parameter.value);
  AppendBool(hasher, parameter.framed);
  AppendU64(hasher, parameter.progress);
}

void AppendScan(Sha256Hasher& hasher, const QwenToolCallScan& scan) {
  AppendBool(hasher, scan.matched);
  AppendU64(hasher, scan.progress);
  AppendU64(hasher, scan.end);
  AppendBool(hasher, scan.call.has_value());
  if (!scan.call.has_value())
    return;
  const auto& call = *scan.call;
  AppendBytes(hasher, call.name);
  AppendBool(hasher, call.native);
  AppendBool(hasher, call.canonical_header);
  AppendBool(hasher, call.complete);
  AppendBytes(hasher, call.json_payload);
  AppendU64(hasher, call.parameters.size());
  for (const auto& parameter : call.parameters)
    AppendParam(hasher, parameter);
  AppendBool(hasher, call.unfinished.has_value());
  if (call.unfinished.has_value())
    AppendParam(hasher, *call.unfinished);
}

// ---------------------------------------------------------------------------
// Fixture builders. Offsets come from the assembled layout, implementing the
// documented rule "framed parameter progress is consumed through this
// parameter's own closing tag" (hpp:63-65).
// ---------------------------------------------------------------------------

// The canonical renderer spelling: "<parameter=name>\nVALUE\n</parameter>\n"
// (chat_template.cpp:451-456). Returns the offsets just past each parameter's
// own "</parameter>".
std::string BuildFramedCall(std::string_view function,
                            const std::vector<ExpectedParam>& parameters,
                            std::vector<std::size_t>* closer_end) {
  std::string text = "<tool_call>\n<function=";
  text += function;
  text += '>';
  for (const auto& parameter : parameters) {
    text += "<parameter=";
    text += parameter.name;
    text += ">\n";
    text += parameter.value;
    text += "\n</parameter>";
    // Just past this parameter's own "</parameter>" (12 bytes).
    if (closer_end != nullptr)
      closer_end->push_back(text.size());
    text += "\n";
  }
  text += "</function>\n</tool_call>";
  return text;
}

// The documented unfinished-value rule (hpp:72-74): `framed_body` begins at
// the opening frame newline (framing, removed), and a possible partial
// closing delimiter "\n</parameter>\n" / "\n</parameter>\r\n" is held back from
// the tail.
std::string ExpectedUnfinishedValue(std::string_view framed_body) {
  std::string_view value = framed_body;
  const bool crlf = value.starts_with("\r\n");
  if (crlf) {
    value.remove_prefix(2);
  } else if (value.starts_with('\n')) {
    value.remove_prefix(1);
  }
  const auto hold_back = [](std::string_view v, std::string_view delim) {
    for (auto n = std::min(v.size(), delim.size()); n > 0; --n)
      if (delim.starts_with(v.substr(v.size() - n)))
        return v.substr(0, v.size() - n);
    return v;
  };
  value = hold_back(value, "\n</parameter>\n");
  value = hold_back(value, "\n</parameter>\r\n");
  if (crlf && value.ends_with('\r'))
    value.remove_suffix(1);
  return std::string(value);
}

// ---------------------------------------------------------------------------
// Contract corpus. Every expectation is hand-derived; case comments state
// the rule each case pins.
// ---------------------------------------------------------------------------

void RunCorpus(Sha256Hasher& hasher) {
  // C1 canonical framed three-parameter call. Rule: each framed parameter's
  // progress lands just past its own closer; a complete envelope reports end
  // as the full byte count; scan progress remains the last parameter's.
  {
    const std::vector<ExpectedParam> parameters = {{"path", "a.c", true, 0},
                                                   {"mode", "w", true, 0},
                                                   {"content", "ABC", true, 0}};
    std::vector<std::size_t> closer_end;
    const std::string text =
        BuildFramedCall("write_file", parameters, &closer_end);
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "write_file";
    want.canonical_header = true;
    want.complete = true;
    want.progress = closer_end[2];
    want.end = text.size();
    want.parameters = parameters;
    for (std::size_t i = 0; i < want.parameters.size(); ++i)
      want.parameters[i].progress = closer_end[i];
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C1", got, want);
    AppendScan(hasher, got);
  }

  // C2 literal "<tool_call><function=..." inside a framed value is argument
  // data: the guard never consults the probe when framed_value holds
  // (cpp:729-730), so recovery must not fire.
  {
    const std::vector<ExpectedParam> parameters = {
        {"v", "use <tool_call><function=x> for calls", true, 0}};
    std::vector<std::size_t> closer_end;
    const std::string text = BuildFramedCall("get", parameters, &closer_end);
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.canonical_header = true;
    want.complete = true;
    want.progress = closer_end[0];
    want.end = text.size();
    want.parameters = parameters;
    want.parameters[0].progress = closer_end[0];
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C2", got, want);
    AppendScan(hasher, got);
  }

  // C3 a "</parameter>" line inside a framed value is data: the canonical
  // closer requires a newline-tailed delimiter (cpp:678-698).
  {
    const std::vector<ExpectedParam> parameters = {
        {"v", "first\n</parameter> is literal", true, 0}};
    std::vector<std::size_t> closer_end;
    const std::string text = BuildFramedCall("get", parameters, &closer_end);
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.canonical_header = true;
    want.complete = true;
    want.progress = closer_end[0];
    want.end = text.size();
    want.parameters = parameters;
    want.parameters[0].progress = closer_end[0];
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C3", got, want);
    AppendScan(hasher, got);
  }

  // C4 "#1096": an empty framed value written as "<parameter=v>\n</parameter>"
  // is not a value; the search for the "\n</parameter>\n" delimiter runs to
  // the end, leaving an unfinished parameter at text.size().
  {
    const std::string text =
        "<tool_call>\n<function=f><parameter=v>\n</parameter>\n</function>\n"
        "</tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "f";
    want.canonical_header = true;
    want.complete = false;
    want.progress = text.size();
    want.end = text.size();
    want.has_unfinished = true;
    want.unfinished = {"v", "</parameter>\n</function>\n</tool_call>", true,
                       text.size()};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C4", got, want);
    AppendScan(hasher, got);
  }

  // C5 unframed legacy call: complete parameters parse with framed=false and
  // keep the scan progress at the opener; the envelope end is the full text.
  {
    const std::string text =
        "<tool_call><function=get><parameter=loc>here</parameter></function>"
        "</tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.complete = true;
    want.progress = 11;
    want.end = text.size();
    want.parameters = {{"loc", "here", false, 11}};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C5", got, want);
    AppendScan(hasher, got);
  }

  // C6 documented legacy recovery (cpp:732-736): an unframed, unterminated
  // call with a complete embedded opener inside the current value is dropped
  // before the parameter is stored; the caller resumes past the opener.
  {
    const std::string text =
        "<tool_call><function=get><parameter=loc>see <tool_call><function="
        "nested></parameter></function></tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.complete = false;
    want.progress = 11;
    want.end = 11;
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C6", got, want);
    AppendScan(hasher, got);
  }

  // C7 counter-case to C6: the embedded complete opener sits past the current
  // value's close, so `nested < close` fails and the parameter is kept. A
  // scoped probe that changed this comparison would flip this case.
  {
    const std::string text =
        "<tool_call><function=get><parameter=loc>here</parameter></function> "
        "<tool_call><function=nested><parameter=x>y</parameter></function>"
        "</tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.complete = false;
    want.progress = 11;
    want.end = 11;
    want.parameters = {{"loc", "here", false, 11}};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C7", got, want);
    AppendScan(hasher, got);
  }

  // C8 "A literal <tool_call> alone is always argument data" (cpp:734):
  // unframed, opener inside the value, but not followed by "<function=".
  {
    const std::string text =
        "<tool_call><function=get><parameter=loc>see <tool_call> alone"
        "</parameter></function></tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.complete = true;
    want.progress = 11;
    want.end = text.size();
    want.parameters = {{"loc", "see <tool_call> alone", false, 11}};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C8", got, want);
    AppendScan(hasher, got);
  }

  // C9 unterminated unframed call: no parameter closes, nothing is stored,
  // progress/end stay at the opener for the caller's next-opener resume.
  {
    const std::string text =
        "<tool_call><function=get><parameter=loc>open <tool_call><function="
        "two>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.complete = false;
    want.progress = 11;
    want.end = 11;
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C9", got, want);
    AppendScan(hasher, got);
  }

  // C10 unfinished framed value: progress/end run to text.size() ("Never
  // recover a nested example from inside an unfinished value", cpp:702) and
  // the parameter lands in `unfinished`.
  {
    const std::string text =
        "<tool_call>\n<function=get><parameter=v>\nbig unfinished tail";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "get";
    want.canonical_header = true;
    want.complete = false;
    want.progress = text.size();
    want.end = text.size();
    want.has_unfinished = true;
    want.unfinished = {"v", "big unfinished tail", true, text.size()};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C10", got, want);
    AppendScan(hasher, got);
  }

  // C11 JSON compatibility form: string-unaware tags stop the payload at the
  // envelope close; native=false carries the payload.
  {
    const std::string text = "<tool_call>{\"a\": 1}</tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.native = false;
    want.complete = true;
    want.progress = text.size();
    want.end = text.size();
    want.json_payload = "{\"a\": 1}";
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C11", got, want);
    AppendScan(hasher, got);
  }

  // C12 recovery boundaries belong to the envelope, not quoted JSON data:
  // a "</tool_call>" inside a string does not close the payload.
  {
    const std::string text = "<tool_call>{\"v\": \"</tool_call>\"}</tool_call>";
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.native = false;
    want.complete = true;
    want.progress = text.size();
    want.end = text.size();
    want.json_payload = "{\"v\": \"</tool_call>\"}";
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C12", got, want);
    AppendScan(hasher, got);
  }

  // C13 no envelope, no match.
  {
    const std::string text = "plain text";
    ExpectedScan want;
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C13", got, want);
    AppendScan(hasher, got);
  }

  // C14 compact legacy header with framed values and a compact closer
  // (cpp:691-697 clause 2): the framed parameter updates progress, the
  // following unframed parameter inherits it.
  {
    //            11          12          13       3    12
    const std::string text =
        "<tool_call>"
        "<function=g>"
        "<parameter=a>"
        "\nx\n"
        "</parameter>"
        "<parameter=b>"
        "y"
        "</parameter>"
        "</function>"
        "</tool_call>";
    const std::size_t closer_end_a = 11 + 12 + 13 + 3 + 12;  // 51
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "g";
    want.complete = true;
    want.progress = closer_end_a;
    want.end = text.size();
    want.parameters = {{"a", "x", true, closer_end_a},
                       {"b", "y", false, closer_end_a}};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C14", got, want);
    AppendScan(hasher, got);
  }

  // C15 CRLF framing under a CRLF header: kNativeCallOpen is the exact
  // canonical spelling with '\n', so canonical_header stays false while the
  // framed value still strips the "\r\n" frame on both sides (cpp:614-622).
  {
    //            11      2   12          13        2    4   2   12
    const std::string text =
        "<tool_call>"
        "\r\n"
        "<function=f>"
        "<parameter=v>"
        "\r\n"
        "line"
        "\r\n"
        "</parameter>"
        "\r\n</function>\r\n</tool_call>";
    const std::size_t closer_end = 11 + 2 + 12 + 13 + 2 + 4 + 2 + 12;  // 58
    ExpectedScan want;
    want.matched = true;
    want.has_call = true;
    want.name = "f";
    want.complete = true;
    want.progress = closer_end;
    want.end = text.size();
    want.parameters = {{"v", "line", true, closer_end}};
    const auto got = ScanQwenToolCall(text);
    ExpectScan("C15", got, want);
    AppendScan(hasher, got);
  }
}

// ---------------------------------------------------------------------------
// Streaming workload. Production native-tool streaming re-parses the whole
// accumulated response per piece (stream/mod.rs:61-63) from each opener
// (markup/qwen.rs:99-118) through the facade (generation_parse.cpp:184-197).
// The sweep reproduces that access pattern on the C++ scanner: one
// ScanQwenToolCall per piece over the accumulated prefix of a canonical
// framed call with `small_count` parameters closed before a large trailing
// "content" parameter.
// ---------------------------------------------------------------------------

struct Workload {
  std::string text;
  std::vector<ExpectedParam> closed;  // framed params before "content"
  std::size_t value_begin{0};         // first byte of the content value
  std::size_t content_closer_end{0};  // past the content "</parameter>"
  std::string content;
};

// Deterministic 1 MiB content: lowercase letters with a newline every 64th
// byte, never '<' or '>', last byte not a newline.
std::string BuildContent(std::size_t size) {
  std::string content(size, 'a');
  for (std::size_t i = 0; i < size; ++i) {
    content[i] = static_cast<char>('a' + (i / 64 + i) % 26);
    if (i % 64 == 63)
      content[i] = '\n';
  }
  content.back() = 'z';
  return content;
}

Workload BuildWorkload(std::size_t small_count, std::string_view content) {
  Workload workload;
  workload.content = content;
  workload.text = "<tool_call>\n<function=write_file>";
  for (std::size_t i = 0; i < small_count; ++i) {
    const std::string name = "s" + std::to_string(i);
    const std::string value = "val" + std::to_string(i);
    workload.text += "<parameter=";
    workload.text += name;
    workload.text += ">\n";
    workload.text += value;
    workload.text += "\n</parameter>";
    const std::size_t closer_end = workload.text.size();
    workload.text += "\n";
    workload.closed.push_back({name, value, true, closer_end});
  }
  workload.text += "<parameter=content>\n";
  workload.value_begin = workload.text.size();
  workload.text += content;
  workload.text += "\n</parameter>";
  workload.content_closer_end = workload.text.size();
  workload.text += "\n</function>\n</tool_call>";
  return workload;
}

struct SweepResult {
  std::size_t pieces{0};
  double scan_us{0.0};
};

// Feeds the canonical call in `piece`-sized pieces, re-scanning the whole
// accumulated prefix like the production streaming parser. Asserts every
// piece against the hand-derived expectations and hashes the transcripts
// when `hasher` is set. Times only the scanner calls themselves.
SweepResult RunSweep(const Workload& workload, std::size_t piece,
                     Sha256Hasher* hasher) {
  SweepResult sweep;
  const std::size_t size = workload.text.size();
  for (std::size_t limit = piece;; limit += piece) {
    const std::size_t prefix = std::min(limit, size);
    const bool final_piece = prefix == size;
    const auto start = std::chrono::steady_clock::now();
    const auto scan =
        ScanQwenToolCall(std::string_view(workload.text).substr(0, prefix));
    const auto stop = std::chrono::steady_clock::now();
    sweep.scan_us +=
        std::chrono::duration<double, std::micro>(stop - start).count();
    ++sweep.pieces;

    const std::string p = "sweep@" + std::to_string(prefix) + ": ";
    Expect(scan.matched, p + "matched");
    Expect(scan.call.has_value(), p + "call present");
    if (scan.call.has_value()) {
      Expect(scan.call->name == "write_file", p + "name");
      Expect(scan.call->canonical_header, p + "canonical_header");
      Expect(scan.call->native, p + "native");
      Expect(scan.call->parameters.size() ==
                 workload.closed.size() + (final_piece ? 1 : 0),
             p + "parameter count " +
                 std::to_string(scan.call->parameters.size()));
      const std::size_t shared =
          std::min(scan.call->parameters.size(), workload.closed.size());
      for (std::size_t i = 0; i < shared; ++i) {
        Expect(scan.call->parameters[i].name == workload.closed[i].name,
               p + "parameter[" + std::to_string(i) + "] name");
        Expect(scan.call->parameters[i].value == workload.closed[i].value,
               p + "parameter[" + std::to_string(i) + "] value");
        Expect(scan.call->parameters[i].framed,
               p + "parameter[" + std::to_string(i) + "] framed");
        Expect(scan.call->parameters[i].progress == workload.closed[i].progress,
               p + "parameter[" + std::to_string(i) + "] progress");
      }
      if (final_piece) {
        Expect(scan.call->complete, p + "complete");
        Expect(scan.end == size, p + "end " + std::to_string(scan.end) +
                                     " != " + std::to_string(size));
        Expect(scan.progress == workload.content_closer_end,
               p + "progress " + std::to_string(scan.progress) +
                   " != " + std::to_string(workload.content_closer_end));
        Expect(scan.call->unfinished == std::nullopt, p + "unfinished absent");
        if (scan.call->parameters.size() == workload.closed.size() + 1) {
          const auto& content_param = scan.call->parameters.back();
          Expect(content_param.name == "content", p + "content name");
          Expect(content_param.framed, p + "content framed");
          Expect(content_param.value == workload.content,
                 p + "content bytes differ");
        }
      } else {
        Expect(!scan.call->complete, p + "incomplete while streaming");
        Expect(scan.progress == prefix, p + "progress " +
                                            std::to_string(scan.progress) +
                                            " != " + std::to_string(prefix));
        Expect(scan.end == prefix, p + "end");
        Expect(scan.call->unfinished.has_value(), p + "unfinished present");
        if (scan.call->unfinished.has_value()) {
          // The value region begins at the frame newline before the content.
          const std::size_t frame = workload.value_begin - 1;
          const std::string_view framed_body =
              std::string_view(workload.text).substr(frame, prefix - frame);
          Expect(scan.call->unfinished->name == "content",
                 p + "unfinished name");
          Expect(scan.call->unfinished->framed, p + "unfinished framed");
          Expect(scan.call->unfinished->progress == prefix,
                 p + "unfinished progress");
          Expect(scan.call->unfinished->value ==
                     ExpectedUnfinishedValue(framed_body),
                 p + "unfinished value bytes differ");
        }
      }
    }
    if (hasher != nullptr)
      AppendScan(*hasher, scan);
    if (final_piece)
      break;
  }
  return sweep;
}

// Fixed oracle contract/parameters; hashed into every GUFO_CHECK record.
constexpr const char* kContractSpec =
    "GF0014 ScanQwenToolCall probe scoping contract: corpus C1 canonical "
    "framed multi-parameter (progress past own closer, complete end=whole); "
    "C2 framed value with literal <tool_call><function= stays data; C3 "
    "framed value with same-line </parameter> stays data; C4 empty framed "
    "value #1096 unfinished at whole; C5 unframed legacy complete; C6 "
    "unframed recovery at embedded opener inside value (parameters empty, "
    "progress/end at opener); C7 embedded opener past close keeps the "
    "parameter; C8 literal <tool_call> alone is argument data; C9 "
    "unterminated unframed; C10 unfinished framed value progress/end=whole; "
    "C11 JSON compatibility form; C12 tag inside quoted JSON; C13 no match; "
    "C14 compact legacy header framed+compact closer progress inheritance; "
    "C15 CRLF framing under non-canonical header. All QwenToolCallScan "
    "fields byte-identical. Workload: canonical framed call, small "
    "parameters (sN/valN, framed) preceding a 1048576-byte content value "
    "(letters, newline every 64th byte, final byte 'z'), re-scanned per "
    "4096-byte piece over the accumulated prefix (production feed_piece "
    "pattern), plus one-shot full scan; metric qwen_tool_call_scan_wall_us "
    "over the small=8 sweep; metric excluded from equivalence.";

}  // namespace

int main() {
  std::fprintf(stdout, "qwen_tool_call_scan_test: GF0014 contract corpus\n");
  Sha256Hasher equivalence;
  RunCorpus(equivalence);
  std::fprintf(stdout, "corpus: 15 cases checked, failures so far=%d\n",
               g_failures);

  const std::string content = BuildContent(1048576);
  // Measured workload: 7 closed framed parameters before the large trailing
  // content parameter, exactly the streaming shape of the candidate trigger.
  const Workload measured = BuildWorkload(8, content);
  const SweepResult sweep = RunSweep(measured, 4096, &equivalence);
  std::fprintf(stdout,
               "sweep: closed=7 pieces=%zu content=1048576 piece=4096 "
               "scan_us=%.0f\n",
               sweep.pieces, sweep.scan_us);

  // Diagnostics only, never asserted: the same content with fewer/more
  // preceding closed parameters. The dead per-parameter probe predicts
  // increasing scanned bytes with the closed-parameter count.
  const Workload control = BuildWorkload(2, content);
  const SweepResult control_sweep = RunSweep(control, 4096, nullptr);
  const Workload heavy = BuildWorkload(32, content);
  const SweepResult heavy_sweep = RunSweep(heavy, 4096, nullptr);
  std::fprintf(stdout,
               "diag: small=2 pieces=%zu scan_us=%.0f | small=32 pieces=%zu "
               "scan_us=%.0f\n",
               control_sweep.pieces, control_sweep.scan_us, heavy_sweep.pieces,
               heavy_sweep.scan_us);

  const std::string contract_sha256 = Sha256Hex(kContractSpec);
  std::fflush(stderr);
  if (g_failures == 0) {
    const std::string equivalence_sha256 = equivalence.FinishHex();
    std::printf(
        "GUFO_METRIC {\"name\":\"qwen_tool_call_scan_wall_us\","
        "\"value\":%lld,\"unit\":\"us\",\"direction\":\"lower\","
        "\"equivalence_sha256\":\"%s\"}\n",
        static_cast<long long>(sweep.scan_us + 0.5),
        equivalence_sha256.c_str());
    std::printf(
        "GUFO_CHECK {\"case_id\":\"GF0014\",\"status\":\"pass\","
        "\"contract_sha256\":\"%s\",\"executed\":true}\n",
        contract_sha256.c_str());
    std::fflush(stdout);
    return 0;
  }
  std::printf(
      "GUFO_CHECK {\"case_id\":\"GF0014\",\"status\":\"fail\","
      "\"contract_sha256\":\"%s\",\"executed\":true}\n",
      contract_sha256.c_str());
  std::fflush(stdout);
  return 1;
}
