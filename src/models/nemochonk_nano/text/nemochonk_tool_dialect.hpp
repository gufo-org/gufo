// NemoChonk's reasoning and tool-call framing as the runner streams it.
//
// The model writes a turn as
//   [THINK]REASONING[/THINK]ANSWER[TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]...</s>
// where every bracketed spelling is one control token and the arguments are
// json.dumps spelling (", " and ": " separators), as the template renders
// them. Reasoning keeps the literal [THINK] / [/THINK] (the budget tags and the
// response parsers' delimiters). Gufo's tool markers must contain '<' (the
// stream filter looks for calls only from a '<'), so the runner streams the
// call tokens under other names: [TOOL_CALLS] as <[TOOL_CALLS]>, [ARGS] as
// <[ARGS]> and [CALL_ID] as <[CALL_ID]> (StreamSpelling). The constraint
// vocabulary gives those tokens the same text, so a grammar's call syntax
// (open <[TOOL_CALLS]>, NAME, name suffix <[ARGS]>, the JSON object, no
// close) is spelled by the control tokens. Decode() stays literal.
#pragma once

#include <gufo/ext/text.hpp>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace nemochonk::text::dialect {

inline constexpr std::string_view kId = "nemochonk";

/// Streamed spellings of the call control tokens.
inline constexpr std::string_view kCalls = "<[TOOL_CALLS]>";
inline constexpr std::string_view kArgs = "<[ARGS]>";
inline constexpr std::string_view kCallId = "<[CALL_ID]>";

/// Reasoning delimiters: the control tokens' own spellings.
inline constexpr std::string_view kThinkOpen = "[THINK]";
inline constexpr std::string_view kThinkClose = "[/THINK]";

/// The text the runner streams for a control token spelled `spelling`: the
/// call tokens' stream names, every other token its own spelling.
[[nodiscard]] std::string_view StreamSpelling(std::string_view spelling);

/// ext::ToolDialect::scan_tool_calls for the streamed text: calls start at
/// <[TOOL_CALLS]>, name the tool up to <[ARGS]> (an optional <[CALL_ID]>ID
/// between them is skipped) and end with their JSON object. With `partial`,
/// a call whose name is complete and whose object is still open is appended
/// last with complete=false, its closed arguments and an open string argument
/// in `unfinished`. Malformed calls are text.
void ScanToolCalls(std::string_view text, std::span<const std::string_view>,
                   std::vector<gufo::ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial);

/// The dialect the extension registers and the runner selects by kId.
[[nodiscard]] gufo::ext::ToolDialect MakeToolDialect();

}  // namespace nemochonk::text::dialect
