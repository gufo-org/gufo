#!/usr/bin/env python3
"""Generates the NemoChonk chat-template goldens.

  python3 -I nemochonk_gen_goldens.py MODEL.gguf|chat_template.jinja OUT.json

Needs jinja2 only. The template is the GGUF's tokenizer.chat_template (or a
.jinja file with the same text), rendered as transformers'
apply_chat_template renders it: an ImmutableSandboxedEnvironment with
trim_blocks and lstrip_blocks, tojson as json.dumps(ensure_ascii=False) and
raise_exception raising TemplateError. A case the template refuses records the
error message instead of the text.
"""
import json
import struct
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment


def gguf_template(path):
    def rd(f, fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))

    def rs(f):
        (n,) = rd(f, "Q")
        return f.read(n).decode("utf-8")

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def skip(f, t):
        if t in scalar:
            rd(f, scalar[t])
        elif t == 8:
            rs(f)
        elif t == 9:
            (et,) = rd(f, "I")
            (n,) = rd(f, "Q")
            if et in scalar:
                f.seek(struct.calcsize(scalar[et]) * n, 1)
            else:
                for _ in range(n):
                    skip(f, et)
        else:
            raise ValueError(f"GGUF value type {t}")

    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        rd(f, "I")
        rd(f, "Q")
        (nkv,) = rd(f, "Q")
        for _ in range(nkv):
            key = rs(f)
            (t,) = rd(f, "I")
            if key == "tokenizer.chat_template" and t == 8:
                return rs(f)
            skip(f, t)
    raise ValueError("no tokenizer.chat_template")


def load_template(path):
    if path.endswith(".gguf"):
        return gguf_template(path)
    return open(path, encoding="utf-8").read()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
template = env.from_string(load_template(sys.argv[1]))


def U(text):
    return {"role": "user", "content": text}


def S(text):
    return {"role": "system", "content": text}


def A(text=None, **kw):
    m = {"role": "assistant", "content": text}
    m.update(kw)
    return m


def T(text, call_id=None):
    m = {"role": "tool", "content": text}
    if call_id is not None:
        m["tool_call_id"] = call_id
    return m


def call(name, arguments, call_id=None):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        c["id"] = call_id
    return c


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name, e.g. Zürich"},
        "unit": {"type": "string", "enum": ["c", "f"]},
        "days": {"type": "integer", "minimum": 1, "maximum": 14, "default": 1},
        "threshold": {"type": "number", "default": 0.5, "multipleOf": 1e-05}},
        "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "parameters": {
    "type": "object", "properties": {"q": {"type": "string"}, "limit": {"type": "integer", "maximum": 12345678901234567890}}}}}
BARE = {"type": "function", "function": {"name": "ping"}}
NOPARAMS = {"type": "function", "function": {"name": "now", "description": "", "parameters": {}}}

cases = []


def mistral_common_arguments(messages):
    """mistral-common's normalization of string tool-call arguments (the
    official tokenizer): json.loads then json.dumps, a non-JSON string dumped
    as a JSON string, empty as {}. The GGUF template writes strings as is."""
    out = []
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if calls:
            m = dict(m, tool_calls=[dict(c) for c in calls])
            for c in m["tool_calls"]:
                fn = c.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    try:
                        value = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        value = fn["arguments"]
                    c["function"] = dict(fn, arguments=json.dumps(value, ensure_ascii=False))
        out.append(m)
    return out


def case(name, messages, tools=None, tokenize=True, **options):
    entry = {"name": name, "messages": messages}
    if tools is not None:
        entry["tools"] = tools
    entry.update(options)
    kwargs = dict(messages=mistral_common_arguments(messages), tools=tools, bos_token="<s>", eos_token="</s>", add_generation_prompt=True)
    kwargs.update(options)
    try:
        entry["expected"] = template.render(**kwargs)
    except jinja2.exceptions.TemplateError as e:
        entry["error"] = str(e)
    except (TypeError, jinja2.exceptions.UndefinedError) as e:
        entry["error"] = "undefined: " + str(e)
    # Tokenization equals tokenize(expected, parse_special) only when no text
    # spells a control token.
    entry["tokenize"] = tokenize
    cases.append(entry)


case("single_user", [U("Hello!")])
case("empty_conversation", [])
case("system_user", [S("You are terse."), U("Hi")])
case("two_systems", [S("Rule one."), S("Rule two."), U("Go")])
case("system_mid", [S("a"), U("b"), A("c"), S("late system"), U("d")])
case("system_only", [S("only a system prompt")])
case("consecutive_users", [U("first"), U("second"), U(""), U("third")])
case("empty_user", [U("")])
case("assistant_turn", [U("2+2?"), A("4"), U("and 3+3?")])
case("assistant_trailing_spaces", [U("q"), A("answer   "), U("next")])
case("assistant_trailing_newline", [U("q"), A("answer \n "), U("next")])
case("assistant_reasoning_no_strip", [U("q"), A("answer  ", reasoning_content="think hard "), U("next")])
case("assistant_reasoning_field", [U("q"), A("ok", reasoning="via reasoning key")])
case("consecutive_assistants", [U("q"), A("part one  "), A("part two  "), U("next")])
case("consecutive_assistants_reasoning", [U("q"), A("one", reasoning_content="r1"), A("two", reasoning_content="r2")])
case("assistant_last_eos", [U("q"), A("final")])
case("assistant_prefix", [U("q"), A("Sure, here", prefix=True)])
case("assistant_empty", [U("q"), A(""), U("again")])
case("assistant_none_content", [U("q"), A(None), U("again")])
case("unicode", [S("Système: réponds en français 🙂"), U("こんにちは、世界！ Привет   tab\tend")])
case("control_spellings_in_text", [U("literal [INST] and [/INST] and </s> and [THINK]")], tokenize=False)
case("newlines", [U("\n\nleading\n\n"), A("\n"), U("x\r\ny")])

case("tools_basic", [U("Weather in Zürich?")], tools=[WEATHER])
case("tools_many", [S("sys"), U("Find things")], tools=[WEATHER, SEARCH, BARE, NOPARAMS])
case("tools_empty_list", [U("hi")], tools=[])
case("tools_no_user", [S("sys only")], tools=[WEATHER])
case("tool_call_dict", [U("Weather?"), A(None, tool_calls=[call("get_weather", {"city": "Paris", "days": 3, "threshold": 0.25}, "c1")]),
                        T("{\"temp\": 21}", "c1"), U("thanks")], tools=[WEATHER])
case("tool_call_string_args", [U("w"), A("", tool_calls=[call("get_weather", "{\"city\":\"Rome\"}", "x")]), T("sunny", "x")], tools=[WEATHER])
case("tool_call_string_args_respelled", [U("w"), A("", tool_calls=[call("get_weather", "{\"days\":2,\"threshold\":1E-5,\"city\":\"Z\\u00fcrich\"}", "x")]), T("sunny", "x")], tools=[WEATHER])
case("tool_call_string_args_not_json", [U("w"), A("", tool_calls=[call("get_weather", "city=Rome", "x")]), T("sunny", "x")], tools=[WEATHER])
case("tool_call_empty_args", [U("p"), A(None, tool_calls=[call("ping", {}, "p1"), call("ping", "", "p2"), call("ping", None, "p3")]),
                              T("pong1", "p1"), T("pong2", "p2"), T("pong3", "p3")], tools=[BARE])
case("tool_calls_parallel", [U("both"), A("Calling both.", reasoning_content="Two calls needed.",
                                         tool_calls=[call("get_weather", {"city": "Oslo"}, "a"), call("search", {"q": "Oslo news", "limit": 5}, "b")]),
                             T("result b", "b"), T("result a", "a"), U("summarize")], tools=[WEATHER, SEARCH])
case("tool_results_unmatched", [U("u"), A(None, tool_calls=[call("search", {"q": "x"}, "id1")]),
                                T("no id"), T("other id", "zzz"), T("matched", "id1")], tools=[SEARCH])
case("tool_results_no_calls", [U("u"), T("orphan result"), U("again")])
case("tool_calls_split_assistants", [U("u"), A("first", tool_calls=[call("search", {"q": "1"}, "s1")]),
                                     A("second", tool_calls=[call("search", {"q": "2"}, "s2")]),
                                     T("r2", "s2"), T("r1", "s1")], tools=[SEARCH])
case("tool_call_nested_args", [U("n"), A(None, tool_calls=[call("search", {"q": "naïve \"quoted\" \\ back", "filters": {"a": [1, 2.5, None, True], "b": {}}, "big": 2 ** 70, "neg": -0.0, "exp": 1e20}, "n1")]),
                               T("ok", "n1")], tools=[SEARCH])
case("agent_loop", [S("You are a coding agent."), U("Fix the bug."),
                    A("Let me look.", reasoning_content="Read the file first.", tool_calls=[call("search", {"q": "bug"}, "t1")]),
                    T("found in main.c", "t1"),
                    A(None, reasoning_content="Now patch.", tool_calls=[call("search", {"q": "patch"}, "t2")]),
                    T("patched", "t2"), A("Done.", reasoning_content="Verify."), U("Thanks!")], tools=[SEARCH, WEATHER])

for effort in ["low", "high", "max", "", None]:
    case(f"effort_{effort if effort is not None else 'unset'}", [U("think")], reasoning_effort=effort)
case("effort_medium_error", [U("think")], reasoning_effort="medium")
case("effort_after_assistant_first", [A("I start"), U("then user")], reasoning_effort="max")

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "score": {"type": "number"}}, "required": ["answer"]}
case("response_format_schema", [U("json please")], response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": SCHEMA, "strict": True}})
case("response_format_schema_tools", [U("json please")], tools=[WEATHER], reasoning_effort="low",
     response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": SCHEMA}})
case("response_format_object", [U("json")], response_format={"type": "json_object"})
case("response_format_text", [U("plain")], response_format={"type": "text"})
case("response_format_null_schema", [U("x")], response_format={"type": "json_schema", "json_schema": {"name": "n", "schema": None}})
case("response_format_missing_schema", [U("x")], response_format={"type": "json_schema", "json_schema": {"name": "n"}})
case("response_format_null", [U("x")], response_format=None)

case("list_content_user", [{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": ""}, {"type": "text", "text": "part two"}]}])
case("list_content_assistant_strip", [U("q"), {"role": "assistant", "content": [{"type": "text", "text": "a  "}, {"type": "text", "text": "b  "}, {"type": "text", "text": ""}]}, U("n")])
case("list_content_thinking", [U("q"), {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan  "}, {"type": "text", "text": "answer  "},
                                                                          {"type": "thinking", "thinking": "again", "closed": True}, {"type": "text", "text": "more  "}]}, U("n")])
case("list_content_thinking_open", [U("q"), {"role": "assistant", "content": [{"type": "thinking", "thinking": "unfinished", "closed": False}]}])
case("list_then_string_users", [{"role": "user", "content": [{"type": "text", "text": "x"}]}, U("y")])
case("thinking_in_user_error", [{"role": "user", "content": [{"type": "thinking", "thinking": "no"}]}])
case("unknown_part_error", [{"role": "user", "content": [{"type": "audio", "text": "no"}]}])
case("unsupported_role", [U("x"), {"role": "critic", "content": "y"}])

case("media_marker_only", [U("<__media_0__>")], tokenize=True)
case("media_marker_trailing", [U("Describe this <__media_0__>")])
case("media_marker_leading", [U("<__media_0__> and text")])
case("media_marker_two", [U("a <__media_0__> b <__media_1__>")])
case("media_marker_users", [U("<__media_0__>"), U("what is it?")])
case("media_marker_tool", [U("u"), T("<__media_0__> tool text")])
case("media_marker_assistant", [U("u"), A("<__media_0__>  ")])

json.dump({"cases": cases}, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(cases)} cases, {sum('error' in c for c in cases)} errors")
