//! Streams parsed whole and one byte at a time must agree, with stub
//! scanners standing in for the C++ host.

use crate::config::{
    Config, DialectScan, Envelope, Error, Host, Initial, Markup, Mode, QwenCall, QwenScan,
    Reasoning, ScannedArgument, ScannedCall, Tool, ToolChoice, Unsatisfied,
};
use crate::events::Event;
use crate::parse::Parsed;
use crate::quote::QuoteTracker;
use crate::stream::Stream;
use crate::text::{NPOS, find};

/// A JSON-form Qwen scanner (`<tool_call>{json}</tool_call>`) and a toy
/// dialect: `<call:NAME>key=«value»;...</call>`, where a key spelled `key:`
/// reports its value as JSON text rather than a string.
struct Stub;

impl Host for Stub {
    fn qwen_scan(&mut self, text: &[u8]) -> Result<QwenScan, Error> {
        let open = b"<tool_call>";
        let close = b"</tool_call>";
        if !text.starts_with(open) {
            return Ok(QwenScan::default());
        }
        let end = find(text, close, open.len());
        if end == NPOS {
            return Ok(QwenScan {
                matched: true,
                progress: open.len(),
                end: 0,
                call: Some(QwenCall::default()),
            });
        }
        Ok(QwenScan {
            matched: true,
            progress: end + close.len(),
            end: end + close.len(),
            call: Some(QwenCall {
                native: false,
                json_payload: text[open.len()..end].to_vec(),
                complete: true,
                ..QwenCall::default()
            }),
        })
    }

    fn dialect_scan(
        &mut self,
        text: &[u8],
        markers: &[&[u8]],
        partial: bool,
    ) -> Result<DialectScan, Error> {
        assert_eq!(markers, [b"<call:".as_slice()]);
        let mut scan = DialectScan::default();
        let mut cursor = 0;
        loop {
            let begin = find(text, b"<call:", cursor);
            if begin == NPOS {
                return Ok(scan);
            }
            let name_end = find(text, b">", begin);
            if name_end == NPOS {
                return Ok(scan);
            }
            let mut call =
                ScannedCall { name: text[begin + 6..name_end].to_vec(), ..ScannedCall::default() };
            let mut at = name_end + 1;
            loop {
                if text[at..].starts_with(b"</call>") {
                    call.valid = true;
                    call.complete = true;
                    scan.spans.push((begin, at + 7));
                    scan.calls.push(call);
                    cursor = at + 7;
                    break;
                }
                let equals = find(text, "=«".as_bytes(), at);
                let close = find(text, "»;".as_bytes(), at);
                if equals == NPOS {
                    if partial {
                        scan.calls.push(call);
                    }
                    return Ok(scan);
                }
                let value_begin = equals + "=«".len();
                if close == NPOS {
                    if partial {
                        // Hold back a closer that may be arriving, so the
                        // value only grows.
                        let value = &text[value_begin..];
                        let value = value.strip_suffix("»".as_bytes()).unwrap_or(value);
                        let (name, is_string) = key(&text[at..equals]);
                        call.unfinished =
                            Some(ScannedArgument { name, value: value.to_vec(), is_string });
                        scan.calls.push(call);
                    }
                    return Ok(scan);
                }
                let (name, is_string) = key(&text[at..equals]);
                call.arguments.push(ScannedArgument {
                    name,
                    value: text[value_begin..close].to_vec(),
                    is_string,
                });
                at = close + "»;".len();
            }
        }
    }

    fn grammar_accepts(&mut self, _tool: usize, _arguments: &[u8]) -> Result<bool, Error> {
        Ok(true)
    }
}

/// The toy dialect's argument name and whether it reports a string.
fn key(spelled: &[u8]) -> (Vec<u8>, bool) {
    match spelled.strip_suffix(b":") {
        Some(name) => (name.to_vec(), false),
        None => (spelled.to_vec(), true),
    }
}

fn config(initial: Initial, choice: ToolChoice, dialect: bool) -> Config {
    let bytes = |values: &[&str]| values.iter().map(|value| value.as_bytes().to_vec()).collect();
    Config {
        initial,
        mode: Mode::Plain,
        choice,
        track_spans: true,
        buffered: false,
        reasoning: Reasoning {
            open: b"<think>".to_vec(),
            close: b"</think>".to_vec(),
            repeats: false,
        },
        markup: Markup {
            markers: bytes(if dialect { &["<call:"] } else { &["<tool_call>"] }),
            reasoning_markers: Vec::new(),
            closers: bytes(if dialect { &["</call>"] } else { &["</tool_call>"] }),
            qwen_calls: !dialect,
            native: dialect,
            dialect,
            untyped_values: false,
            reasoning_separator: b"\r\n".to_vec(),
            qwen_open: b"<tool_call>".to_vec(),
            envelope: Envelope {
                heads: bytes(&["<invoke name="]),
                parameters: bytes(&["<parameter name="]),
                closers: bytes(&["</invoke>", "</parameter>"]),
            },
        },
        tools: vec![
            Tool::new(
                "weather".to_owned(),
                br#"{"type":"object","properties":{"city":{"type":"string"}}}"#,
            )
            .unwrap(),
        ],
    }
}

/// What a client assembles: joined deltas per kind and call, then the final
/// events, and the error.
fn run(config: &Config, pieces: &[&[u8]], interrupted: bool) -> (Vec<String>, Option<Error>) {
    run_with(&mut Stub, config, pieces, interrupted)
}

fn run_with(
    host: &mut dyn Host,
    config: &Config,
    pieces: &[&[u8]],
    interrupted: bool,
) -> (Vec<String>, Option<Error>) {
    let mut stream = Stream::new(config.clone());
    let mut reasoning = Vec::new();
    let mut content = Vec::new();
    let mut tools: Vec<(String, String, bool)> = Vec::new();
    let mut finals = Vec::new();
    let mut sink = |event: Event<'_>| {
        match event {
            Event::ReasoningDelta { text, .. } => reasoning.extend_from_slice(text),
            Event::ContentDelta { text, .. } => content.extend_from_slice(text),
            Event::ToolDelta { index, name, arguments, begin, complete } => {
                if begin {
                    assert_eq!(index, tools.len());
                    tools.push((String::from_utf8(name.to_vec()).unwrap(), String::new(), false));
                }
                tools[index].1.push_str(std::str::from_utf8(arguments).unwrap());
                tools[index].2 = complete;
            }
            Event::FinalReasoning { text } => {
                finals.push(format!("final reasoning {:?}", String::from_utf8_lossy(text)))
            }
            Event::FinalContent { text, .. } => {
                finals.push(format!("final content {:?}", String::from_utf8_lossy(text)))
            }
            Event::FinalCall { index, name, arguments } => finals.push(format!(
                "final call {index} {} {}",
                String::from_utf8_lossy(name),
                String::from_utf8_lossy(arguments)
            )),
            Event::FinalEnd { hide_tool_markup } => {
                finals.push(format!("final end {hide_tool_markup}"))
            }
        }
        true
    };
    let mut result = Ok(());
    for piece in pieces {
        result = stream.feed(piece, -1, host, &mut sink);
        if result.is_err() {
            break;
        }
    }
    if result.is_ok() {
        result = stream.finish(!interrupted, interrupted, host, &mut sink);
    }
    let mut out = vec![
        format!("reasoning {:?}", String::from_utf8_lossy(&reasoning)),
        format!("content {:?}", String::from_utf8_lossy(&content)),
        format!("tools {tools:?}"),
    ];
    out.extend(finals);
    (out, result.err())
}

/// The stream of `text` whole, one byte at a time and at every two-piece
/// split assembles the same response.
fn check(config: &Config, text: &str) -> (Vec<String>, Option<Error>) {
    let text = text.as_bytes();
    let whole = run(config, &[text], false);
    let bytes: Vec<&[u8]> = text.chunks(1).collect();
    assert_eq!(run(config, &bytes, false), whole, "bytes of {:?}", String::from_utf8_lossy(text));
    for at in 1..text.len() {
        assert_eq!(
            run(config, &[&text[..at], &text[at..]], false),
            whole,
            "split {at} of {:?}",
            String::from_utf8_lossy(text)
        );
    }
    whole
}

#[test]
fn reasoning_and_content_split_the_same_one_byte_at_a_time() {
    let (out, error) = check(
        &config(Initial::Auto, ToolChoice::Auto, false),
        "<think>Plan the €.</think>\r\nThe answer is 3 < 5.",
    );
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Plan the €.""#);
    assert_eq!(out[1], r#"content "The answer is 3 < 5.""#);
}

fn repeating(initial: Initial) -> Config {
    let mut config = config(initial, ToolChoice::Auto, false);
    config.reasoning.repeats = true;
    config
}

// A model that writes its turn as blocks (Inkling 2) can think again after
// answering. Its later thoughts join the reasoning and never reach the
// content, streamed or final, as llama.cpp, vLLM and SGLang return them.
#[test]
fn repeating_reasoning_moves_later_thoughts_out_of_the_content() {
    let (out, error) = check(
        &repeating(Initial::Auto),
        "<think>Plan.</think>\r\nAnswer.<think>Again.</think>\r\nMore.",
    );
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Plan.Again.""#);
    assert_eq!(out[1], r#"content "Answer.More.""#);
    assert!(out.contains(&r#"final reasoning "Plan.Again.""#.to_string()));
    assert!(out.contains(&r#"final content "Answer.More.""#.to_string()));
}

#[test]
fn repeating_reasoning_ends_before_a_call_and_at_the_end() {
    let (out, error) = check(
        &repeating(Initial::Content),
        r#"Checking.<think>Need the city.</think><tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#,
    );
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Need the city.""#);
    assert_eq!(out[1], r#"content "Checking.""#);
    assert!(out.contains(&r#"final call 0 weather {"city":"Paris"}"#.to_string()));

    let (out, error) = check(&repeating(Initial::Content), "Done.<think>Unfinished");
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Unfinished""#);
    assert_eq!(out[1], r#"content "Done.""#);
}

// Requests with tools parse under the tool grammar (`Mode::ToolOnly`), where
// the same turns occur.
#[test]
fn repeating_reasoning_under_the_tool_grammar() {
    let mut config = repeating(Initial::Auto);
    config.mode = Mode::ToolOnly;
    let (out, error) = check(&config, "Answer.<think>Again.</think>\r\nMore.");
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Again.""#);
    assert_eq!(out[1], r#"content "Answer.More.""#);
    assert!(out.contains(&r#"final content "Answer.More.""#.to_string()));

    let (out, error) = check(
        &config,
        r#"<think>Plan.</think>Checking.<think>Need the city.</think><tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#,
    );
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Plan.Need the city.""#);
    assert_eq!(out[1], r#"content "Checking.""#);
    assert!(out.contains(&r#"final call 0 weather {"city":"Paris"}"#.to_string()));
}

#[test]
fn repeating_reasoning_after_a_tool_call_reaches_the_client() {
    for mode in [Mode::Plain, Mode::ToolOnly] {
        let mut config = config(Initial::Auto, ToolChoice::Auto, true);
        config.mode = mode;
        config.reasoning.repeats = true;
        let (out, error) = check(
            &config,
            "<think>Plan.</think>Checking.<call:weather>city=«Paris»;</call><think>Again.</think>Done.",
        );
        assert_eq!(error, None);
        assert_eq!(out[0], r#"reasoning "Plan.Again.""#, "{out:?}");
        assert_eq!(out[1], r#"content "Checking.Done.""#);
        assert_eq!(out[3], r#"final reasoning "Plan.Again.""#);
        assert_eq!(out[4], r#"final content "Checking.Done.""#);
        assert!(out.contains(&r#"final call 0 weather {"city":"Paris"}"#.to_string()));
    }
}

#[test]
fn padded_reasoning_before_a_tool_call_keeps_the_later_thought_whole() {
    for mode in [Mode::Plain, Mode::ToolOnly] {
        let mut config = config(Initial::Auto, ToolChoice::Auto, true);
        config.mode = mode;
        config.reasoning.repeats = true;
        let (out, error) = check(
            &config,
            "<think> Plan. </think>x<think>\n Again. \n</think><call:weather>city=«Paris»;</call><think>After.</think>",
        );
        assert_eq!(error, None);
        assert!(out[0].ends_with(r#"\n Again. \nAfter.""#), "{out:?}");
        assert!(out[3].ends_with(r#"Again.After.""#), "{out:?}");
    }
}

#[test]
fn without_repeating_reasoning_a_later_opener_stays_content() {
    let (out, error) = check(
        &config(Initial::Auto, ToolChoice::Auto, false),
        "<think>Plan.</think>\r\nAnswer.<think>Again.</think>More.",
    );
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "Plan.""#);
    assert_eq!(out[1], r#"content "Answer.<think>Again.</think>More.""#);
}

#[test]
fn a_qwen_json_call_parses_one_byte_at_a_time() {
    let (out, error) = check(
        &config(Initial::Content, ToolChoice::Auto, false),
        r#"Calling.<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#,
    );
    assert_eq!(error, None);
    assert_eq!(out[1], r#"content "Calling.""#);
    assert!(out.iter().any(|line| line == r#"final call 0 weather {"city":"Paris"}"#));
}

/// The stub, except that no grammar accepts a call, so the schema-checked
/// fallback for calls in unclosed quotation cannot rescue one.
struct Rejecting;

impl Host for Rejecting {
    fn qwen_scan(&mut self, text: &[u8]) -> Result<QwenScan, Error> {
        Stub.qwen_scan(text)
    }
    fn dialect_scan(
        &mut self,
        text: &[u8],
        markers: &[&[u8]],
        partial: bool,
    ) -> Result<DialectScan, Error> {
        Stub.dialect_scan(text, markers, partial)
    }
    fn grammar_accepts(&mut self, _tool: usize, _arguments: &[u8]) -> Result<bool, Error> {
        Ok(false)
    }
}

#[test]
fn a_call_glued_to_a_closing_fence_parses() {
    // #1678: the model ends its code block and opens the call on one line.
    let config = config(Initial::Content, ToolChoice::Auto, false);
    let text = "```python\nprint(\"hi\")\n```<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
    let (whole, error) = run_with(&mut Rejecting, &config, &[text.as_bytes()], false);
    assert_eq!(error, None);
    assert_eq!(whole[1], r#"content "```python\nprint(\"hi\")\n```""#);
    assert!(whole.iter().any(|line| line == r#"final call 0 weather {"city":"Paris"}"#));
    let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
    assert_eq!(run_with(&mut Rejecting, &config, &bytes, false), (whole, None));
}

#[test]
fn a_quoted_call_after_an_accepted_call_stays_prose() {
    let call = r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}</tool_call>"#;
    for quote in [format!("`{call}`"), format!("\n~~~\n{call}\n~~~\n")] {
        let config = config(Initial::Content, ToolChoice::Auto, false);
        let text = format!("{call} {quote} {call}");
        let (events, error) = check(&config, &text);
        assert_eq!(error, None);
        assert_eq!(events.iter().filter(|e| e.starts_with("final call ")).count(), 2);
    }
}

#[test]
fn a_quoted_marker_stays_prose() {
    let (out, error) = check(
        &config(Initial::Content, ToolChoice::Auto, false),
        "Write `<tool_call>` to call a tool.",
    );
    assert_eq!(error, None);
    assert_eq!(out[1], r#"content "Write `<tool_call>` to call a tool.""#);
}

// A piece can end inside the backtick run or fence line that closes a span
// around a call marker or framing tag. The span is closed only for now: more
// backticks or text on the closing line reopen it, and the tag is markup
// after all. Every split must stream what the whole response does (#1382).
#[test]
fn a_span_the_last_bytes_close_decides_with_the_next_piece() {
    let call = r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}</tool_call>"#;
    let rome = r#"final call 0 weather {"city":"Rome"}"#.to_string();
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    for (config, after) in
        [(config(Initial::Content, ToolChoice::Auto, false), false), (tool_only.clone(), true)]
    {
        // The tool grammar keeps the prose after a call too.
        for (text, before, rest) in [
            (format!("`looks like ``{call}```"), "`looks like ``", "```"),
            (format!("```\n{call}\n```python\n"), "```\n", "\n```python\n"),
            (format!("```\n{call}\n``` x\n"), "```\n", "\n``` x\n"),
            (format!("```\n{call}\n``` \t x\n"), "```\n", "\n``` \t x\n"),
            (format!("~~~\n{call}\n~~~ x\n"), "~~~\n", "\n~~~ x\n"),
        ] {
            let content = if after { format!("{before}{rest}") } else { before.to_string() };
            let (out, error) = check(&config, &text);
            assert_eq!(error, None, "{text}");
            assert_eq!(out[1], format!("content {content:?}"), "{text}");
            assert!(out.contains(&rome), "{text}");
        }
        // Closed after all: the tag is prose and streams once decided.
        for text in [
            format!("`{call}` is the format."),
            format!("```\n{call}\n```\nDone."),
            format!("```\n{call}\n``` \t \nDone."),
            format!("~~~\n{call}\n~~~\t\nDone."),
        ] {
            let (out, error) = check(&config, &text);
            assert_eq!(error, None, "{text}");
            assert_eq!(out[1], format!("content {text:?}"), "{text}");
            assert!(!out.contains(&rome), "{text}");
        }
    }

    // Under the tool grammar a client envelope before such a span waits with
    // it, and streams as the final parse decides, at every split before or
    // after the span's tag. (A piece that ends in the tag streams less, as
    // before such spans were held.)
    let envelope = r#"<invoke name="weather"><parameter name="city">Rome</parameter></invoke>"#;
    let span = r#"`<invoke name="x">`"#;
    let text = format!("See {envelope} and {span}");
    let bytes = text.as_bytes();
    let whole = run(&tool_only, &[bytes], false);
    assert_eq!(whole.1, None);
    assert_eq!(whole.0[1], format!("content {text:?}"));
    assert!(whole.0.contains(&format!("final content {text:?}")), "{whole:?}");
    let tag = text.len() - span.len() + 1..text.len() - 1;
    for at in (1..text.len()).filter(|at| !tag.contains(at)) {
        let split = run(&tool_only, &[&bytes[..at], &bytes[at..]], false);
        assert_eq!(split, whole, "split {at} of {text}");
    }
    // So does every envelope in a run of them that ends at the span. (Its
    // splits inside the run differ, as for such a run without a span.)
    let text = format!("{envelope}{envelope}{span}");
    let (out, error) = run(&tool_only, &[text.as_bytes()], false);
    assert_eq!(error, None);
    assert_eq!(out[1], format!("content {text:?}"));
    assert!(out.contains(&format!("final content {text:?}")), "{out:?}");

    let (out, error) = check(
        &config(Initial::Reasoning, ToolChoice::Auto, false),
        &format!("`looks like ``{call}``` done</think>after"),
    );
    assert_eq!(error, None);
    assert_eq!(out[0], r#"reasoning "`looks like ``""#);
    assert_eq!(out[1], r#"content """#);
    assert!(out.contains(&rome));

    // A client envelope naming a declared tool is framing, not content.
    let (out, error) = check(
        &config(Initial::Content, ToolChoice::Auto, false),
        r#"`x ``<invoke name="weather"><parameter name="city">Rome</parameter></invoke>```"#,
    );
    assert_eq!(error, None);
    assert_eq!(out[1], r#"content "`x ``""#);

    // At the end nothing can reopen the span: its content streams before the
    // final parse decides, also when that parse fails. (Splits of a failing
    // stream may differ: an earlier piece sees the span unfinished.)
    let text = "`<tool_call>{}</tool_call>`";
    let required = config(Initial::Content, ToolChoice::Required, false);
    let (out, error) = run(&required, &[text.as_bytes()], false);
    assert_eq!(error, Some(Error::ToolChoiceUnsatisfied(Unsatisfied::NotProduced)));
    assert_eq!(out[1], format!("content {text:?}"));
    // Nor when the generation is interrupted there.
    for config in [config(Initial::Content, ToolChoice::Auto, false), tool_only] {
        for text in [format!("`{call}`"), format!("```\n{call}\n``` ")] {
            let (out, error) = run(&config, &[text.as_bytes()], true);
            assert_eq!(error, None, "{text}");
            assert_eq!(out[1], format!("content {text:?}"), "{text}");
            assert!(out.contains(&format!("final content {text:?}")), "{text}");
        }
    }
}

// Under the tool grammar every envelope of a run before such a span waits
// with it, however long the run, with prose or an envelope of an undeclared
// tool inside it, in front of an inline span or a fence. Closed after all,
// the run and the span are content, whole and split at the close.
#[test]
fn a_run_of_envelopes_before_such_a_span_streams_as_content() {
    let envelope = r#"<invoke name="weather"><parameter name="city">Rome</parameter></invoke>"#;
    let undeclared = r#"<invoke name="x"><parameter name="city">Rome</parameter></invoke>"#;
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    let runs = [
        envelope.to_string(),
        envelope.repeat(2),
        envelope.repeat(3),
        envelope.repeat(8),
        format!("{envelope} and {envelope}"),
        format!("{envelope}{undeclared}{envelope}"),
    ];
    for run_of in &runs {
        for (span, rest) in [
            (r#"`<invoke name="x">`"#, ""),
            (r#"`<invoke name="x">`"#, " more"),
            ("\n```\n<invoke name=\"x\">\n```", "\ntext"),
            ("\n~~~\n<invoke name=\"x\">\n~~~", " \t\r\ntext"),
        ] {
            let first = format!("{run_of}{span}");
            let text = format!("{first}{rest}");
            for pieces in [vec![text.as_bytes()], vec![first.as_bytes(), rest.as_bytes()]] {
                let (out, error) = run(&tool_only, &pieces, false);
                assert_eq!(error, None, "{text}");
                assert_eq!(out[1], format!("content {text:?}"), "{text}");
                assert!(out.contains(&format!("final content {text:?}")), "{out:?}");
            }
        }
    }
}

// Under the tool grammar the final parse removes only the last client
// envelope of a run, with what follows it, as framing; the stream delivers
// the same content, whole and split.
#[test]
fn a_run_of_envelopes_streams_its_final_content() {
    let envelope = r#"<invoke name="weather"><parameter name="city">Rome</parameter></invoke>"#;
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    let span = r#"`<invoke name="x">`"#;
    let pair = envelope.repeat(2);
    for pieces in [
        vec![format!("See {pair}")],
        vec![format!("See {pair} and more")],
        vec![format!("{pair} ordinary prose")],
        vec![pair.clone(), span.to_string()],
    ] {
        let bytes: Vec<&[u8]> = pieces.iter().map(|piece| piece.as_bytes()).collect();
        let (out, error) = run(&tool_only, &bytes, false);
        assert_eq!(error, None);
        let content = out[1].trim_start_matches("content ");
        assert!(out.contains(&format!("final content {content}")), "{pieces:?}: {out:?}");
    }
}

// Runs of client envelopes, with prose, an undeclared tool's envelope, a
// truncated envelope or a quoted head among them and prose after them,
// stream the final content whole, one byte at a time and at every split.
#[test]
fn runs_of_envelopes_stream_their_final_content_at_every_split() {
    let envelope = r#"<invoke name="weather"><parameter name="city">Rome</parameter></invoke>"#;
    let undeclared = r#"<invoke name="x"><parameter name="city">Rome</parameter></invoke>"#;
    let truncated = r#"<invoke name="weather"><parameter name="city">Ro"#;
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    let parts = [envelope, undeclared, " and more", "\n", r#"`<invoke name="x">`"#];
    let mut texts = vec![String::new()];
    for _ in 0..3 {
        texts = texts.iter().flat_map(|text| parts.map(|part| format!("{text}{part}"))).collect();
        for text in &texts {
            for text in [text.clone(), format!("See {text}"), format!("{text}{truncated}")] {
                let (out, error) = check(&tool_only, &text);
                assert_eq!(error, None, "{text}");
                let content = out[1].trim_start_matches("content ");
                assert!(out.contains(&format!("final content {content}")), "{text}: {out:?}");
            }
        }
    }
}

// A held envelope's rest is searched once: later pieces search only their
// own bytes, and the last few before them, however long the rest grows.
#[test]
fn a_held_envelope_rest_is_searched_once() {
    use crate::stream::filter::Filter;
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    let mut repeating = tool_only.clone();
    repeating.reasoning.repeats = true;
    let mut plain = config(Initial::Content, ToolChoice::Auto, false);
    plain.reasoning.repeats = true;
    for config in [&tool_only, &repeating, &plain] {
        // A piece that ends on a span's close with a `<` in it makes the
        // envelope before that span wait too.
        for piece in [b"ab".as_slice(), b" `<b>`"] {
            let mut filter = Filter::new(config);
            let mut sink = |_: Event<'_>| true;
            let head = r#"See <invoke name="weather"><parameter name="city">"#;
            let rest = "a <b> `c` ".repeat(10_000);
            filter.push(head.as_bytes(), false, -1, config, &mut sink).unwrap();
            filter.push(rest.as_bytes(), false, -1, config, &mut sink).unwrap();
            let searched = filter.searched();
            for _ in 0..1000 {
                filter.push(piece, false, -1, config, &mut sink).unwrap();
            }
            // A few searches per piece, each over the piece and at most a
            // pattern's length before it.
            let more = filter.searched() - searched;
            assert!(more < 1000 * 3 * (piece.len() + 16), "{more}");
            assert_eq!(filter.raw().len(), head.len() + rest.len() + 1000 * piece.len());
        }
    }
}

// Reopened, the span holds a call. The final parse removes the envelope
// right before it as framing and keeps the earlier ones, and the stream
// delivers the same: none lost, none twice.
#[test]
fn before_a_reopened_span_only_the_last_envelope_is_framing() {
    let envelope = r#"<invoke name="weather"><parameter name="city">Rome</parameter></invoke>"#;
    let call = r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}</tool_call>"#;
    let rome = r#"final call 0 weather {"city":"Rome"}"#.to_string();
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    for count in [2, 3, 8] {
        let run_of = envelope.repeat(count);
        for (span, rest, after) in
            [(format!("`{call}`"), "`", "``"), (format!("\n```\n{call}\n```"), "x", "\n```x")]
        {
            let first = format!("{run_of}{span}");
            let text = format!("{first}{rest}");
            let content = format!("{}{after}", envelope.repeat(count - 1));
            for pieces in [
                vec![text.as_bytes()],
                vec![first.as_bytes(), rest.as_bytes()],
                vec![run_of.as_bytes(), span.as_bytes(), rest.as_bytes()],
            ] {
                let (out, error) = run(&tool_only, &pieces, false);
                assert_eq!(error, None, "{text}");
                assert_eq!(out[1], format!("content {content:?}"), "{text}");
                assert!(out.contains(&format!("final content {content:?}")), "{out:?}");
                assert!(out.contains(&rome), "{out:?}");
            }
        }
    }
}

#[test]
fn streamed_content_spans_follow_decoded_offsets_across_pieces() {
    use crate::events::Span;
    let config = config(Initial::Content, ToolChoice::Auto, false);
    let mut stream = Stream::new(config);
    let expected = "a€b�c�".as_bytes();
    let mut offset = 0;
    let mut sink = |event: Event<'_>| {
        if let Event::ContentDelta { text, spans } = event {
            assert_eq!(spans, &[Span { begin: offset, size: text.len() }]);
            assert_eq!(&expected[offset..offset + text.len()], text);
            offset += text.len();
        }
        true
    };
    for bytes in [b"a\xe2".as_slice(), b"\x82", b"\xacb\xf0", b"c", b"\xe2"] {
        stream.feed(bytes, -1, &mut Stub, &mut sink).unwrap();
    }
    stream.finish(false, false, &mut Stub, &mut sink).unwrap();
    assert_eq!(offset, expected.len());
}

#[test]
fn a_long_closing_fence_keeps_its_provisional_hold() {
    use crate::stream::filter::Filter;
    let config = config(Initial::Content, ToolChoice::Auto, false);
    let mut filter = Filter::new(&config);
    let mut sink = |_: Event<'_>| true;
    filter.push(b"```js\na<b;\n```", false, -1, &config, &mut sink).unwrap();
    // Move the possible tag out of the suffix a split marker could occupy.
    filter.push(&[b'`'; 64], false, -1, &config, &mut sink).unwrap();
    let passes = filter.passes();
    for _ in 0..8 {
        filter.push(&[b'`'; 64], false, -1, &config, &mut sink).unwrap();
    }
    assert_eq!(filter.passes(), passes);
    filter.push(b"\n", true, -1, &config, &mut sink).unwrap();
}

// Spaces or tabs after a closing fence keep its span undecided. They wait
// with it without another pass over the held span, which would cost its
// length once per piece; the next other byte decides, as in one piece. That
// holds after a paragraph too, and under the tool grammar after an envelope,
// where the separator and the envelope wait with the span.
#[test]
fn blanks_after_a_closing_fence_wait_without_another_pass() {
    use crate::stream::filter::Filter;
    let call = r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}</tool_call>"#;
    let envelope = r#"<invoke name="weather"><parameter name="city">Rome</parameter></invoke>"#;
    let mut tool_only = config(Initial::Content, ToolChoice::Auto, false);
    tool_only.mode = Mode::ToolOnly;
    let configs = [
        (config(Initial::Content, ToolChoice::Auto, false), false),
        (config(Initial::Reasoning, ToolChoice::Auto, false), false),
        (tool_only, true),
    ];
    for (config, tool_grammar) in &configs {
        let mut leads = vec![String::new(), "\n".to_string(), "intro\n".to_string()];
        if *tool_grammar {
            leads.push(format!("{envelope}\n"));
        }
        for (lead, (fence, end)) in leads.iter().flat_map(|lead| {
            [("```", "\nDone."), ("```", " x\n"), ("~~~", "\nDone.")].map(|case| (lead, case))
        }) {
            let body = format!("{lead}{fence}\n{}{call}\n{fence}", "<a>".repeat(1000));
            let mut filter = Filter::new(config);
            let mut sink = |_: Event<'_>| true;
            filter.push(body.as_bytes(), false, -1, config, &mut sink).unwrap();
            let passes = filter.passes();
            for _ in 0..100 {
                filter.push(b" ", false, -1, config, &mut sink).unwrap();
                filter.push(b"\t", false, -1, config, &mut sink).unwrap();
            }
            assert_eq!(filter.passes(), passes, "{lead:?}{fence}{end:?}");
            filter.push(end.as_bytes(), false, -1, config, &mut sink).unwrap();
            assert!(filter.passes() > passes, "{lead:?}{fence}{end:?}");

            let blanks = " \t".repeat(100);
            let mut pieces = vec![body.as_bytes()];
            pieces.extend(blanks.as_bytes().chunks(1));
            pieces.push(end.as_bytes());
            let text = format!("{body}{blanks}{end}");
            assert_eq!(
                run(config, &pieces, false),
                run(config, &[text.as_bytes()], false),
                "{text}"
            );
        }
        // After an inline span the next byte decides, a blank too.
        let mut filter = Filter::new(config);
        let mut sink = |_: Event<'_>| true;
        filter.push(format!("x `{call}`").as_bytes(), false, -1, config, &mut sink).unwrap();
        let passes = filter.passes();
        filter.push(b" ", false, -1, config, &mut sink).unwrap();
        assert!(filter.passes() > passes);
    }

    // A pattern that ends in a blank could close in one: every piece is read.
    let mut config = config(Initial::Reasoning, ToolChoice::Auto, false);
    config.reasoning.close = b"</think> ".to_vec();
    let mut filter = Filter::new(&config);
    let mut sink = |_: Event<'_>| true;
    filter.push(format!("```\n{call}\n```").as_bytes(), false, -1, &config, &mut sink).unwrap();
    let passes = filter.passes();
    filter.push(b" ", false, -1, &config, &mut sink).unwrap();
    assert!(filter.passes() > passes);
}

// An explicit end of reasoning, or a later thought's opener, can lie inside
// such a span after a call marker. Reopened, the span makes the call markup,
// and a call before the boundary comes first, so the boundary waits for the
// next piece too.
#[test]
fn a_phase_boundary_inside_such_a_span_waits_for_the_next_piece() {
    let call = r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}</tool_call>"#;
    let rome = r#"final call 0 weather {"city":"Rome"}"#.to_string();
    let reasoning = config(Initial::Reasoning, ToolChoice::Auto, false);
    let mut tool_only = repeating(Initial::Content);
    tool_only.mode = Mode::ToolOnly;
    for (config, text, thought, content) in [
        (reasoning.clone(), format!("`{call}</think>``"), "`", ""),
        (
            config(Initial::Auto, ToolChoice::Auto, false),
            format!("<think>`{call}</think>``"),
            "`",
            "",
        ),
        (repeating(Initial::Content), format!("`{call}<think>``"), "", "`"),
        (tool_only.clone(), format!("`{call}<think>``"), "``", "`"),
    ] {
        let (out, error) = check(&config, &text);
        assert_eq!(error, None, "{text}");
        assert_eq!(out[0], format!("reasoning {thought:?}"), "{text}");
        assert_eq!(out[1], format!("content {content:?}"), "{text}");
        assert!(out.contains(&rome), "{text}");
    }

    // Closed after all: the call is prose before the boundary.
    let (out, error) = check(&reasoning, &format!("`{call}</think>` after"));
    assert_eq!(error, None);
    assert_eq!(out[0], format!("reasoning {:?}", format!("`{call}")));
    assert_eq!(out[1], r#"content "` after""#);
    assert!(!out.contains(&rome));
    // Only the split at the close: an earlier piece ends inside the
    // unfinished span, where content takes the call until the span closes,
    // and a call taken back streams the later thought as content.
    for config in [repeating(Initial::Content), tool_only] {
        let first = format!("`{call}<think>`");
        let text = format!("{first} x");
        let whole = run(&config, &[text.as_bytes()], false);
        assert_eq!(run(&config, &[first.as_bytes(), b" x"], false), whole, "{text}");
        assert_eq!(whole.0[0], r#"reasoning "` x""#, "{text}");
        assert!(!whole.0.contains(&rome), "{text}");
    }
}

#[test]
fn dialect_calls_stream_partial_arguments_that_only_grow() {
    let config = config(Initial::Content, ToolChoice::Auto, true);
    let text = "Sure.<call:weather>city=«Paris»;</call>";
    let (whole, _) = run(&config, &[text.as_bytes()], false);
    let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
    let (streamed, error) = run(&config, &bytes, false);
    assert_eq!(error, None);
    assert_eq!(streamed, whole);
    assert_eq!(streamed[2], r#"tools [("weather", "{\"city\":\"Paris\"}", true)]"#);
}

#[test]
fn required_calls_fail_when_none_is_produced() {
    let (_, error) = check(&config(Initial::Content, ToolChoice::Required, false), "No call.");
    assert_eq!(error, Some(Error::ToolChoiceUnsatisfied(Unsatisfied::NotProduced)));
}

#[test]
fn a_retracted_streamed_call_ends_the_stream_unsafely() {
    let config = config(Initial::Content, ToolChoice::Auto, true);
    // The call streams while partial; the final parse, which needs it
    // complete, drops it.
    let text = "<call:weather>city=«x";
    let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
    assert_eq!(run(&config, &bytes, false).1, Some(Error::UnsafeStream));
    assert_eq!(run(&config, &bytes, true).1, None);
}

#[test]
fn a_stopping_sink_stops_the_stream() {
    let mut stream = Stream::new(config(Initial::Content, ToolChoice::None, false));
    let mut sink = |_: Event<'_>| false;
    assert_eq!(stream.feed(b"text", -1, &mut Stub, &mut sink), Err(Error::Stopped));
    assert_eq!(stream.finish(true, false, &mut Stub, &mut sink), Err(Error::Internal));
}

/// A host whose Qwen scanner panics.
struct Panicking;

impl Host for Panicking {
    fn qwen_scan(&mut self, _text: &[u8]) -> Result<QwenScan, Error> {
        panic!("scanner failed");
    }
    fn dialect_scan(
        &mut self,
        _text: &[u8],
        _markers: &[&[u8]],
        _partial: bool,
    ) -> Result<DialectScan, Error> {
        panic!("scanner failed");
    }
    fn grammar_accepts(&mut self, _tool: usize, _arguments: &[u8]) -> Result<bool, Error> {
        panic!("grammar failed");
    }
}

#[test]
fn a_panic_inside_feed_leaves_the_stream_refusing_input() {
    let mut config = config(Initial::Content, ToolChoice::Auto, false);
    config.markup.native = true;
    let mut stream = Stream::new(config);
    let mut sink = |_: Event<'_>| true;
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stream.feed(b"<tool_call>{", -1, &mut Panicking, &mut sink)
    }));
    assert!(panicked.is_err());
    assert_eq!(stream.feed(b"x", -1, &mut Stub, &mut sink), Err(Error::Internal));
    assert_eq!(stream.finish(true, false, &mut Stub, &mut sink), Err(Error::Internal));
}

#[test]
fn a_self_intersecting_schema_parses_quickly() {
    // Each part of `a` is `a` again; checking a value once used to visit
    // 3^17 schema nodes on every re-parse.
    let mut config = config(Initial::Content, ToolChoice::Auto, true);
    config.tools = vec![
        Tool::new(
            "t".to_owned(),
            br##"{"type":"object","$defs":{"a":{"allOf":[{"$ref":"#/$defs/a"},{"$ref":"#/$defs/a"},{"$ref":"#/$defs/a"}]}},"properties":{"x":{"$ref":"#/$defs/a"}}}"##,
        )
        .unwrap(),
    ];
    let text = "<call:t>x=«1»;</call>";
    let start = std::time::Instant::now();
    let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
    let (out, error) = run(&config, &bytes, false);
    assert!(start.elapsed() < std::time::Duration::from_secs(1));
    assert_eq!(error, None);
    assert_eq!(out[2], r#"tools [("t", "{\"x\":\"1\"}", true)]"#);
}

#[test]
fn dialect_strings_outside_their_schema_take_its_json_type() {
    // DeepSeek may flag 17 a string under enum ["42", 17] (#1715); a string
    // the schema accepts, such as null under a nullable string, stays one.
    let mut config = config(Initial::Content, ToolChoice::Auto, true);
    config.tools = vec![
        Tool::new(
            "t".to_owned(),
            br#"{"type":"object","properties":{"e":{"enum":["42",17]},"n":{"type":["string","null"]}}}"#,
        )
        .unwrap(),
    ];
    for (text, arguments) in [
        ("<call:t>e=«17»;n=«null»;</call>", r#"{\"e\":17,\"n\":\"null\"}"#),
        ("<call:t>e=«42»;</call>", r#"{\"e\":\"42\"}"#),
        ("<call:t>e=« 17 »;</call>", r#"{\"e\":17}"#),
    ] {
        let (whole, error) = run(&config, &[text.as_bytes()], false);
        assert_eq!(error, None);
        assert_eq!(whole[2], format!(r#"tools [("t", "{arguments}", true)]"#));
        // An unfinished value that may still become 17 is not streamed, so
        // deltas only grow.
        let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
        let (streamed, error) = run(&config, &bytes, false);
        assert_eq!(error, None);
        assert_eq!(streamed, whole);
    }
}

#[test]
fn the_schema_reads_dialect_values_that_carry_no_type_marker() {
    // MiniMax's tags carry no type, so its scanner guesses; the schema
    // decides as llama.cpp's MiniMax-M3 parser does (#2177), streamed and
    // not: a schema that may be a string reads the text, any other the JSON.
    let mut config = config(Initial::Content, ToolChoice::Auto, true);
    config.markup.untyped_values = true;
    config.tools = vec![
        Tool::new(
            "t".to_owned(),
            br#"{"type":"object","properties":{"content":{"type":"string"},"days":{"type":"integer"},"either":{"type":["object","string"]},"edits":{"type":"array"},"e":{"enum":["42",17]},"any":{}}}"#,
        )
        .unwrap(),
    ];
    for (text, arguments) in [
        (
            r#"<call:t>content:=«{"name": "kvparse"}»;</call>"#,
            r#"{\"content\":\"{\\\"name\\\": \\\"kvparse\\\"}\"}"#,
        ),
        ("<call:t>content:=« [1, »;</call>", r#"{\"content\":\" [1, \"}"#),
        ("<call:t>days=«3»;</call>", r#"{\"days\":3}"#),
        ("<call:t>days=« 3 »;content=«x»;</call>", r#"{\"days\":3,\"content\":\"x\"}"#),
        // A union admitting a string, or an enum listing one, reads the text.
        (r#"<call:t>either:=«{"a":1}»;</call>"#, r#"{\"either\":\"{\\\"a\\\":1}\"}"#),
        ("<call:t>e:=«17»;</call>", r#"{\"e\":\"17\"}"#),
        (r#"<call:t>edits:=«[{"a":1}]»;</call>"#, r#"{\"edits\":[{\"a\":1}]}"#),
        // An unconstrained schema is not a string: its JSON reading wins.
        ("<call:t>any=«3»;</call>", r#"{\"any\":3}"#),
        // A string no reading fits stays as written.
        ("<call:t>days=«three»;</call>", r#"{\"days\":\"three\"}"#),
        ("<call:t>any=«hello»;</call>", r#"{\"any\":\"hello\"}"#),
    ] {
        let (whole, error) = run(&config, &[text.as_bytes()], false);
        assert_eq!(error, None, "{text}");
        assert_eq!(whole[2], format!(r#"tools [("t", "{arguments}", true)]"#), "{text}");
        let bytes: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
        let (streamed, error) = run(&config, &bytes, false);
        assert_eq!(error, None, "{text}");
        assert_eq!(streamed, whole, "{text}");
    }
    // JSON text that fits no reading still rejects the call, which never
    // completes.
    for text in ["<call:t>days:=«three»;</call>", "<call:t>edits:=«{}»;</call>"] {
        let (whole, _) = run(&config, &[text.as_bytes()], false);
        assert_eq!(whole[2], r#"tools [("t", "{", false)]"#, "{text}");
        assert!(!whole.iter().any(|event| event.starts_with("final call")), "{text}");
    }
}

#[test]
fn a_typed_dialect_keeps_its_string_flags() {
    // DeepSeek's `string="true"` is authoritative: without untyped values the
    // schema neither retypes a string nor rescues refused JSON text.
    let mut config = config(Initial::Content, ToolChoice::Auto, true);
    config.tools = vec![
        Tool::new(
            "t".to_owned(),
            br#"{"type":"object","properties":{"content":{"type":"string"},"days":{"type":"integer"}}}"#,
        )
        .unwrap(),
    ];
    for (text, arguments, complete) in [
        ("<call:t>days=«3»;</call>", r#"{\"days\":\"3\"}"#, true),
        (r#"<call:t>content:=«{"a":1}»;</call>"#, "{", false),
        ("<call:t>days:=«3»;</call>", r#"{\"days\":3}"#, true),
    ] {
        // A rejected call never completes, so its streamed prefix is unsafe.
        let (whole, error) = run(&config, &[text.as_bytes()], false);
        assert_eq!(error.is_none(), complete, "{text}");
        assert_eq!(whole[2], format!(r#"tools [("t", "{arguments}", {complete})]"#), "{text}");
    }
}

// The whole-response parse (`crate::parse::parse`) under a response format
// or the tool grammar gates the reasoning delimiters on the recorded spans
// of emitted control tokens, exactly like the plain path: a delimiter
// spelled in ordinary text is prose, and only an emitted token moves the
// phase.

/// The whole-response parse of `raw` under `config`, with `spans` as the
/// byte ranges the runner emitted as single control tokens.
fn parse_whole(
    config: &Config,
    raw: &[u8],
    spans: Option<&[(usize, usize)]>,
) -> Result<Parsed, Error> {
    let mut quotes = QuoteTracker::default();
    crate::parse::parse(
        raw,
        config,
        spans,
        true,  // enforce_required
        false, // partial
        false, // track
        &mut quotes,
        &mut Stub,
    )
}

/// Assembles a raw response from `parts` and returns it with the byte
/// ranges of the parts listed in `emitted` (0-based indices into `parts`).
fn response_with_spans(parts: &[&[u8]], emitted: &[usize]) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut raw = Vec::new();
    let mut spans = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        if emitted.contains(&index) {
            spans.push((raw.len(), raw.len() + part.len()));
        }
        raw.extend_from_slice(part);
    }
    (raw, spans)
}

#[test]
fn a_spelled_reasoning_close_is_prose_in_structured_mode() {
    let mut config = config(Initial::Auto, ToolChoice::None, false);
    config.mode = Mode::Structured;
    let open = &config.reasoning.open;
    let close = &config.reasoning.close;
    let separator = &config.markup.reasoning_separator;
    // The model writes the close once inside prose and once as an emitted
    // token; only the emitted one ends the phase.
    let prose = b"Think about </think> and then answer.".to_vec();
    let (raw, spans) =
        response_with_spans(&[open, &prose, close, separator, b"The answer."], &[0, 2]);

    let parsed = parse_whole(&config, &raw, Some(&spans)).unwrap();
    assert_eq!(parsed.reasoning, prose);
    assert_eq!(parsed.text, b"The answer.");

    // A backend reporting no token identities keeps the legacy detection:
    // the first spelling ends the phase.
    let legacy = parse_whole(&config, &raw, None).unwrap();
    assert_eq!(legacy.reasoning, b"Think about ");
    assert_eq!(legacy.text, b" and then answer.</think>\r\nThe answer.");
}

#[test]
fn a_spelled_reasoning_close_is_prose_in_tool_only_mode() {
    let mut config = config(Initial::Auto, ToolChoice::Auto, false);
    config.mode = Mode::ToolOnly;
    let open = &config.reasoning.open;
    let close = &config.reasoning.close;
    let separator = &config.markup.reasoning_separator;
    // A close quoted inside the reasoning prose is data; the phase ends at
    // the emitted token.
    let (raw, spans) = response_with_spans(
        &[open, b"Plan. ", close, b" more ", close, separator, b"Answer."],
        &[0, 4],
    );

    let parsed = parse_whole(&config, &raw, Some(&spans)).unwrap();
    assert_eq!(parsed.reasoning, b"Plan. </think> more ");
    assert_eq!(parsed.text, b"Answer.");
}

#[test]
fn a_spelled_reasoning_opener_is_prose_in_structured_mode() {
    let mut config = config(Initial::Auto, ToolChoice::None, false);
    config.mode = Mode::Structured;
    let open = &config.reasoning.open;
    let close = &config.reasoning.close;
    // The backend reports token identities, but none of them covers the
    // opener: the spelled markup is prose and no phase opens.
    let raw = [open.as_slice(), b" prose ".as_slice(), close.as_slice()].concat();

    let parsed = parse_whole(&config, &raw, Some(&[])).unwrap();
    assert_eq!(parsed.reasoning, b"");
    assert_eq!(parsed.text, raw.as_slice());
}
