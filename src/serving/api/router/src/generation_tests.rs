//! The text routes that can stream on a small runner, with refused allocations.

use crate::app::{Call, route_of};
use crate::ffi::{
    GUFO_API_BODY_RESPONSES, GUFO_API_END_OK, GufoApiCaller, GufoApiCancel, GufoApiCompletion,
    GufoApiGenerated, GufoApiGeneration, GufoApiGenerationEvents, GufoApiLogprob, GufoApiStarted,
    GufoApiTextEndedFn, GufoApiTextRunner, GufoApiTokenLogprobs, GufoApiToolNamespace,
};
use crate::host::{Host, Raised, bytes, view};
use crate::reply::Broken;
use crate::tests::table;
use crate::text_tests::{check, end, serves};
use gufo_chat_response::{GufoChatFinishReason, GufoChatMetrics};
use gufo_ffi::testing::{pause_refusal, refuse_nth};
use gufo_generation_parse::{
    GUFO_GENERATION_QWEN_CALLS, GUFO_GENERATION_TRACK_SPANS, GufoGenerationBytes,
    GufoGenerationConfig, GufoGenerationTool, GufoQwenScan,
};
use gufo_http_server::GufoHttpSliceView;
use http::HeaderMap;
use std::ffi::{c_int, c_void};

const OPEN: &[u8] = b"<tool_call>";
const CLOSE: &[u8] = b"</tool_call>";

fn text(bytes: &[u8]) -> GufoGenerationBytes {
    GufoGenerationBytes { data: bytes.as_ptr(), len: bytes.len() }
}

/// What the runner keeps for its one request, whose views the router reads.
struct Kept {
    model: Vec<u8>,
    long: Vec<u8>,
    call: Vec<u8>,
    markers: [GufoGenerationBytes; 1],
    tools: [GufoGenerationTool; 1],
    definitions: [GufoHttpSliceView; 1],
    namespaces: [GufoApiToolNamespace; 1],
    parse: GufoGenerationConfig,
    metrics: GufoChatMetrics,
}

/// Lives as long as the test's thread.
fn kept() -> &'static Kept {
    thread_local! {
        static KEPT: &'static Kept = make();
    }
    KEPT.with(|kept| *kept)
}

fn leaked(text: String) -> &'static [u8] {
    text.into_bytes().leak()
}

#[allow(unsafe_code)]
fn make() -> &'static Kept {
    let long = "t".repeat(1_500);
    let parameters = br#"{"type":"object","properties":{"a":{"type":"string"}}}"#;
    let definition = leaked(format!(
        r#"{{"type":"function","function":{{"name":"f","description":"{long}","parameters":{{}}}}}}"#
    ));
    let tools = [GufoGenerationTool { name: text(b"f"), parameters_json: text(parameters) }];
    // SAFETY: numbers, null pointers and absent functions.
    let (parse, metrics) = unsafe {
        (std::mem::zeroed::<GufoGenerationConfig>(), std::mem::zeroed::<GufoChatMetrics>())
    };
    let kept: &'static mut Kept = Box::leak(Box::new(Kept {
        model: vec![b'm'; 1_500],
        call: format!(r#"<tool_call>{{"name":"f","arguments":{{"a":"{long}"}}}}</tool_call>"#)
            .into_bytes(),
        long: long.into_bytes(),
        markers: [text(OPEN)],
        tools,
        definitions: [view(definition)],
        namespaces: [GufoApiToolNamespace { tool: view(b"f"), name: view(b"n") }],
        parse,
        metrics: GufoChatMetrics { prompt_tokens: 5, completion_tokens: 4, ..metrics },
    }));
    kept.parse = GufoGenerationConfig {
        flags: GUFO_GENERATION_QWEN_CALLS | GUFO_GENERATION_TRACK_SPANS,
        reasoning_open: text(b"<think>"),
        reasoning_close: text(b"</think>"),
        qwen_open: text(OPEN),
        markers: kept.markers.as_ptr(),
        marker_count: 1,
        tools: kept.tools.as_ptr(),
        tool_count: 1,
        qwen_scan: Some(scan),
        ..kept.parse
    };
    kept
}

/// Finds a call written as JSON between its marks.
#[allow(unsafe_code)]
extern "C" fn scan(
    _: *mut c_void,
    input: *const u8,
    len: usize,
    found: *mut GufoQwenScan,
) -> c_int {
    // SAFETY: the parser's contract: `len` readable bytes and a result.
    let (input, found) = unsafe { (std::slice::from_raw_parts(input, len), &mut *found) };
    if !input.starts_with(OPEN) {
        return 0;
    }
    (found.matched, found.has_call, found.progress) = (1, 1, OPEN.len());
    if let Some(at) = input.windows(CLOSE.len()).position(|part| part == CLOSE) {
        found.complete = 1;
        found.json_payload = text(&input[OPEN.len()..at]);
        (found.progress, found.end) = (at + CLOSE.len(), at + CLOSE.len());
    }
    0
}

/// The body names what is asked for: `s`tream, `l`ogprobs, `p`rogress, `t`ools.
fn begin(asked: &[u8], started: &mut GufoApiStarted) {
    let kept = kept();
    let asks = |what| asked.contains(&what);
    started.generation = std::ptr::NonNull::dangling().as_ptr();
    started.model = view(&kept.model);
    started.stream = asks(b's');
    started.include_usage = true;
    started.return_progress = asks(b'p');
    started.has_logprobs = asks(b'l');
    started.top_logprobs = 1;
    if asks(b't') {
        (started.tools, started.tools_len) = (kept.definitions.as_ptr(), 1);
        (started.namespaces, started.namespaces_len) = (kept.namespaces.as_ptr(), 1);
    }
    started.parse = &raw const kept.parse;
}

#[allow(unsafe_code)]
extern "C" fn start_chat(
    _: *mut c_void,
    _: *const GufoApiCaller,
    api: u32,
    body: GufoHttpSliceView,
    _: GufoApiCancel,
    started: *mut GufoApiStarted,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    assert!(api <= GUFO_API_BODY_RESPONSES + 1);
    // SAFETY: the router's own value.
    begin(bytes(&body), unsafe { &mut *started });
    ended(out, &end(GUFO_API_END_OK, b""));
}

#[allow(unsafe_code)]
extern "C" fn start_completion(
    _: *mut c_void,
    _: *const GufoApiCaller,
    request: *const GufoApiCompletion,
    _: GufoApiCancel,
    started: *mut GufoApiStarted,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    // SAFETY: the router's own values.
    let (request, started) = unsafe { (&*request, &mut *started) };
    begin(bytes(&request.prompt), started);
    started.parse = std::ptr::null();
    ended(out, &end(GUFO_API_END_OK, b""));
}

#[allow(unsafe_code)]
extern "C" fn run(
    _: *mut GufoApiGeneration,
    events: *const GufoApiGenerationEvents,
    generated: *mut GufoApiGenerated,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    let kept = kept();
    let pieces: [&[u8]; 5] = [b"<think>", &kept.long, b"</think>", &kept.long, &kept.call];
    let entries = pieces.map(|piece| [GufoApiLogprob { token: view(piece), logprob: -0.5 }; 2]);
    let tokens =
        entries.each_ref().map(|two| GufoApiTokenLogprobs { entries: two.as_ptr(), len: 2 });
    // SAFETY: the router's own values, which outlive the call.
    let (events, generated) = unsafe { (events.as_ref(), &mut *generated) };
    if let Some(events) = events {
        let (start, piece) = (events.start.unwrap(), events.piece.unwrap());
        // SAFETY: called as the interface tells.
        let heard = unsafe {
            start(events.call)
                && events.progress.is_none_or(|progress| progress(events.call, 5, 1, 3, 7))
                && pieces
                    .iter()
                    .zip(&tokens)
                    .all(|(text, token)| piece(events.call, view(text), token))
        };
        generated.cancelled = !heard;
    }
    // The runner's own memory, in C++, is not what this test refuses.
    pause_refusal(true);
    generated.text = view(pieces.concat().leak());
    generated.logprobs = Vec::from(tokens_kept(&pieces)).leak().as_ptr();
    pause_refusal(false);
    generated.logprobs_len = pieces.len();
    generated.finish_reason = GufoChatFinishReason::Stop;
    generated.metrics = &raw const kept.metrics;
    generated.log_details = view(&kept.long);
    generated.usage = view(b"{}");
    ended(out, &end(GUFO_API_END_OK, b""));
}

fn tokens_kept(pieces: &[&'static [u8]; 5]) -> [GufoApiTokenLogprobs; 5] {
    pieces.map(|piece| {
        let two = vec![GufoApiLogprob { token: view(piece), logprob: -0.5 }; 2].leak();
        GufoApiTokenLogprobs { entries: two.as_ptr(), len: 2 }
    })
}

fn host() -> Host {
    let mut table = table(std::ptr::null_mut());
    table.text = GufoApiTextRunner {
        context: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
        serves_model: Some(serves),
        check_sampling: Some(check),
        start_chat: Some(start_chat),
        start_completion: Some(start_completion),
        run: Some(run),
        ..GufoApiTextRunner::NONE
    };
    // SAFETY: the callbacks are static and do not use their context.
    #[allow(unsafe_code)]
    unsafe { Host::new(&table) }.unwrap()
}

#[derive(Debug, PartialEq)]
enum Outcome {
    /// The whole reply went out.
    Replied,
    /// Nothing went out, and the client gets a 500.
    Raised,
    /// The error is the stream's last event.
    BrokenOff,
}

fn ask(host: &Host, path: &str, body: &str, sent: &mut Vec<u8>) -> Outcome {
    let headers = HeaderMap::new();
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let call = Call {
        id: "",
        method: "POST",
        path,
        query: "",
        client: "",
        headers: &headers,
        body: body.as_bytes(),
        cancel,
    };
    let raised = |Raised(text): Raised| {
        assert_eq!(String::from_utf8_lossy(&text), "std::bad_alloc", "{path} {body}");
        Outcome::Raised
    };
    // The table of routes has a fixed size, so its memory does not count.
    pause_refusal(true);
    let route = route_of(host, call.method, call.path).unwrap();
    pause_refusal(false);
    let mut answer = match route(host, &call) {
        Ok(answer) => answer,
        Err(error) => return raised(error),
    };
    assert_eq!(answer.status, 200);
    let Some(stream) = answer.stream.take() else {
        sent.extend_from_slice(&answer.body);
        return Outcome::Replied;
    };
    let ended = (stream.run)(&mut |frame| {
        assert!(sent.len() + frame.len() <= sent.capacity());
        sent.extend_from_slice(frame);
        true
    });
    match ended {
        Ok(ended) if ended.error_code.is_none() => Outcome::Replied,
        Ok(ended) => {
            assert_eq!(ended.error_code.as_deref(), Some("generation_failed"));
            assert!(ended.error_sent);
            Outcome::BrokenOff
        }
        Err(Broken::Raised(error)) => {
            assert!(sent.is_empty());
            raised(error)
        }
        Err(Broken::Instead(answer)) => panic!("{answer:?}"),
    }
}

#[test]
fn a_refused_allocation_ends_only_its_generation() {
    let host = host();
    let _ = kept();
    let (mut raised, mut broken) = (0, 0);
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/completions"] {
        for asked in ["w", "wlt", "s", "slt", "sp"] {
            let body = if path == "/v1/completions" {
                let stream = asked.starts_with('s');
                let progress = asked.contains('p');
                let logprobs = if asked.contains('l') { r#","logprobs":1"# } else { "" };
                format!(
                    r#"{{"prompt":"{asked}","stream":{stream},"return_progress":{progress}{logprobs}}}"#
                )
            } else {
                asked.to_owned()
            };
            let mut whole = Vec::with_capacity(1 << 20);
            assert_eq!(ask(&host, path, &body, &mut whole), Outcome::Replied);
            assert!(whole.len() > 1_500, "{path} {asked}");
            let mut sent = Vec::with_capacity(1 << 20);
            for nth in 1.. {
                sent.clear();
                let (outcome, refused) = refuse_nth(nth, || ask(&host, path, &body, &mut sent));
                if !refused {
                    // The ids are random, but as long as before.
                    assert_eq!((outcome, sent.len()), (Outcome::Replied, whole.len()));
                    break;
                }
                match outcome {
                    Outcome::Replied => panic!("{path} {asked}: refusal {nth} is not told"),
                    Outcome::Raised => raised += 1,
                    Outcome::BrokenOff => broken += 1,
                }
            }
        }
    }
    assert!(raised > 40 && broken > 40, "{raised} {broken}");
}
