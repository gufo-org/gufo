//! The text routes that can stream on a small runner, with refused allocations.

use crate::app::{Call, route_of};
use crate::ffi::GufoApiCancel;
use crate::host::{Host, Raised};
use crate::reply::Broken;
use crate::tests::table;
use crate::text_fake::{self, CONVERSATION, Conversation, Fake, NO_FACTS};
use gufo_ffi::testing::{pause_refusal, refuse_nth};
use gufo_generation_parse::{
    GUFO_GENERATION_QWEN_CALLS, GUFO_GENERATION_TRACK_SPANS, GufoGenerationBytes,
    GufoGenerationConfig, GufoGenerationTool, GufoQwenScan,
};
use gufo_text_backend::{
    Generated, GufoTextModelChatFacts, GufoTextModelNamespace, Listener, Logprob, Run, Start, Stop,
};
use gufo_text_scheduler::Progress;
use http::HeaderMap;
use std::ffi::{c_int, c_void};

const OPEN: &[u8] = b"<tool_call>";
const CLOSE: &[u8] = b"</tool_call>";

fn text(bytes: &[u8]) -> GufoGenerationBytes {
    GufoGenerationBytes { data: bytes.as_ptr(), len: bytes.len() }
}

/// What the model keeps for its one request, whose views the router reads.
struct Kept {
    model: Vec<u8>,
    long: Vec<u8>,
    call: Vec<u8>,
    markers: [GufoGenerationBytes; 1],
    tools: [GufoGenerationTool; 1],
    definitions: [GufoGenerationBytes; 1],
    namespaces: [GufoTextModelNamespace; 1],
    parse: GufoGenerationConfig,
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
    let parse = unsafe { std::mem::zeroed::<GufoGenerationConfig>() };
    let kept: &'static mut Kept = Box::leak(Box::new(Kept {
        model: vec![b'm'; 1_500],
        call: format!(r#"<tool_call>{{"name":"f","arguments":{{"a":"{long}"}}}}</tool_call>"#)
            .into_bytes(),
        long: long.into_bytes(),
        markers: [text(OPEN)],
        tools,
        definitions: [text(definition)],
        namespaces: [GufoTextModelNamespace { tool: text(b"f"), name: text(b"n") }],
        parse,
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
fn facts(asked: &[u8]) -> GufoTextModelChatFacts {
    let kept = kept();
    let asks = |what| asked.contains(&what);
    let mut facts = GufoTextModelChatFacts {
        model: text(&kept.model),
        has_model: true,
        stream: asks(b's'),
        include_usage: true,
        return_progress: asks(b'p'),
        has_logprobs: asks(b'l'),
        top_logprobs: 1,
        ..NO_FACTS
    };
    if asks(b't') {
        (facts.tools, facts.tool_count) = (kept.definitions.as_ptr(), 1);
        (facts.namespaces, facts.namespace_count) = (kept.namespaces.as_ptr(), 1);
    }
    facts
}

/// The one request; the model's own memory is not what this test refuses.
struct Script {
    return_progress: bool,
}

impl Run for Script {
    fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        let kept = kept();
        let pieces: [&[u8]; 5] = [b"<think>", &kept.long, b"</think>", &kept.long, &kept.call];
        pause_refusal(true);
        let logprobs: Vec<_> = pieces
            .iter()
            .map(|piece| vec![Logprob { token: piece.to_vec(), logprob: -0.5, id: 0 }; 2])
            .collect();
        let mut generated =
            Generated { text: pieces.concat(), recorded: true, ..Generated::default() };
        pause_refusal(false);
        generated.numbers.prompt_tokens = 5;
        generated.numbers.completion_tokens = 4;
        if let Some(listener) = listener {
            let progress = Progress { total: 5, cached: 1, processed: 3, time_ms: 7 };
            let heard = listener.start()
                && (!self.return_progress || listener.progress(progress))
                && pieces
                    .iter()
                    .zip(&logprobs)
                    .all(|(text, token)| listener.piece(text, Some(token)));
            generated.numbers.cancelled = !heard;
        }
        generated.logprobs = logprobs;
        Ok(generated)
    }

    fn cancel(&self) {}
}

fn start(_: &[u8], start: Start) -> Result<Box<dyn Run>, Stop> {
    Ok(Box::new(Script { return_progress: start.return_progress }))
}

fn host() -> Host {
    CONVERSATION.set(Conversation { facts, parse: || &raw const kept().parse });
    let source = Fake { start, complete: |_, _| Err(Stop::Unknown) };
    let mut table = table(std::ptr::null_mut());
    table.text = text_fake::backend(text_fake::table(), source);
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
