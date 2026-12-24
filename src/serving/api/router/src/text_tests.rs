//! The text routes on a small runner, with refused allocations.

use crate::ffi::{
    GUFO_API_CHAT_RENDER, GUFO_API_END_GENERATION, GUFO_API_END_INVALID, GUFO_API_END_OK,
    GUFO_API_END_REJECTED, GufoApiCaller, GufoApiCancel, GufoApiCompleted, GufoApiCompletedFn,
    GufoApiCompletion, GufoApiLora, GufoApiLoraFn, GufoApiLoraListing, GufoApiTextEnded,
    GufoApiTextEndedFn, GufoApiTextRunner,
};
use crate::host::{Host, bytes, view};
use crate::tests::{refuse_each, table};
use gufo_chat_request::GufoChatSampling;
use gufo_http_server::GufoHttpSliceView;
use std::ffi::{c_int, c_void};

pub fn end(end: u32, text: &[u8]) -> GufoApiTextEnded {
    GufoApiTextEnded {
        end,
        text: view(text),
        status: 400,
        code: view(b"some_code"),
        retryable: true,
        has_required_bytes: true,
        has_remaining_bytes: false,
        required_bytes: 7,
        remaining_bytes: 0,
        count: 0,
        tokens: std::ptr::null(),
    }
}

/// The text decides how a call ends, and comes back as the message.
fn end_as_told(text: &[u8], ended: GufoApiTextEndedFn, out: *mut c_void) {
    let how = match text.first() {
        Some(b'I') => GUFO_API_END_INVALID,
        Some(b'G') => GUFO_API_END_GENERATION,
        Some(b'R') => GUFO_API_END_REJECTED,
        _ => GUFO_API_END_OK,
    };
    ended(out, &end(how, text));
}

pub extern "C" fn serves(_: *mut c_void, name: GufoHttpSliceView) -> c_int {
    c_int::from(bytes(&name) == b"m")
}

pub extern "C" fn check(
    _: *mut c_void,
    options: *const GufoChatSampling,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    // SAFETY: the router passes the options of the request it reads.
    #[allow(unsafe_code)]
    let seed = unsafe { (*options).seed };
    let message = [b'R'; 2_000];
    end_as_told(if seed == 13 { &message } else { b"" }, ended, out);
}

extern "C" fn complete(
    _: *mut c_void,
    _: *const GufoApiCaller,
    request: *const GufoApiCompletion,
    _: GufoApiCancel,
    completed: GufoApiCompletedFn,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    // SAFETY: the router passes the request it read.
    #[allow(unsafe_code)]
    let text = unsafe { (*request).prompt };
    if bytes(&text).first() != Some(&b'y') {
        return end_as_told(bytes(&text), ended, out);
    }
    let result = GufoApiCompleted {
        text,
        limited: false,
        matched: true,
        cancelled: false,
        stop_sequence: text,
        prompt_tokens: 3,
        cached_prompt_tokens: 2,
        completion_tokens: 1,
        ttft_ms: 1.0,
        mean_inter_token_ms: 2.0,
        max_inter_token_ms: 3.0,
        timings: view(b"{}"),
        usage: view(b"{}"),
        log_details: text,
    };
    completed(out, &raw const result);
}

extern "C" fn tokenize(
    _: *mut c_void,
    _: *const GufoApiCaller,
    text: GufoHttpSliceView,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    let tokens = [4_000_000_000; 2_000];
    let mut end = end(GUFO_API_END_OK, bytes(&text));
    (end.count, end.tokens) = (2_000, tokens.as_ptr());
    ended(out, &raw const end);
}

extern "C" fn chat(
    _: *mut c_void,
    _: *const GufoApiCaller,
    chat_use: u32,
    body: GufoHttpSliceView,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    let text = bytes(&body);
    assert!(chat_use == GUFO_API_CHAT_RENDER || text.first() != Some(&b'y'));
    end_as_told(text, ended, out);
}

extern "C" fn list(
    _: *mut c_void,
    adapter: GufoApiLoraFn,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    let long = [b'p'; 2_000];
    let listing = GufoApiLoraListing {
        id: 1,
        path: view(&long),
        scale: 0.5,
        task_name: view(b""),
        prompt_prefix: view(&long),
        steering: view(b"ablation"),
    };
    adapter(out, &raw const listing);
    end_as_told(b"", ended, out);
}

extern "C" fn replace(
    _: *mut c_void,
    _: *const GufoApiLora,
    len: usize,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    let message = [b'I'; 2_000];
    end_as_told(if len == 200 { b"" } else { &message }, ended, out);
}

fn host() -> Host {
    let mut table = table(std::ptr::null_mut());
    table.text = GufoApiTextRunner {
        context: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
        lora_count: 300,
        serves_model: Some(serves),
        check_sampling: Some(check),
        complete: Some(complete),
        tokenize: Some(tokenize),
        chat: Some(chat),
        list_lora: Some(list),
        replace_lora: Some(replace),
        ..GufoApiTextRunner::NONE
    };
    // SAFETY: the callbacks are static and do not use their context.
    #[allow(unsafe_code)]
    unsafe { Host::new(&table) }.unwrap()
}

#[test]
fn a_refused_allocation_raises_in_the_text_routes() {
    let host = host();
    let long = "y".repeat(5_000);
    // The longest stop sequence the route takes.
    let stop = "z".repeat(4_096);
    let lora = |count: usize| {
        let entries: Vec<_> =
            (0..count).map(|id| format!(r#"{{"id":{id},"scale":0.5}}"#)).collect();
        format!("[{}]", entries.join(","))
    };
    let count = "/v1/chat/completions/input_tokens";
    let mut refusals = 0;
    for (path, body, status) in [
        ("/completion", format!(r#"{{"prompt":"{long}","stop":["{stop}"]}}"#), 200),
        ("/completion", format!(r#"{{"prompt":"y","lora":{}}}"#, lora(200)), 200),
        ("/completion", format!(r#"{{"prompt":"I{long}"}}"#), 400),
        ("/completion", format!(r#"{{"prompt":"G{long}"}}"#), 400),
        ("/completion", r#"{"prompt":"y","seed":13}"#.to_string(), 400),
        ("/completion", format!(r#"{{"prompt":"y","model":"{long}"}}"#), 404),
        ("/completion", format!(r#"{{"prompt":"{long}"#), 400),
        ("/tokenize", format!(r#"{{"content":"{long}"}}"#), 200),
        ("/apply-template", long.clone(), 200),
        ("/apply-template", format!("I{long}"), 400),
        (count, format!("G{long}"), 400),
        (count, format!("R{long}"), 400),
        ("/v1/messages/count_tokens", format!("I{long}"), 400),
        ("/lora-adapters", lora(200), 200),
        ("/lora-adapters", lora(201), 400),
    ] {
        refusals += refuse_each(&host, path, &body, status);
    }
    assert!(refusals > 40, "{refusals}");
}

/// A listing needs no body, and `refuse_each` posts.
#[test]
fn a_refused_allocation_raises_in_the_adapter_listing() {
    use crate::app::{Call, answer_call};
    use gufo_ffi::testing::refuse_nth;
    let host = host();
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let headers = http::HeaderMap::new();
    let call = Call {
        id: "",
        method: "GET",
        path: "/lora-adapters",
        query: "",
        client: "",
        headers: &headers,
        body: b"",
        cancel,
    };
    // The route itself: the table of routes has a fixed size.
    let run = || crate::text::lora_adapters(&host, &call);
    assert!(
        answer_call(&host, &call).unwrap().unwrap().body.starts_with(br#"[{"id":1,"path":"ppp"#)
    );
    let mut refusals = 0;
    while let (answer, true) = refuse_nth(refusals + 1, run) {
        assert_eq!(answer.unwrap_err().0, b"std::bad_alloc");
        refusals += 1;
    }
    assert!(refusals > 1);
}

#[test]
fn a_server_without_a_text_model_has_no_text_routes() {
    let table = table(std::ptr::null_mut());
    // SAFETY: as in `host`.
    #[allow(unsafe_code)]
    let host = unsafe { Host::new(&table) }.unwrap();
    assert!(host.text().is_none());
}
