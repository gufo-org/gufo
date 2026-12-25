//! The text routes on a small runner, with refused allocations.

use crate::ffi::{
    GUFO_API_CHAT_RENDER, GUFO_API_END_GENERATION, GUFO_API_END_INVALID, GUFO_API_END_OK,
    GUFO_API_END_REJECTED, GufoApiCaller, GufoApiCancel, GufoApiCompleted, GufoApiCompletedFn,
    GufoApiCompletion, GufoApiHost, GufoApiLora, GufoApiLoraFn, GufoApiLoraListing, GufoApiProps,
    GufoApiPropsFn, GufoApiSlotFn, GufoApiTextEnded, GufoApiTextEndedFn, GufoApiTextRunner,
};
use crate::host::{Host, Raised, bytes, view};
use crate::tests::{refuse_each, table};
use gufo_chat_request::{GufoChatReasoning, GufoChatSampling};
use gufo_http_server::{GufoHttpBytesSink, GufoHttpSliceView};
use gufo_model_record::{GufoModelRecord, GufoModelSettings, ModelRecord};
use gufo_serve_host::ServedNames;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, LazyLock};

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

/// The served model, whose sampling results differ by the thinking mode.
static SERVED: LazyLock<Arc<ModelRecord>> = LazyLock::new(|| {
    let sampling = |top_k, temperature| GufoChatSampling {
        top_k,
        temperature,
        seed: -1,
        repeat_last_n: 64,
        ..GufoChatSampling::default()
    };
    Arc::new(ModelRecord {
        names: ServedNames::new([b"m".to_vec(), b"alias".to_vec()]),
        path: b"/models/m".to_vec(),
        version: Vec::new(),
        settings: GufoModelSettings {
            context: 4096,
            images: true,
            lora_count: 300,
            max_tokens: 77,
            reasoning: GufoChatReasoning {
                enabled: 0,
                effort: -1,
                preserve_thinking: -1,
                has_budget: 0,
                budget_tokens: 0,
            },
            sampling: [sampling(1, 0.1), sampling(2, 0.7), sampling(3, 0.3)],
        },
    })
});

#[allow(unsafe_code)]
pub extern "C" fn served(
    _: *mut c_void,
    record: *mut *const GufoModelRecord,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    // SAFETY: the router's own variable, which takes this reference.
    unsafe { *record = Arc::into_raw(Arc::clone(&SERVED)) };
    1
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
    host_with(|_| {})
}

/// The host of `host` after `edit`.
fn host_with(edit: impl FnOnce(&mut GufoApiHost)) -> Host {
    // Made here, so that no test refuses its memory.
    LazyLock::force(&SERVED);
    let mut table = table(std::ptr::null_mut());
    table.text = GufoApiTextRunner {
        context: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
        served: Some(served),
        check_sampling: Some(check),
        complete: Some(complete),
        tokenize: Some(tokenize),
        chat: Some(chat),
        list_lora: Some(list),
        replace_lora: Some(replace),
        ..GufoApiTextRunner::NONE
    };
    edit(&mut table);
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

extern "C" fn props(
    _: *mut c_void,
    visit: GufoApiPropsFn,
    _: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    let props = GufoApiProps { slots: 2, shared_state: true, max_prompt_tokens: 9 };
    visit.unwrap()(out, &raw const props);
    1
}

extern "C" fn no_record(
    _: *mut c_void,
    _: *mut *const GufoModelRecord,
    error: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    let message = b"no record";
    error.unwrap()(out, message.as_ptr(), message.len());
    -1
}

/// Answers with the token limit of the request.
#[allow(unsafe_code)]
extern "C" fn complete_with_limit(
    _: *mut c_void,
    _: *const GufoApiCaller,
    request: *const GufoApiCompletion,
    _: GufoApiCancel,
    _: GufoApiCompletedFn,
    ended: GufoApiTextEndedFn,
    out: *mut c_void,
) {
    // SAFETY: the router passes the request it read.
    let limit = unsafe { (*request).max_tokens }.to_string();
    ended(out, &end(GUFO_API_END_INVALID, limit.as_bytes()));
}

fn answered(host: &Host, method: &str, path: &str, body: &str) -> Result<(u16, String), Raised> {
    use crate::app::{Call, answer_call};
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let headers = http::HeaderMap::new();
    let body = body.as_bytes();
    let call =
        Call { id: "", method, path, query: "", client: "", headers: &headers, body, cancel };
    let answer = answer_call(host, &call).unwrap()?;
    Ok((answer.status, String::from_utf8(answer.body).unwrap()))
}

#[test]
fn the_routes_read_the_record_of_the_model() {
    let model = |served| {
        host_with(|table| {
            table.props = Some(props);
            table.slots = Some(no_slots);
            table.text.complete = Some(complete_with_limit);
            table.text.served = Some(served);
        })
    };
    let host = model(served);

    let (status, models) = answered(&host, "GET", "/v1/models", "").unwrap();
    assert_eq!(status, 200);
    let entries: Vec<_> = models.split(r#""id":"#).skip(1).collect();
    assert_eq!(entries.len(), 2, "{models}");
    for (entry, name) in entries.iter().zip(["m", "alias"]) {
        assert!(entry.starts_with(&format!(r#""{name}","#)), "{entry}");
        assert!(entry.contains(r#""owned_by":"gufo","context_length":4096,"architecture":{"input_modalities":["text","image"]}"#), "{entry}");
    }

    assert_eq!(
        answered(&host, "GET", "/props", "").unwrap().1,
        concat!(
            r#"{"model":"m","model_alias":"m","template":"","model_info":{},"#,
            r#""model_path":"/models/m","total_slots":2,"max_prompt_tokens":9,"#,
            r#""default_generation_settings":{"n_ctx":4096,"params":{"#,
            r#""temperature":0.699999988079071,"top_k":2,"top_p":0,"min_p":0,"seed":-1,"#,
            r#""repeat_penalty":0,"repeat_last_n":64,"frequency_penalty":0,"#,
            r#""presence_penalty":0,"max_tokens":77,"n_predict":77}},"#,
            r#""modalities":{"vision":true,"video":false,"audio":false}}"#,
        )
    );

    for (body, status, text) in [
        (r#"{"prompt":"y"}"#, 400, r#""message":"77""#),
        (r#"{"prompt":"y","n_predict":5}"#, 400, r#""message":"5""#),
        (r#"{"prompt":"y","model":"alias"}"#, 400, r#""message":"77""#),
        (r#"{"prompt":"y","model":"other"}"#, 404, "model_not_found"),
    ] {
        let answer = answered(&host, "POST", "/completion", body).unwrap();
        assert!(answer.0 == status && answer.1.contains(text), "{body}: {answer:?}");
    }

    let host = model(no_record);
    for (method, path, body) in [
        ("GET", "/v1/models", ""),
        ("GET", "/props", ""),
        ("POST", "/completion", r#"{"prompt":"y"}"#),
        ("POST", "/v1/completions", r#"{"prompt":"y"}"#),
        ("POST", "/lora-adapters", "[]"),
    ] {
        assert_eq!(answered(&host, method, path, body).unwrap_err().0, b"no record", "{path}");
    }
}

extern "C" fn no_slots(
    _: *mut c_void,
    _: GufoApiSlotFn,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    0
}
