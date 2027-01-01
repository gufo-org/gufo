//! The text routes on a small runner, with refused allocations.

use crate::ffi::{GufoApiCancel, GufoApiHost};
use crate::host::{Host, Raised};
use crate::tests::{refuse_each, table};
use crate::text_fake::{self, Complete, Fake, StartRun};
use gufo_ffi::testing::pause_refusal;
use gufo_text_backend::{Code, Generated, GufoTextModel, Listener, Refusal, Run, Start, Stop};

/// The prompt decides how a completion ends, and comes back as the text or the
/// message.
fn complete(prompt: &[u8], _: Start) -> Result<Generated, Stop> {
    end(prompt)
}

fn end(prompt: &[u8]) -> Result<Generated, Stop> {
    // The model's own memory is not what these tests refuse.
    pause_refusal(true);
    let text = prompt.to_vec();
    let ended = match prompt.first() {
        Some(b'I') => Err(Stop::Invalid(text)),
        Some(b'G') => Err(Stop::Generation(Refusal {
            required_bytes: Some(7),
            ..Refusal::new(Code::QueueFull, text)
        })),
        _ => Ok(Generated {
            stop_sequence: text.clone(),
            text,
            recorded: true,
            ..Default::default()
        }),
    };
    pause_refusal(false);
    ended
}

struct Whole(Vec<u8>);

impl Run for Whole {
    fn run(&self, _: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        end(&self.0)
    }

    fn cancel(&self) {}
}

fn start(prompt: &[u8], _: Start) -> Result<Box<dyn Run>, Stop> {
    Ok(Box::new(Whole(prompt.to_vec())))
}

fn host() -> Host {
    host_with(text_fake::table(), start, complete, |_| {})
}

fn host_with(
    model: GufoTextModel,
    start: StartRun,
    complete: Complete,
    edit: impl FnOnce(&mut GufoApiHost),
) -> Host {
    let mut table = table(std::ptr::null_mut());
    table.text = text_fake::backend(model, Fake { start, complete });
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
        ("/completion", format!(r#"{{"prompt":"G{long}"}}"#), 429),
        ("/completion", r#"{"prompt":"y","seed":13}"#.to_string(), 400),
        ("/completion", format!(r#"{{"prompt":"y","model":"{long}"}}"#), 404),
        ("/completion", format!(r#"{{"prompt":"{long}"#), 400),
        ("/tokenize", format!(r#"{{"content":"{long}"}}"#), 200),
        ("/apply-template", long.clone(), 200),
        ("/apply-template", format!("I{long}"), 400),
        (count, format!("G{long}"), 429),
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

/// Answers with the token limit of the request.
fn limit(_: &[u8], start: Start) -> Result<Generated, Stop> {
    Err(Stop::Invalid(start.max_tokens.to_string().into_bytes()))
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
    let model = |table| host_with(table, start, limit, |_| {});
    let host = model(text_fake::table());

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
            r#""model_path":"/models/m","model_ftype":"Q5_K mixed","total_slots":2,"max_prompt_tokens":9,"#,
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

    let host = model(GufoTextModel { served: text_fake::no_record, ..text_fake::table() });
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
