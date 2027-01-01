//! `/v1/systemone`. A decision runner takes the parsed request, so C++ parses
//! the body.

use crate::app::Call;
use crate::ffi::{
    GUFO_API_AUDIO, GUFO_API_DECIDE_ANSWERED, GUFO_API_DECIDE_CANCELLED, GUFO_API_DECIDE_FAILED,
    GUFO_API_DECIDE_INPUT_TOO_LONG, GUFO_API_DECIDE_INVALID_REQUEST, GUFO_API_IMAGE, GUFO_API_TEXT,
    GufoApiCancel, GufoApiDecision, GufoApiDecisionRunner,
};
use crate::host::{Host, Raised, ask, bytes, view, visit_bytes};
use crate::memory::copy;
use crate::reply::Answer;
use gufo_decision::{Outcome, Reply, RequestHandle, Service};
use gufo_http_server::GufoHttpSliceView;
use gufo_serve_host::ServedNames;
use std::ffi::{c_int, c_void};
use std::time::Instant;

/// The decision model of the server.
#[derive(Clone, Copy)]
pub struct Decider<'a> {
    runner: &'a GufoApiDecisionRunner,
    service: &'a Service,
}

/// A parsed request, freed on drop.
struct Parsed<'a> {
    runner: &'a GufoApiDecisionRunner,
    handle: *mut GufoApiDecision,
}

#[allow(unsafe_code)]
impl Drop for Parsed<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.runner.free {
            // SAFETY: `handle` came from `parse` and is freed once.
            unsafe { free(self.handle) };
        }
    }
}

#[allow(unsafe_code)]
impl Parsed<'_> {
    /// Whether `service` serves the model the request asks for.
    fn is_served_by(&self, service: &Service) -> bool {
        let mut name = view(b"");
        // SAFETY: `handle` is live, and so is the name behind the view.
        match self.runner.model.map(|model| unsafe { model(self.handle, &raw mut name) }) {
            Some(1) => service.names().serves(bytes(&name)),
            Some(0) => true,
            _ => false,
        }
    }
}

// SAFETY (every call below): `new` requires a valid table.
#[allow(unsafe_code)]
impl<'a> Decider<'a> {
    /// `None` without a service.
    ///
    /// # Safety
    /// The table's pointers and callbacks must be valid for `'a`.
    pub unsafe fn new(runner: &'a GufoApiDecisionRunner) -> Option<Self> {
        // SAFETY: the caller guarantees the service.
        let service = unsafe { runner.service.as_ref() }?.service();
        Some(Self { runner, service })
    }

    pub fn names(self) -> &'a ServedNames {
        self.service.names()
    }

    /// The `GUFO_API_*` bits of what requests may hold.
    pub fn modalities(self) -> u32 {
        let media = [(self.runner.images, GUFO_API_IMAGE), (self.runner.audio, GUFO_API_AUDIO)];
        media.iter().filter(|(taken, _)| *taken).fold(GUFO_API_TEXT, |all, (_, bit)| all | bit)
    }

    fn parse(self, body: &[u8]) -> Result<Parsed<'a>, Raised> {
        let mut handle = std::ptr::null_mut();
        let parsed = ask(&mut (), |error, out| {
            // SAFETY: see the impl; the body outlives the call.
            self.runner
                .parse
                .map_or(0, |parse| unsafe { parse(view(body), &raw mut handle, error, out) })
        })?;
        if parsed && !handle.is_null() {
            return Ok(Parsed { runner: self.runner, handle });
        }
        Err(Raised(b"no decision parser".to_vec()))
    }

    /// As `decide`, for a runner that takes several requests in one call: with
    /// those that wait when the runner is free.
    fn decide_batched(
        self,
        request: &Parsed<'_>,
        model: &[u8],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<Reply>, Raised> {
        let handle = RequestHandle(request.handle.cast_const().cast());
        let run = |handles: &[RequestHandle], mut answer: BatchAnswer<'_>| {
            let requests: Vec<*const GufoApiDecision> =
                handles.iter().map(|handle| handle.0.cast()).collect();
            self.runner.decide_batch.map_or(requests.len(), |decide| {
                // SAFETY: see the impl; the queue keeps every request until
                // its answer, and `answer` outlives the call.
                unsafe {
                    decide(
                        self.runner.context,
                        requests.as_ptr(),
                        requests.len(),
                        view(model),
                        Some(answer_one),
                        (&raw mut answer).cast(),
                    )
                }
            })
        };
        match self.service.batches().run(self.runner.max_batch, handle, cancelled, run) {
            Outcome::Answered(reply) => Ok(Some(reply)),
            Outcome::Cancelled => Ok(None),
            Outcome::Lost => Err(Raised(b"the decision batch gave no answer".to_vec())),
        }
    }

    /// Answers `request` as `model` once no other runs: the outcome and its
    /// text, or `None` when it is `cancel`led by then. An answer sets
    /// `milliseconds` to the time the model took.
    fn decide(
        self,
        request: &Parsed<'_>,
        model: &[u8],
        cancel: GufoApiCancel,
        milliseconds: Option<&mut f64>,
    ) -> Result<Option<(i32, Vec<u8>)>, Raised> {
        let milliseconds = milliseconds.map_or(std::ptr::null_mut(), std::ptr::from_mut);
        let mut text = Ok(Vec::new());
        let mut outcome = 0;
        let mut visitor = |part: &GufoHttpSliceView| text = copy(bytes(part));
        let sink = visit_bytes(&visitor);
        let Some(called) = self.service.run_unless(
            || cancel.is_cancelled(),
            || {
                ask(&mut visitor, |error, out| {
                    // SAFETY: see the impl; `request` and `milliseconds` are live.
                    outcome = self.runner.decide.map_or(0, |decide| unsafe {
                        let context = self.runner.context;
                        decide(
                            context,
                            request.handle,
                            view(model),
                            cancel,
                            milliseconds,
                            sink,
                            error,
                            out,
                        )
                    });
                    outcome.min(1)
                })
            },
        ) else {
            return Ok(None);
        };
        called?;
        Ok(Some((outcome, text?)))
    }
}

/// Passes the answers of a batch on to the closure behind `answered`.
#[allow(unsafe_code)]
unsafe extern "C" fn answer_one(
    answered: *mut c_void,
    index: usize,
    outcome: c_int,
    text: *const u8,
    len: usize,
) {
    gufo_ffi::guard((), || {
        // SAFETY: `decide_batched` passes this function with a `BatchAnswer`
        // that outlives the call, and the text is valid for this call.
        let (answer, text) =
            unsafe { (&mut *answered.cast::<BatchAnswer<'_>>(), gufo_ffi::input(text, len)) };
        let reply = copy(text.unwrap_or_default())
            .map_or_else(|Raised(text)| (GUFO_API_DECIDE_FAILED, text), |text| (outcome, text));
        answer(index, reply);
    });
}

type BatchAnswer<'a> = &'a mut dyn FnMut(usize, Reply);

/// Why `gufo decide` has no answer.
pub struct DecideError {
    pub message: Vec<u8>,
    /// The model refused the request, rather than failed.
    pub invalid_request: bool,
}

/// What `gufo decide` gets for one request.
pub struct Decided {
    pub result: Result<Vec<u8>, DecideError>,
    /// How long the parsing and the model took; `None` without an answer.
    pub milliseconds: Option<f64>,
}

/// Answers `body` outside a server, for `gufo decide`.
///
/// # Safety
/// The callbacks of `runner` must be valid.
#[allow(unsafe_code)]
pub unsafe fn decide_body(
    runner: &GufoApiDecisionRunner,
    service: &Service,
    body: &[u8],
) -> Decided {
    let decider = Decider { runner, service };
    let begin = Instant::now();
    let mut milliseconds = f64::NAN;
    let outcome = decider.parse(body).and_then(|request| {
        let parsed = begin.elapsed().as_secs_f64() * 1e3;
        let no_cancel = GufoApiCancel {
            cancelled: None,
            context: std::ptr::null(),
            retain: None,
            release: None,
        };
        let answer = decider.decide(&request, b"", no_cancel, Some(&mut milliseconds));
        milliseconds += parsed;
        answer
    });
    let (outcome, text) = match outcome {
        Ok(answer) => answer.unwrap_or_default(),
        Err(Raised(text)) => (0, text),
    };
    let result = match outcome {
        GUFO_API_DECIDE_ANSWERED => Ok(text),
        _ => Err(DecideError {
            message: text,
            invalid_request: outcome == GUFO_API_DECIDE_INVALID_REQUEST
                || outcome == GUFO_API_DECIDE_INPUT_TOO_LONG,
        }),
    };
    Decided { result, milliseconds: Some(milliseconds).filter(|time| !time.is_nan()) }
}

pub fn decide(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    let client = "invalid_request_error";
    if call.method != "POST" {
        return Ok(Answer::error(405, b"use POST", client, "method_not_allowed"));
    }
    let Some(decider) = host.decisions() else {
        return Ok(Answer::error(
            503,
            b"decision service is not configured",
            "server_error",
            "decision_service_unavailable",
        ));
    };
    let request = match decider.parse(call.body) {
        Ok(request) => request,
        Err(Raised(text)) => return Answer::error_from(400, &text, client, "invalid_json"),
    };
    if !request.is_served_by(decider.service) {
        return Ok(Answer::error(404, b"unknown decision model", client, "model_not_found"));
    }
    let model = &decider.service.names().primary;
    let cancelled = || call.cancel.is_cancelled();
    let answer = if decider.runner.max_batch > 1 {
        decider.decide_batched(&request, model, cancelled)?
    } else {
        decider.decide(&request, model, call.cancel, None)?
    };
    let Some((outcome, text)) = answer else {
        return Ok(Answer::error(499, b"decision request cancelled", client, "cancelled"));
    };
    match outcome {
        GUFO_API_DECIDE_ANSWERED => Ok(Answer::ok(text)),
        GUFO_API_DECIDE_INPUT_TOO_LONG => {
            Answer::error_from(400, &text, client, "context_length_exceeded")
        }
        // While the client is still there, the runner failed.
        GUFO_API_DECIDE_CANCELLED if call.cancel.is_cancelled() => {
            Ok(Answer::error(499, b"decision request cancelled", client, "cancelled"))
        }
        GUFO_API_DECIDE_INVALID_REQUEST => {
            Answer::error_from(400, &text, client, "invalid_request")
        }
        _ => Answer::error_from(500, &text, "server_error", "decision_failed"),
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::app::{Call, routes};
    use crate::ffi::GUFO_API_DECIDE_FAILED;
    use crate::host::Host;
    use gufo_decision::GufoDecisionService;
    use gufo_http_server::GufoHttpBytesSink;
    use http::HeaderMap;
    use std::ffi::{c_int, c_void};

    unsafe extern "C" fn stub_parse(
        _body: GufoHttpSliceView,
        request: *mut *mut GufoApiDecision,
        _error: GufoHttpBytesSink,
        _out: *mut c_void,
    ) -> c_int {
        // SAFETY: `request` is a valid non-null out-pointer provided by `Decider::parse`.
        unsafe { *request = std::ptr::dangling_mut::<GufoApiDecision>() };
        1
    }

    unsafe extern "C" fn stub_free(_request: *mut GufoApiDecision) {}

    unsafe extern "C" fn stub_model(
        _request: *const GufoApiDecision,
        _name: *mut GufoHttpSliceView,
    ) -> c_int {
        0
    }

    unsafe extern "C" fn stub_decide(
        context: *mut c_void,
        _request: *const GufoApiDecision,
        _model: GufoHttpSliceView,
        _cancel: GufoApiCancel,
        _milliseconds: *mut f64,
        reply: GufoHttpBytesSink,
        _error: GufoHttpBytesSink,
        out: *mut c_void,
    ) -> c_int {
        let code = context as usize as c_int;
        let msg: &[u8] = match code {
            GUFO_API_DECIDE_ANSWERED => br#"{"ok":true}"#,
            GUFO_API_DECIDE_INPUT_TOO_LONG => b"input too long",
            GUFO_API_DECIDE_CANCELLED => b"cancelled",
            GUFO_API_DECIDE_INVALID_REQUEST => b"bad req",
            _ => b"boom",
        };
        if let Some(sink) = reply {
            sink(out, msg.as_ptr(), msg.len());
        }
        code
    }

    fn run_route(path: &str, outcome: c_int) -> Answer {
        let service = GufoDecisionService::from(gufo_decision::Service::new(
            ServedNames::new([b"mica".to_vec()]),
            Vec::new(),
        ));
        let mut table = crate::tests::table(std::ptr::null_mut());
        table.decisions = GufoApiDecisionRunner {
            service: &raw const service,
            context: outcome as usize as *mut c_void,
            images: false,
            audio: false,
            parse: Some(stub_parse),
            free: Some(stub_free),
            model: Some(stub_model),
            decide: Some(stub_decide),
            max_batch: 1,
            decide_batch: None,
        };
        // SAFETY: `table` and `service` outlive `host` within this test helper.
        let host = unsafe { Host::new(&table) }.unwrap();
        let headers = HeaderMap::new();
        let call = Call {
            id: "r1",
            method: "POST",
            path,
            query: "",
            client: "c",
            headers: &headers,
            body: b"{}",
            cancel: GufoApiCancel {
                cancelled: None,
                context: std::ptr::null(),
                retain: None,
                release: None,
            },
        };
        decide(&host, &call).unwrap()
    }

    #[test]
    fn maps_runner_outcomes_on_systemone_route() {
        let service = GufoDecisionService::from(gufo_decision::Service::new(
            ServedNames::new([b"mica".to_vec()]),
            Vec::new(),
        ));
        let mut table = crate::tests::table(std::ptr::null_mut());
        table.decisions.service = &raw const service;
        // SAFETY: `table` and `service` outlive `host` within this test.
        let host = unsafe { Host::new(&table) }.unwrap();
        let found = routes(&host).into_iter().any(|(paths, _, _)| paths == ["/v1/systemone"]);
        assert!(found, "/v1/systemone route missing");

        let ok = run_route("/v1/systemone", GUFO_API_DECIDE_ANSWERED);
        assert_eq!(ok.status, 200);
        assert_eq!(ok.body, br#"{"ok":true}"#);

        let too_long = run_route("/v1/systemone", GUFO_API_DECIDE_INPUT_TOO_LONG);
        assert_eq!(too_long.status, 400);
        let body = String::from_utf8(too_long.body).unwrap();
        assert!(body.contains("invalid_request_error"), "{body}");
        assert!(body.contains("context_length_exceeded"), "{body}");

        // The client of this call never leaves.
        let cancelled = run_route("/v1/systemone", GUFO_API_DECIDE_CANCELLED);
        assert_eq!(cancelled.status, 500);
        assert_eq!(cancelled.error_code.as_deref(), Some("decision_failed"));

        let bad = run_route("/v1/systemone", GUFO_API_DECIDE_INVALID_REQUEST);
        assert_eq!(bad.status, 400);

        let fail = run_route("/v1/systemone", GUFO_API_DECIDE_FAILED);
        assert_eq!(fail.status, 500);
    }

    #[test]
    fn decide_body_marks_input_too_long_as_invalid_request() {
        let run_cli = |outcome: c_int| {
            let service =
                gufo_decision::Service::new(ServedNames::new([b"mica".to_vec()]), Vec::new());
            let runner = GufoApiDecisionRunner {
                service: std::ptr::null(),
                context: outcome as usize as *mut c_void,
                images: false,
                audio: false,
                parse: Some(stub_parse),
                free: Some(stub_free),
                model: Some(stub_model),
                decide: Some(stub_decide),
                max_batch: 1,
                decide_batch: None,
            };
            // SAFETY: `runner` and `service` are valid for the duration of `decide_body`.
            unsafe { decide_body(&runner, &service, b"{}") }
        };

        let ok = run_cli(GUFO_API_DECIDE_ANSWERED);
        assert_eq!(ok.result.as_deref().ok(), Some(br#"{"ok":true}"#.as_slice()));

        let too_long = run_cli(GUFO_API_DECIDE_INPUT_TOO_LONG).result.unwrap_err();
        assert!(too_long.invalid_request);
        assert_eq!(too_long.message, b"input too long");

        let invalid = run_cli(GUFO_API_DECIDE_INVALID_REQUEST).result.unwrap_err();
        assert!(invalid.invalid_request);
        assert_eq!(invalid.message, b"bad req");

        let cancelled = run_cli(GUFO_API_DECIDE_CANCELLED).result.unwrap_err();
        assert!(!cancelled.invalid_request);

        let failed = run_cli(GUFO_API_DECIDE_FAILED).result.unwrap_err();
        assert!(!failed.invalid_request);
    }
}
