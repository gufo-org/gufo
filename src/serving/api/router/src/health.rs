//! `/health` and `/ready` with their aliases, and `/metrics`.
//!
//! `/healthz` and `/readyz` let Kubernetes-style probes work unmodified. `/`
//! answers like `/health`, so llama-swap's Load button and startup preload,
//! which request the upstream root, report success once the loading gate has
//! released (#957).

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json::{self, Json};
use crate::reply::Answer;

/// A server that runs jobs reports them: a job runs after its POST has
/// answered, with no request open, so a proxy that starts and stops servers on
/// demand (llama-swap) otherwise reads a busy server as idle and stops it
/// mid-job (#2291).
#[allow(clippy::cast_precision_loss)]
fn job_counts(host: &Host, body: &mut Json) {
    let jobs = host.jobs();
    if jobs.counted {
        body.key("jobs_queued").number(jobs.queued as f64);
        body.key("jobs_running").number(jobs.running as f64);
    }
}

/// The health answer, for the route and for a poll that found no connection
/// free, so a poller cannot read a busy server as a dead one.
pub fn answer(host: &Host) -> Answer {
    if host.device_lost() {
        return Answer::device_lost(host.device_lost_message());
    }
    // A few counts: without memory for them, the status alone answers a poll.
    Answer::ok(
        json::object(|body| {
            body.key("status").string(b"ok");
            job_counts(host, body);
        })
        .unwrap_or_default(),
    )
}

pub fn health(host: &Host, _request: &Call<'_>) -> Result<Answer, Raised> {
    Ok(answer(host))
}

pub fn ready(host: &Host, _request: &Call<'_>) -> Result<Answer, Raised> {
    if host.device_lost() {
        return Ok(Answer::device_lost(host.device_lost_message()));
    }
    let Some(model) = host.ready()? else {
        return Ok(Answer::error(503, b"model service is not ready", "server_error", "not_ready"));
    };
    Ok(Answer::ok(json::object(|body| {
        body.key("status").string(b"ready");
        body.key("model").string(&model);
        job_counts(host, body);
    })?))
}

pub fn metrics(host: &Host, _request: &Call<'_>) -> Result<Answer, Raised> {
    let mut answer = Answer::ok(host.metrics()?);
    answer.headers.push(("Content-Type", b"text/plain; version=0.0.4".to_vec()));
    Ok(answer)
}
