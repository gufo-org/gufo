//! The media routes: jobs for audio, video and 3D objects, and image
//! upscaling.

use crate::app::Call;
use crate::form::{Checked, Refusal, concat, reject};
use crate::host::{Host, Raised};
use crate::json;
use crate::media_request::Request;
use crate::media_runner::{Capability, Created, Media};
use crate::memory;
use crate::reply::Answer;
use gufo_json::{Limits, Number, Numbers, Object, Value, dump, parse_value};
use gufo_media_service::{GufoMediaJobs, JobView, Record, Refusal as StoreRefusal, Status};
use std::borrow::Cow;
use std::fs::File;
use std::time::Duration;

const IMAGE_UPSCALE: &str = "/v1/images/upscale";
const DAY: u64 = 86_400;

/// The files a job publishes under these names.
const FILES: [&str; 2] = ["content", "score"];

/// A family of jobs. A job is only visible under its own path.
#[derive(Debug, PartialEq, Eq)]
pub struct Family {
    pub path: &'static str,
    pub kind: &'static str,
    pub object: &'static str,
    pub id_prefix: &'static str,
    pub capability: Capability,
}

pub const FAMILIES: [Family; 5] = [
    Family {
        path: "/v1/audio/music",
        kind: "music",
        object: "audio.music",
        id_prefix: "audio",
        capability: Capability::AudioGeneration,
    },
    Family {
        path: "/v1/audio/sound-effects",
        kind: "sound_effects",
        object: "audio.sound_effects",
        id_prefix: "audio",
        capability: Capability::AudioGeneration,
    },
    Family {
        path: "/v1/videos/upscale",
        kind: "video_upscale",
        object: "video.upscale",
        id_prefix: "video",
        capability: Capability::FramePostprocess,
    },
    Family {
        path: "/v1/videos/interpolate",
        kind: "video_interpolate",
        object: "video.interpolation",
        id_prefix: "video",
        capability: Capability::FramePostprocess,
    },
    Family {
        path: "/v1/3d/generations",
        kind: "object",
        object: "3d.generation",
        id_prefix: "object",
        capability: Capability::ObjectGeneration,
    },
];

/// The family of `path`, and what follows the family's own path and a slash:
/// `None` for the family's path itself, with or without that slash.
pub fn family(path: &str) -> Option<(&'static Family, Option<&str>)> {
    FAMILIES.iter().find_map(|family| {
        let rest = path.strip_prefix(family.path)?;
        let rest = if rest.is_empty() { rest } else { rest.strip_prefix('/')? };
        Some((family, Some(rest).filter(|rest| !rest.is_empty())))
    })
}

fn trim(mut text: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] | [rest @ .., b' ' | b'\t'] = text {
        text = rest;
    }
    text
}

/// `Prefer: wait` blocks until the job ends; `wait=N` for at most N seconds.
pub fn prefer_wait(prefer: &[u8]) -> Option<Duration> {
    let mut wait = None;
    for token in prefer.split(|byte| matches!(byte, b',' | b';')).map(trim) {
        if token.eq_ignore_ascii_case(b"wait") {
            wait = Some(Duration::from_secs(DAY));
        } else if let Some((name, value)) = token.split_at_checked(5)
            && name.eq_ignore_ascii_case(b"wait=")
            && !value.is_empty()
            && value.iter().all(u8::is_ascii_digit)
        {
            // Waits longer than a day are a day. A malformed value is
            // ignored, as RFC 7240 asks, and keeps any earlier wait.
            let seconds = value.iter().fold(0, |sum: u64, digit| {
                sum.saturating_mul(10).saturating_add(u64::from(digit - b'0'))
            });
            wait = Some(Duration::from_secs(seconds.min(DAY)));
        }
    }
    wait
}

/// `X-Gufo-Job-ID` chooses the hex digits of the job's ID, so a client that
/// holds its POST with `Prefer: wait` can read or cancel the job meanwhile.
pub fn job_suffix(header: &[u8]) -> Checked<&[u8]> {
    let hex = |byte: &u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
    if header.is_empty() || (header.len() == 24 && header.iter().all(hex)) {
        return Ok(header);
    }
    let message = b"X-Gufo-Job-ID must be 24 lowercase hex digits";
    reject(b"X-Gufo-Job-ID", &[message], "invalid_value")
}

/// A job's progress in percent; 100 only once it completed.
pub fn progress(is_completed: bool, completed: u64, total: u64) -> u64 {
    match total {
        _ if is_completed => 100,
        0 => 0,
        // Wraps on overflow, as in C++.
        _ => (completed.wrapping_mul(100) / total).min(99),
    }
}

fn number(value: f64) -> Value {
    Number::new(value).map_or(Value::Null, Value::Number)
}

/// Sets a member as `json::Value::operator[]` does: in place, or at the end.
fn set(object: &mut Object, key: &str, value: Value) -> Result<(), Raised> {
    if let Some(old) = object.get_mut(key) {
        *old = value;
        return Ok(());
    }
    object.push(key.to_owned(), value).map_err(|_| memory::no_memory())
}

/// A job at one moment.
struct Snapshot {
    id: Vec<u8>,
    model: Vec<u8>,
    created_at: i64,
    record: Record,
    /// The kind's own public fields, a JSON object.
    metadata: Vec<u8>,
}

impl Snapshot {
    fn of(job: &JobView<'_>) -> Result<Self, Raised> {
        Ok(Self {
            id: job.id().to_vec(),
            model: job.model().to_vec(),
            created_at: job.created_at(),
            record: job.record(),
            metadata: job.metadata().map_err(Raised)?,
        })
    }

    /// A job as it was queued, whatever the worker did with it since.
    fn queued(created: Created, model: &[u8]) -> Self {
        let Created { id, created_at, metadata } = created;
        Self { id, model: model.to_vec(), created_at, record: Record::queued(), metadata }
    }

    /// The kind's fields with those every job has, which win.
    fn fields(&self) -> Result<String, Raised> {
        let metadata = parse_value(&self.metadata, Limits::NONE).ok();
        let mut fields = metadata.and_then(Value::into_object).unwrap_or_default();
        let text = |bytes: &[u8]| Value::String(String::from_utf8_lossy(bytes).into_owned());
        #[allow(clippy::cast_precision_loss)] // As C++, which has no other number.
        let count = |value: u64| number(value as f64);
        let record = &self.record;
        let files = record.files.keys().map(|name| text(name)).collect();
        set(&mut fields, "phase", text(&record.phase))?;
        set(&mut fields, "completed", count(record.completed))?;
        set(&mut fields, "total", count(record.total))?;
        set(&mut fields, "files", Value::Array(files))?;
        dump(&Value::Object(fields), Numbers::Canonical).map_err(|_| memory::no_memory())
    }

    fn json(&self, family: &Family) -> Result<Vec<u8>, Raised> {
        let (record, fields) = (&self.record, self.fields()?);
        let time = |seconds: i64| if seconds > 0 { seconds.to_string() } else { "null".to_owned() };
        let progress = progress(record.status == Status::Completed, record.completed, record.total);
        json::object(|o| {
            o.key("id").string(&self.id);
            o.key("object").string(family.object.as_bytes());
            o.key("created_at").raw(self.created_at.to_string().as_bytes());
            o.key("status").string(record.status.name());
            o.key("model").string(&self.model);
            o.key("progress").raw(progress.to_string().as_bytes());
            o.key("completed_at").raw(time(record.completed_at).as_bytes());
            o.key("expires_at").raw(time(record.expires_at).as_bytes());
            if record.error_code.is_empty() {
                o.key("error").raw(b"null");
            } else {
                o.key("error").object(|e| {
                    e.key("code").string(&record.error_code);
                    e.key("message").string(&record.error_message);
                });
            }
            o.key("gufo").raw(fields.as_bytes());
        })
    }

    fn answer(&self, status: u16, family: &Family) -> Result<Answer, Raised> {
        let state = self.record.status.name();
        let details = [b"job=", &self.id[..], b" state=", state, b" model=", &self.model].concat();
        let headers = vec![content_type(b"application/json"), location(family, &self.id)];
        Ok(Answer { status, headers, details, ..Answer::ok(self.json(family)?) })
    }
}

fn content_type(value: &[u8]) -> (&'static str, Vec<u8>) {
    ("Content-Type", value.to_vec())
}

fn location(family: &Family, id: &[u8]) -> (&'static str, Vec<u8>) {
    ("Location", [family.path.as_bytes(), b"/", id].concat())
}

fn error(status: u16, message: &[u8], code: &'static str) -> Result<Answer, Raised> {
    Ok(Answer::service_error(status, message, code))
}

/// An error that names the offending field, if there is one.
fn refused(
    status: u16,
    param: &[u8],
    message: &[u8],
    code: Cow<'static, str>,
) -> Result<Answer, Raised> {
    let kind: &[u8] = if status < 500 { b"invalid_request_error" } else { b"server_error" };
    let body = json::object(|o| {
        o.key("error").object(|e| {
            e.key("message").string(message);
            e.key("type").string(kind);
            e.key("code").string(code.as_bytes());
            if param.is_empty() {
                e.key("param").raw(b"null");
            } else {
                e.key("param").string(param);
            }
        });
    })?;
    let headers = vec![content_type(b"application/json")];
    Ok(Answer { status, headers, error_code: Some(code), ..Answer::ok(body) })
}

/// A published file, opened now: it stays readable if the job is deleted or
/// expires during the download. On Windows `File` shares delete access, so
/// the job's files, and with them its ID, can be removed meanwhile.
fn file_answer(jobs: &GufoMediaJobs, id: &[u8], name: &str) -> Result<Answer, Raised> {
    let unavailable = || error(503, b"the job content is unavailable", "content_unavailable");
    let (path, media_type) = match jobs.file(id, name.as_bytes()) {
        Ok(file) => file,
        Err(StoreRefusal::NotReady) => {
            return error(409, b"the job has not completed", "job_not_ready");
        }
        Err(StoreRefusal::NotFound) => {
            let message = concat(&[b"the job has no ", name.as_bytes()])?;
            return error(404, &message, "content_not_found");
        }
        Err(_) => return unavailable(),
    };
    let Ok(file) = File::open(path) else { return unavailable() };
    let details = [b"job=", id, b" file=", name.as_bytes()].concat();
    let headers = vec![content_type(&media_type)];
    Ok(Answer { headers, file: Some(file), details, ..Answer::ok(Vec::new()) })
}

/// `GET` and `DELETE` of a job, and `GET` of its files.
fn find_job(
    jobs: &GufoMediaJobs,
    call: &Call<'_>,
    family: &Family,
    rest: &str,
) -> Result<Answer, Raised> {
    let (id, file) = rest.split_once('/').unwrap_or((rest, ""));
    let not_found = || error(404, b"job not found", "job_not_found");
    let job = jobs.get(id.as_bytes()).filter(|job| job.kind() == family.kind.as_bytes());
    let Some(job) = job else { return not_found() };
    if file.is_empty() {
        return match call.method {
            "GET" => Snapshot::of(&job)?.answer(200, family),
            "DELETE" => {
                let Some(deleted) = jobs.delete(id.as_bytes()) else { return not_found() };
                let body = json::object(|o| {
                    o.key("id").string(deleted.id());
                    o.key("object").strings([family.object.as_bytes(), b".deleted"].into_iter());
                    o.key("deleted").bool(true);
                })?;
                Ok(Answer { headers: vec![content_type(b"application/json")], ..Answer::ok(body) })
            }
            _ => error(405, b"use GET or DELETE", "method_not_allowed"),
        };
    }
    if !FILES.contains(&file) {
        return error(404, b"not found", "not_found");
    }
    if call.method != "GET" {
        return error(405, b"use GET", "method_not_allowed");
    }
    file_answer(jobs, job.id(), file)
}

/// Queues a job and, if the client prefers so, waits for its end.
fn create_job(request: &Request<'_>, family: &Family) -> Checked<Answer> {
    let (jobs, call) = (request.jobs, request.call);
    let created = request.create_job(family)?;
    let Some(wait) = prefer_wait(call.header("prefer")) else {
        return Ok(Snapshot::queued(created, &request.facts.model).answer(202, family)?);
    };
    let left = || call.cancel.cancelled.is_some_and(|ask| ask(call.cancel.context) != 0);
    let Some(job) = jobs.wait(&created.id, wait, left) else {
        return Ok(error(404, b"the job was deleted", "job_not_found")?);
    };
    let record = job.record();
    let mut answer = match record.status {
        Status::Queued | Status::InProgress => {
            return Ok(Snapshot::of(&job)?.answer(202, family)?);
        }
        Status::Cancelled => return Ok(error(409, b"the job was cancelled", "job_cancelled")?),
        Status::Failed => {
            // An input the job could only judge once decoded is still the
            // client's.
            let status = if record.error_code == b"invalid_input" { 400 } else { 500 };
            let code = String::from_utf8_lossy(&record.error_code).into_owned();
            refused(status, b"", &record.error_message, code.into())?
        }
        Status::Completed => {
            let mut answer = file_answer(jobs, job.id(), FILES[0])?;
            answer.headers.push(("Preference-Applied", b"wait".to_vec()));
            answer
        }
    };
    answer.headers.push(location(family, job.id()));
    Ok(answer)
}

fn dispatch(media: &Media<'_>, jobs: &GufoMediaJobs, call: &Call<'_>) -> Checked<Answer> {
    let found = family(call.path);
    let needed = match found {
        _ if call.path == IMAGE_UPSCALE => Capability::FramePostprocess,
        Some((family, _)) => family.capability,
        None => return Ok(error(404, b"not found", "not_found")?),
    };
    if media.capability != needed {
        return Ok(error(503, missing(needed), "media_service_unavailable")?);
    }
    if let Some((family, Some(rest))) = found {
        return Ok(find_job(jobs, call, family, rest)?);
    }
    if call.method != "POST" {
        return Ok(error(405, b"use POST", "method_not_allowed")?);
    }
    let request = Request { media, jobs, facts: &media.facts()?, call };
    match found {
        Some((family, _)) => create_job(&request, family),
        None => request.upscale_image(),
    }
}

/// Answers a media request. A lost device answers instead, before and after.
pub fn media(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    let lost = || Ok(Answer::device_lost(host.device_lost_message()));
    let Some(media) = host.media() else { return Err(Raised(Vec::new())) };
    if host.device_lost() {
        return lost();
    }
    let Some(jobs) = media.jobs() else {
        let message = b"media service is not ready";
        return Ok(Answer::error(503, message, "server_error", "media_service_unavailable"));
    };
    let answer = match dispatch(&media, jobs, call) {
        Ok(answer) => Ok(answer),
        Err(Refusal::Request { status, param, message, code }) => {
            refused(status, &param, &message, code)
        }
        Err(Refusal::Raised(raised)) => Err(raised),
    }
    .or_else(|Raised(message)| refused(500, b"", &message, "media_failed".into()))
    .or_else(|Raised(message)| error(500, &message, "media_failed"));
    if host.device_lost() { lost() } else { answer }
}

fn missing(capability: Capability) -> &'static [u8] {
    match capability {
        Capability::AudioGeneration => b"no audio_generation model is loaded here",
        Capability::FramePostprocess => b"no frame_postprocess model is loaded here",
        Capability::ObjectGeneration => b"no object_generation model is loaded here",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_names_a_family_and_a_job() {
        let kind = |path| family(path).map(|(family, rest)| (family.kind, rest));
        assert_eq!(kind("/v1/audio/music"), Some(("music", None)));
        assert_eq!(kind("/v1/audio/music/"), Some(("music", None)));
        assert_eq!(kind("/v1/audio/music/a/content"), Some(("music", Some("a/content"))));
        assert_eq!(kind("/v1/audio/music//"), Some(("music", Some("/"))));
        assert_eq!(kind("/v1/3d/generations/x"), Some(("object", Some("x"))));
        assert_eq!(kind("/v1/audio/musical"), None);
        assert_eq!(kind("/v1/images/upscale"), None);
    }

    #[test]
    fn prefer_names_a_wait() {
        for (prefer, seconds) in [
            ("", None),
            ("respond-async", None),
            ("wait", Some(DAY)),
            ("a, \tWAIT ;b", Some(DAY)),
            ("wait=5", Some(5)),
            ("Wait=0", Some(0)),
            ("wait=0000000000007", Some(7)),
            ("wait=86401", Some(DAY)),
            ("wait=99999999999999999999999", Some(DAY)),
            ("wait=", None),
            ("wait=-1", None),
            ("wait = 5", None),
            ("wait=3, wait=x", Some(3)),
            ("wait=3; wait=4", Some(4)),
        ] {
            assert_eq!(
                prefer_wait(prefer.as_bytes()).map(|wait| wait.as_secs()),
                seconds,
                "{prefer}"
            );
        }
    }

    #[test]
    fn a_job_id_is_24_hex_digits() {
        assert!(job_suffix(b"").unwrap().is_empty());
        assert_eq!(job_suffix(b"0123456789abcdef01234567").unwrap().len(), 24);
        for bad in
            ["0123456789abcdef0123456", "0123456789ABCDEF01234567", "0123456789abcdef0123456g"]
        {
            assert!(job_suffix(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn progress_is_100_only_for_a_completed_job() {
        assert_eq!(progress(true, 0, 0), 100);
        assert_eq!(progress(false, 5, 0), 0);
        assert_eq!(progress(false, 1, 3), 33);
        assert_eq!(progress(false, 3, 3), 99);
    }
}
