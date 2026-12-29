//! A job's status as the API reports it, and its persisted form: `job.json`
//! in the job directory, schema `gufo.video-job.v2` (v1 without keyframe
//! provenance is still read).

use crate::host::HostFailed;
use gufo_json::{Limits, Number, Numbers, Object, Value, access, dump, parse_value};
use std::collections::TryReserveError;

pub const SCHEMA: &str = "gufo.video-job.v2";
const LEGACY_SCHEMA: &str = "gufo.video-job.v1";
pub const FIRST_FRAME_FILE: &str = "first_frame.img";
pub const LAST_FRAME_FILE: &str = "last_frame.img";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub id: String,
    pub status: Status,
    pub progress: i32,
    pub created_at: i64,
    pub completed_at: i64,
    pub expires_at: i64,
    pub model: String,
    pub size: String,
    pub seconds: String,
    pub output_format: String,
    pub error_code: String,
    pub error_message: String,
    /// SHA-256 of the staged keyframe bytes; empty when there is none.
    pub first_frame_sha256: String,
    pub last_frame_sha256: String,
    /// The same for the references, in order. A job has keyframes or
    /// references, never both.
    pub reference_sha256: Vec<String>,
}

/// The name of the staged reference at `index`.
pub fn reference_file(index: usize) -> String {
    format!("reference_{}.media", index + 1)
}

fn string(text: &str) -> Value {
    Value::String(text.to_owned())
}

fn integer(value: i64) -> Value {
    // As the C++ value stored it: a double.
    Number::new(value as f64).map_or(Value::Null, Value::Number)
}

fn object(members: Vec<(&str, Value)>) -> Result<Value, TryReserveError> {
    let mut object = Object::new();
    for (key, value) in members {
        object.push(key.to_owned(), value)?;
    }
    Ok(Value::Object(object))
}

impl Snapshot {
    /// The provenance member of the job's uploads: `keyframes` or
    /// `references`, when it has some.
    fn uploads(&self) -> Result<Option<(&'static str, Value)>, TryReserveError> {
        if !self.reference_sha256.is_empty() {
            let mut references = Vec::new();
            references.try_reserve_exact(self.reference_sha256.len())?;
            for (index, sha256) in self.reference_sha256.iter().enumerate() {
                let file = string(&reference_file(index));
                references.push(object(vec![("file", file), ("sha256", string(sha256))])?);
            }
            return Ok(Some(("references", Value::Array(references))));
        }
        let mut frames = Vec::new();
        for (key, file, sha256) in [
            ("first_frame", FIRST_FRAME_FILE, &self.first_frame_sha256),
            ("last_frame", LAST_FRAME_FILE, &self.last_frame_sha256),
        ] {
            if !sha256.is_empty() {
                frames
                    .push((key, object(vec![("file", string(file)), ("sha256", string(sha256))])?));
            }
        }
        if frames.is_empty() {
            return Ok(None);
        }
        object(frames).map(|frames| Some(("keyframes", frames)))
    }

    /// The provider's `parameters.json` report with the provenance of the
    /// job's uploads added as its last member, `keyframes` or `references`, in
    /// `job.json`'s shape. The member is spliced in before the closing brace,
    /// so the provider's bytes stay as written. A job without them, or a report
    /// that is not a JSON object, keeps the report unchanged. A provider
    /// member of that name gives way to the job's; the report is then
    /// rewritten, keeping its numbers as written.
    pub fn parameters_report(&self, report: Vec<u8>) -> Result<Vec<u8>, TryReserveError> {
        let Some((name, uploads)) = self.uploads()? else {
            return Ok(report);
        };
        let Ok(Value::Object(mut members)) = parse_value(&report, Limits::NONE) else {
            return Ok(report);
        };
        // The parser rejects duplicate keys: one removal takes the member.
        if members.remove(name).is_some() {
            members.push(name.to_owned(), uploads)?;
            let mut text = dump(&Value::Object(members), Numbers::AsParsed)?.into_bytes();
            text.try_reserve(1)?;
            text.push(b'\n');
            return Ok(text);
        }
        // A parsed object's last byte other than whitespace is its brace.
        let Some(brace) = report.iter().rposition(|&byte| byte == b'}') else {
            return Ok(report);
        };
        let body = report[..brace].trim_ascii_end();
        let separator: &[u8] = if members.is_empty() { b"\n" } else { b",\n" };
        let member = dump(&uploads, Numbers::Canonical)?;
        let mut text = Vec::new();
        text.try_reserve(report.len() + member.len() + name.len() + 12)?;
        text.extend_from_slice(body);
        text.extend_from_slice(separator);
        text.extend_from_slice(b"  \"");
        text.extend_from_slice(name.as_bytes());
        text.extend_from_slice(b"\": ");
        text.extend_from_slice(member.as_bytes());
        text.push(b'\n');
        text.extend_from_slice(&report[brace..]);
        Ok(text)
    }

    /// `job.json`: one line of JSON.
    pub fn to_json(&self) -> Result<String, TryReserveError> {
        let error = if self.error_code.is_empty() {
            Value::Null
        } else {
            object(vec![
                ("code", string(&self.error_code)),
                ("message", string(&self.error_message)),
            ])?
        };
        let mut members = vec![
            ("schema", string(SCHEMA)),
            ("id", string(&self.id)),
            ("status", string(self.status.name())),
            ("progress", integer(i64::from(self.progress))),
            ("created_at", integer(self.created_at)),
            ("completed_at", integer(self.completed_at)),
            ("expires_at", integer(self.expires_at)),
            ("model", string(&self.model)),
            ("size", string(&self.size)),
            ("seconds", string(&self.seconds)),
            ("output_format", string(&self.output_format)),
            ("error", error),
        ];
        members.extend(self.uploads()?);
        let mut text = dump(&object(members)?, Numbers::Canonical)?;
        text.try_reserve(1)?;
        text.push('\n');
        Ok(text)
    }
}

/// `member_double(key, -1)`: the member's number, or -1.
fn member_number(value: &Value, key: &str) -> f64 {
    value.get(key).and_then(access::number).unwrap_or(-1.0)
}

/// Whether `value` is a whole number no larger than `i64::MAX`.
fn whole(value: f64) -> bool {
    value.is_finite() && value.floor() == value && value <= i64::MAX as f64
}

/// The completed job `text` (a `job.json` in directory `directory_id`)
/// describes, or `None` when the directory is to be removed: unreadable,
/// another schema or job, an unknown model, duration or output, inconsistent
/// times, expired at `now`, or not completed. `known_duration` asks the
/// provider about the duration; its failure fails the call.
pub fn recover(
    text: &[u8],
    directory_id: &str,
    now: i64,
    known_duration: impl Fn(&str) -> Result<bool, HostFailed>,
) -> Result<Option<Snapshot>, HostFailed> {
    if text.is_empty() {
        return Ok(None);
    }
    let Ok(value) = gufo_json::parse_value(text, gufo_json::Limits::NONE) else {
        return Ok(None);
    };
    let text_of = |key: &str| access::member_str(&value, key).to_owned();
    let mut snapshot = Snapshot {
        id: text_of("id"),
        model: text_of("model"),
        size: text_of("size"),
        seconds: text_of("seconds"),
        output_format: text_of("output_format"),
        ..Snapshot::default()
    };
    let progress = member_number(&value, "progress");
    let created_at = member_number(&value, "created_at");
    let completed_at = member_number(&value, "completed_at");
    let expires_at = member_number(&value, "expires_at");
    let valid_numbers = whole(progress)
        && progress == 100.0
        && whole(created_at)
        && created_at > 0.0
        && whole(completed_at)
        && completed_at >= created_at
        && whole(expires_at)
        && expires_at > completed_at;
    // In the C++ order: the provider is asked only about a job that names
    // itself and a known model.
    let schema = access::member_str(&value, "schema");
    if !matches!(schema, SCHEMA | LEGACY_SCHEMA)
        || !crate::model::is_video_id(snapshot.id.as_bytes())
        || snapshot.id != directory_id
        || !crate::model::is_h3_model(&snapshot.model)
        || !known_duration(&snapshot.seconds)?
        || !crate::model::is_released_output(&snapshot.output_format, &snapshot.size)
        || !valid_numbers
        || expires_at <= now as f64
        || access::member_str(&value, "status") != "completed"
    {
        return Ok(None);
    }
    snapshot.status = Status::Completed;
    snapshot.progress = progress as i32;
    snapshot.created_at = created_at as i64;
    snapshot.completed_at = completed_at as i64;
    snapshot.expires_at = expires_at as i64;
    // v2 keyframe provenance; v1 has none.
    if let Some(keyframes) = value.get("keyframes").filter(|value| value.as_object().is_some()) {
        let sha256 = |key: &str| {
            keyframes
                .get(key)
                .filter(|frame| frame.as_object().is_some())
                .map(|frame| access::member_str(frame, "sha256").to_owned())
                .unwrap_or_default()
        };
        snapshot.first_frame_sha256 = sha256("first_frame");
        snapshot.last_frame_sha256 = sha256("last_frame");
    }
    if let Some(references) = value.get("references").and_then(Value::as_array) {
        let sha256 = |file: &Value| access::member_str(file, "sha256").to_owned();
        snapshot.reference_sha256 = references.iter().map(sha256).collect();
    }
    Ok(Some(snapshot))
}
