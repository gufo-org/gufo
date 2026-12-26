//! What processes tell each other: one JSON object per line. Unknown fields
//! and unknown types are ignored, and a later version only adds to them.
//!
//! - `status`, process to host: everything about the process, each time.
//! - `members`, host to process: everybody's last status, each time.
//! - `alive`, both ways, when there was nothing else to say.

use gufo_json::{Limits, Number, Numbers, Object, Value, dump, parse_value};
use std::collections::BTreeMap;

/// The longest line a process may send.
pub(crate) const STATUS_BYTES: usize = 4096;
/// The longest list: the open connections, and as many processes that a new
/// host still waits for.
pub(crate) const LIST_BYTES: usize = 1 << 20;
pub(crate) const MAX_CONNECTIONS: usize = 64;
const TEXT_CHARS: usize = 128;

pub(crate) const ALIVE: &str = "{\"type\":\"alive\"}\n";

/// What a process says about itself. Texts of other processes are cleaned, so
/// that they fit a log line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Status {
    pub id: String,
    /// Only information: it means nothing in another container.
    pub pid: u64,
    pub version: String,
    pub kind: String,
    pub model: String,
    /// `loading`, `ready` or `stopping`; a later version may add others.
    pub state: String,
    /// GPU and NPU memory the kernel counts for the process. The message has only
    /// the GPU part under this name, see [`Status::json`].
    pub held_bytes: u64,
    /// The part of it on the NPU. 0 from a version that does not tell it.
    pub npu_bytes: u64,
    /// What it will probably take on top; an estimate while it loads.
    pub expected_bytes: u64,
    /// What its model announced to hold once it is ready; 0 when it did not.
    pub need_bytes: u64,
    /// The part of the need that is managed memory; while it loads, what it has
    /// taken if that is more. `held_bytes` never shows it. 0 when there is none.
    pub managed_bytes: u64,
    /// The part of the need on the NPU. 0 from a version that does not tell it.
    pub need_npu_bytes: u64,
    /// The largest error of that number measured in this setup; none when it was
    /// never measured.
    pub need_error_bytes: Option<u64>,
    /// The peak of a default request beside `need_bytes`, for a model that
    /// loads on demand. 0 for every other and from a version that does not tell
    /// it.
    pub later_bytes: u64,
    /// The most its caches give back when the machine runs short of memory.
    /// `None` from a version that does not tell it, which is not 0.
    pub releasable_bytes: Option<u64>,
}

/// A process on the bus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peer {
    pub status: Status,
    /// False while its connection is open but silent. It still holds its
    /// memory then, but should not be expected to take more.
    pub responding: bool,
    /// The status as the process wrote it, with fields this version does not
    /// know.
    pub(crate) raw: String,
}

pub(crate) type Peers = BTreeMap<String, Peer>;

/// Everybody on the bus by ID, as the host tells it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct List {
    pub host: String,
    pub peers: Peers,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Message {
    Status(Peer),
    Members(List),
    Other,
}

/// A line that is no message: the sender is not a process to talk to.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Malformed;

fn clean(value: Option<&Value>) -> String {
    // The ranges are invisible, or turn the direction of the text around.
    let unfit = |c: char| {
        c.is_control()
            || c.is_whitespace()
            || matches!(c, '\u{61c}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}')
            || matches!(c, '\u{2060}'..='\u{206f}' | '\u{feff}')
    };
    let text = value.and_then(Value::as_str).unwrap_or_default();
    text.chars().take(TEXT_CHARS).map(|c| if unfit(c) { '_' } else { c }).collect()
}

/// A whole number, or 0 for anything else.
fn count(value: Option<&Value>) -> u64 {
    let number = value.and_then(Value::as_number).map_or(0.0, Number::value);
    // The cast saturates.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = number as u64;
    count
}

fn number(value: u64) -> Value {
    #[allow(clippy::cast_precision_loss)]
    Number::new(value as f64).map_or(Value::Null, Value::Number)
}

fn object(members: Vec<(&str, Value)>) -> Value {
    let mut object = Object::new();
    for (key, value) in members {
        // Without memory the member is missing, as from an older version.
        let _ = object.push(key.to_owned(), value);
    }
    Value::Object(object)
}

fn text(value: &str) -> Value {
    Value::String(value.to_owned())
}

impl Status {
    /// Its model still takes memory: it loads, or does so for a request.
    pub(crate) fn takes_more(&self) -> bool {
        self.state == "loading" || (self.state == "ready" && self.later_bytes != 0)
    }

    /// Its model told its need. One that loads on demand may need nothing yet.
    pub(crate) fn has_need(&self) -> bool {
        self.need_bytes != 0 || self.later_bytes != 0
    }

    /// The message, without the end of its line. A version that does not know NPU
    /// memory compares `held_bytes` with the GPU memory of the machine, and
    /// could warn of a shortage that is none if NPU memory were in it. So there it
    /// is GPU memory only, and what the model needs on the NPU is in
    /// `managed_bytes`, which such a version counts as taken beside the GPU.
    /// [`Status::read`] puts both back.
    pub(crate) fn json(&self) -> String {
        let value = object(vec![
            ("type", text("status")),
            ("protocol", number(1)),
            ("id", text(&self.id)),
            ("pid", number(self.pid)),
            ("version", text(&self.version)),
            ("kind", text(&self.kind)),
            ("model", text(&self.model)),
            ("state", text(&self.state)),
            ("held_bytes", number(self.held_bytes.saturating_sub(self.npu_bytes))),
            ("npu_bytes", number(self.npu_bytes)),
            ("expected_bytes", number(self.expected_bytes)),
            ("need_bytes", number(self.need_bytes)),
            ("managed_bytes", number(self.managed_bytes.saturating_add(self.need_npu_bytes))),
            ("need_npu_bytes", number(self.need_npu_bytes)),
            ("need_error_bytes", self.need_error_bytes.map_or(Value::Null, number)),
            ("later_bytes", number(self.later_bytes)),
            ("releasable_bytes", self.releasable_bytes.map_or(Value::Null, number)),
        ]);
        dump(&value, Numbers::Canonical).unwrap_or_default()
    }

    fn read(value: &Value) -> Result<Self, Malformed> {
        let id = value.get("id").and_then(Value::as_str).unwrap_or_default();
        if id.is_empty() || id.len() > 64 || !id.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(Malformed);
        }
        let npu_bytes = count(value.get("npu_bytes"));
        let need_npu_bytes = count(value.get("need_npu_bytes"));
        Ok(Self {
            id: id.to_owned(),
            pid: count(value.get("pid")),
            version: clean(value.get("version")),
            kind: clean(value.get("kind")),
            model: clean(value.get("model")),
            state: clean(value.get("state")),
            held_bytes: count(value.get("held_bytes")).saturating_add(npu_bytes),
            npu_bytes,
            expected_bytes: count(value.get("expected_bytes")),
            need_bytes: count(value.get("need_bytes")),
            managed_bytes: count(value.get("managed_bytes")).saturating_sub(need_npu_bytes),
            need_npu_bytes,
            need_error_bytes: value
                .get("need_error_bytes")
                .filter(|error| error.as_number().is_some())
                .map(|error| count(Some(error))),
            later_bytes: count(value.get("later_bytes")),
            releasable_bytes: value
                .get("releasable_bytes")
                .filter(|value| value.as_number().is_some())
                .map(|value| count(Some(value))),
        })
    }
}

impl From<Status> for Peer {
    fn from(status: Status) -> Self {
        Self { raw: status.json(), status, responding: true }
    }
}

impl Peer {
    fn read(value: &Value, responding: bool) -> Result<Self, Malformed> {
        let raw = dump(value, Numbers::AsParsed).map_err(|_| Malformed)?;
        Ok(Self { status: Status::read(value)?, responding, raw })
    }
}

impl List {
    /// The message as a line.
    pub(crate) fn line(&self) -> String {
        let member =
            |peer: &Peer| format!("{{\"responding\":{},\"status\":{}}}", peer.responding, peer.raw);
        let members: Vec<_> = self.peers.values().map(member).collect();
        format!(
            "{{\"type\":\"members\",\"protocol\":1,\"host\":\"{}\",\
             \"members\":[{}]}}\n",
            self.host,
            members.join(",")
        )
    }
}

/// Reads one line, of a process (`from_host` false) or of the host.
pub(crate) fn read(line: &[u8], from_host: bool) -> Result<Message, Malformed> {
    // The reader of the line limits its length, and with it the values.
    let limits = Limits { bytes: line.len(), values: line.len() };
    let value = parse_value(line, limits).map_err(|_| Malformed)?;
    if value.as_object().is_none() {
        return Err(Malformed);
    }
    match value.get("type").and_then(Value::as_str) {
        Some("status") if !from_host => Ok(Message::Status(Peer::read(&value, true)?)),
        Some("members") if from_host => {
            let mut peers = Peers::new();
            for member in value.get("members").and_then(Value::as_array).ok_or(Malformed)? {
                let responding = member.get("responding").and_then(Value::as_bool);
                let status = member.get("status").ok_or(Malformed)?;
                let peer = Peer::read(status, responding.unwrap_or(true))?;
                peers.insert(peer.status.id.clone(), peer);
            }
            Ok(Message::Members(List { host: clean(value.get("host")), peers }))
        }
        _ => Ok(Message::Other),
    }
}
