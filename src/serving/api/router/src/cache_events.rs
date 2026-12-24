//! `GET /cache` and `GET /cache/events` (`--cache-events`): which checkpoints
//! the prompt cache holds, and a stream of the changes. The log of the cache
//! is C++; a subscriber reads it in batches, so that a slow client never holds
//! up the cache.

use crate::app::Call;
use crate::ffi::{
    GUFO_API_CACHE_REMOVED, GUFO_API_CACHE_STORED, GufoApiCacheEntry, GufoApiCacheEvents,
};
use crate::host::{Host, Raised, ask, bytes, visit_value};
use crate::json::{self, Json};
use crate::memory::{copy, no_memory};
use crate::reply::{Answer, Answered, Broken, Ended, Stream};
use gufo_http::request::{Lookup, query_param};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

/// Events per write while a subscriber catches up.
const BATCH_EVENTS: usize = 256;
/// How often a waiting stream looks for a client that left or a shutdown.
const POLL_MS: u32 = 1000;
/// A stream that wrote nothing for this long writes a comment.
const KEEPALIVE: Duration = Duration::from_secs(15);

/// What `Log::since` found besides the events.
struct Batch {
    /// Events are missing: they left the log before the client asked.
    lagged: bool,
    /// Where the next batch starts.
    sequence: u64,
}

/// The C++ log.
#[derive(Clone, Copy)]
pub struct Log<'a>(&'a GufoApiCacheEvents);

/// One of the few places for subscribers, given back when dropped.
struct Subscription<'a> {
    log: Log<'a>,
    slot: NonNull<c_void>,
}

#[allow(unsafe_code)]
impl Drop for Subscription<'_> {
    fn drop(&mut self) {
        if let Some(unsubscribe) = self.log.0.unsubscribe {
            // SAFETY: `subscribe` gave the slot to this value alone.
            unsafe { unsubscribe(self.slot.as_ptr()) }
        }
    }
}

// The callbacks get the log of their own table, and `ask` pairs each visitor
// with its `out`.
#[allow(unsafe_code)]
impl<'a> Log<'a> {
    /// `None` without `--cache-events` or with an incomplete table.
    ///
    /// # Safety
    /// The callbacks accept the table's log from any thread while it lives.
    pub unsafe fn new(table: &'a GufoApiCacheEvents) -> Option<Self> {
        table.list?;
        table.subscribe?;
        table.unsubscribe?;
        table.sequence?;
        table.since?;
        table.open?;
        table.wait?;
        (!table.log.is_null()).then_some(Self(table))
    }

    fn instance(self) -> &'a [u8] {
        bytes(&self.0.instance)
    }

    /// Passes every checkpoint to `visitor`; returns the last sequence.
    fn list<F: FnMut(&GufoApiCacheEntry)>(self, mut visitor: F) -> Result<u64, Raised> {
        let mut sequence = 0;
        let visit = visit_value(&visitor);
        ask(&mut visitor, |error, out| {
            // SAFETY: as above; `sequence` outlives the call.
            self.0.list.map_or(-1, |list| unsafe {
                list(self.0.log, &raw mut sequence, visit, error, out)
            })
        })?;
        Ok(sequence)
    }

    fn subscribe(self) -> Option<Subscription<'a>> {
        // SAFETY: as above.
        let slot = unsafe { self.0.subscribe?(self.0.log) };
        Some(Subscription { log: self, slot: NonNull::new(slot)? })
    }

    fn sequence(self) -> u64 {
        // SAFETY: as above.
        self.0.sequence.map_or(0, |sequence| unsafe { sequence(self.0.log) })
    }

    /// Passes the events after `after` to `visitor`, at most a batch of them.
    fn since<F: FnMut(&GufoApiCacheEntry)>(
        self,
        after: u64,
        mut visitor: F,
    ) -> Result<Batch, Raised> {
        let mut batch = Batch { lagged: false, sequence: after };
        let visit = visit_value(&visitor);
        ask(&mut visitor, |error, out| {
            // SAFETY: as above; `batch` outlives the call.
            self.0.since.map_or(-1, |since| unsafe {
                since(
                    self.0.log,
                    after,
                    BATCH_EVENTS,
                    &raw mut batch.sequence,
                    &raw mut batch.lagged,
                    visit,
                    error,
                    out,
                )
            })
        })?;
        Ok(batch)
    }

    /// Whether neither the log nor the server has ended.
    fn open(self) -> bool {
        // SAFETY: as above.
        self.0.open.is_some_and(|open| unsafe { open(self.0.log) })
    }

    /// Returns after an event later than `after`, or after a while.
    fn wait(self, after: u64) {
        if let Some(wait) = self.0.wait {
            // SAFETY: as above.
            unsafe { wait(self.0.log, after, POLL_MS) }
        }
    }
}

/// `bytes` in hexadecimal, or null.
fn hex(json: &mut Json, bytes: Option<&[u8]>) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let Some(bytes) = bytes else {
        json.raw(b"null");
        return;
    };
    // No ID or partition is longer than 32 bytes.
    let mut text = [0; 64];
    let mut length = 0;
    for (pair, byte) in text.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
        pair[0] = DIGITS[usize::from(byte >> 4)];
        pair[1] = DIGITS[usize::from(byte & 15)];
        length += 2;
    }
    json.string(&text[..length]);
}

fn sequence_member(json: &mut Json, sequence: u64) {
    number(json, "sequence", sequence);
}

fn decimal(mut value: u64, digits: &mut [u8; 20]) -> &[u8] {
    let mut start = digits.len();
    loop {
        start -= 1;
        digits[start] = b'0' + u8::try_from(value % 10).unwrap_or_default();
        value /= 10;
        if value == 0 {
            return &digits[start..];
        }
    }
}

/// A number as the server's other JSON writer prints it: rounded to a double,
/// which only a sequence that no log reaches shows.
fn number(json: &mut Json, name: &str, value: u64) {
    const EXACT: u64 = 1 << f64::MANTISSA_DIGITS;
    json.key(name);
    if value <= EXACT {
        json.raw(decimal(value, &mut [0; 20]));
    } else {
        #[allow(clippy::cast_precision_loss)]
        json.number(value as f64);
    }
}

/// Adds one server-sent event to `text`.
fn event(text: &mut Vec<u8>, name: &str, sequence: u64, data: &[u8]) -> Result<(), Raised> {
    let mut digits = [0; 20];
    append(
        text,
        &[
            b"event: ",
            name.as_bytes(),
            b"\nid: ",
            decimal(sequence, &mut digits),
            b"\ndata: ",
            data,
            b"\n\n",
        ],
    )
}

fn append(text: &mut Vec<u8>, parts: &[&[u8]]) -> Result<(), Raised> {
    let length = parts.iter().map(|part| part.len()).sum();
    text.try_reserve(length).map_err(|_| no_memory())?;
    parts.iter().for_each(|part| text.extend_from_slice(part));
    Ok(())
}

fn entry_event(text: &mut Vec<u8>, entry: &GufoApiCacheEntry) -> Result<(), Raised> {
    let (id, parent, partition) = (entry.id(), entry.parent(), entry.partition());
    let name = match entry.kind {
        GUFO_API_CACHE_STORED => "CheckpointStored",
        GUFO_API_CACHE_REMOVED => "CheckpointRemoved",
        _ => "CacheCleared",
    };
    let data = json::object(|o| {
        sequence_member(o, entry.sequence);
        match entry.kind {
            GUFO_API_CACHE_STORED => {
                hex(o.key("id"), id);
                hex(o.key("parent_id"), parent);
                o.key("child_ids").array(|ids| {
                    for id in entry.children() {
                        hex(ids, Some(id));
                    }
                });
                number(o, "depth_tokens", entry.depth_tokens);
                o.key("tier").string(bytes(&entry.tier));
                number(o, "bytes", entry.bytes);
                o.key("purpose").string(bytes(&entry.purpose));
                hex(o.key("partition"), partition);
            }
            GUFO_API_CACHE_REMOVED => {
                hex(o.key("id"), id);
                number(o, "depth_tokens", entry.depth_tokens);
                o.key("tier").string(bytes(&entry.tier));
                o.key("purpose").string(bytes(&entry.purpose));
                hex(o.key("partition"), partition);
                o.key("reason").string(bytes(&entry.reason));
            }
            _ => {
                o.key("reason").string(bytes(&entry.reason));
            }
        }
    })?;
    event(text, name, entry.sequence, &data)
}

fn json_answer(status: u16, body: Vec<u8>) -> Answer {
    Answer {
        status,
        headers: vec![
            ("Content-Type", b"application/json".to_vec()),
            ("Cache-Control", b"no-store".to_vec()),
        ],
        ..Answer::ok(body)
    }
}

pub fn listing<'a>(host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let Some(log) = host.cache_log() else { return Ok(Answer::without_body(404)) };
    let mut entries = Json::after(b"", 256);
    let mut sequence = Ok(0);
    entries.array(|entries| {
        sequence = log.list(|entry| {
            entries.object(|o| {
                hex(o.key("id"), entry.id());
                hex(o.key("parent_id"), entry.parent());
                number(o, "depth_tokens", entry.depth_tokens);
                o.key("tier").string(bytes(&entry.tier));
                number(o, "bytes", entry.bytes);
                o.key("purpose").string(bytes(&entry.purpose));
                hex(o.key("partition"), entry.partition());
                // The time of a clock, never negative.
                number(o, "last_used_at", entry.last_used_at.unsigned_abs());
            });
        });
    });
    let (sequence, entries) = (sequence?, entries.into_bytes()?);
    let body = json::object(|o| {
        o.key("object").string(b"cache.listing");
        o.key("instance").string(log.instance());
        sequence_member(o, sequence);
        o.key("entries").raw(&entries);
    })?;
    Ok(json_answer(200, body))
}

fn busy(only_connection: bool) -> Result<Answer, Raised> {
    let message: &[u8] = if only_connection {
        b"a cache event stream would hold the only connection; start the server with \
          --max-connections 2 or more"
    } else {
        b"every cache event subscriber slot is taken; retry later"
    };
    let body = json::object(|o| {
        o.key("error").object(|e| {
            e.key("message").string(message);
            e.key("type").string(b"server_error");
            e.key("code").string(b"cache_events_busy");
            e.key("param").raw(b"null");
        });
    })?;
    let mut answer = json_answer(503, body);
    if !only_connection {
        answer.headers.push(("Retry-After", b"15".to_vec()));
    }
    Ok(answer)
}

/// The sequence after which a client wants to go on: `Last-Event-ID`, which a
/// browser sends when it reconnects, or else the `after` parameter.
fn resume_after(last_event_id: &[u8], after: &[u8]) -> Option<u64> {
    [last_event_id, after].into_iter().find_map(|text| {
        // `parse` would take a leading plus sign.
        text.iter().all(u8::is_ascii_digit).then_some(())?;
        std::str::from_utf8(text).ok()?.parse().ok()
    })
}

pub fn events<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let Some(log) = host.cache_log() else { return Ok(Answer::without_body(404)) };
    let Some(subscription) = log.subscribe() else { return busy(log.0.only_connection) };
    let after = match query_param(call.query.as_bytes(), b"after") {
        Lookup::Found(after) => after,
        Lookup::Missing => Vec::new(),
        Lookup::NoMemory => return Err(no_memory()),
    };
    let resume = resume_after(call.header("Last-Event-ID"), &after);
    let stream = Stream {
        events: true,
        defer: false,
        run: Box::new(move |write| {
            let _held = &subscription;
            follow(log, resume, &|| call.cancel.is_cancelled(), write)?;
            Ok(Ended::default())
        }),
    };
    Ok(stream.answer())
}

fn follow(
    log: Log<'_>,
    resume: Option<u64>,
    cancelled: &dyn Fn() -> bool,
    write: &mut (dyn FnMut(&[u8]) -> bool + Send + '_),
) -> Result<(), Broken> {
    let mut cursor = resume.unwrap_or_else(|| log.sequence());
    // No ID: a client that reconnects goes on where its last event left it.
    // Another instance than before tells it that the server restarted.
    let hello = json::object(|o| {
        o.key("instance").string(log.instance());
        sequence_member(o, cursor);
    })?;
    let mut text = copy(b"event: hello\ndata: ")?;
    append(&mut text, &[&hello, b"\n\n"])?;
    if !write(&text) {
        return Ok(());
    }
    let mut written = Instant::now();
    while log.open() && !cancelled() {
        text.clear();
        let mut added = Ok(());
        let batch = log.since(cursor, |entry| {
            if added.is_ok() {
                added = entry_event(&mut text, entry);
            }
        })?;
        added?;
        if batch.lagged {
            let data = json::object(|o| sequence_member(o, batch.sequence))?;
            event(&mut text, "lagged", batch.sequence, &data)?;
        }
        if text.is_empty() {
            if written.elapsed() >= KEEPALIVE {
                if !write(b": keepalive\n\n") {
                    return Ok(());
                }
                written = Instant::now();
            }
            log.wait(cursor);
            continue;
        }
        if !write(&text) {
            return Ok(());
        }
        cursor = batch.sequence;
        written = Instant::now();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Raised, resume_after};
    use crate::app::{Call, answer_call};
    use crate::ffi::{
        GUFO_API_CACHE_STORED, GufoApiCacheEntry, GufoApiCacheEntryFn, GufoApiCacheEvents,
        GufoApiCancel,
    };
    use crate::host::{Host, view};
    use crate::reply::Broken;
    use crate::tests::table;
    use gufo_ffi::testing::refuse_nth;
    use gufo_http_server::GufoHttpBytesSink;
    use http::HeaderMap;
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn a_stream_resumes_after_the_header_or_the_parameter() {
        for (header, parameter, after) in [
            ("12", "", Some(12)),
            ("", "7", Some(7)),
            ("12", "7", Some(12)),
            ("x", "7", Some(7)),
            ("1x", "", None),
            ("", "", None),
            ("-1", "", None),
            ("+1", "", None),
            ("18446744073709551615", "", Some(u64::MAX)),
            ("18446744073709551616", "3", Some(3)),
        ] {
            assert_eq!(resume_after(header.as_bytes(), parameter.as_bytes()), after, "{header}");
        }
    }

    /// How many subscribers the log below has.
    static SUBSCRIBED: AtomicUsize = AtomicUsize::new(0);
    /// Whether a stream finds it open once more.
    static OPEN: AtomicBool = AtomicBool::new(false);

    #[allow(unsafe_code)]
    fn pass(entry: GufoApiCacheEntryFn, out: *mut c_void) {
        let ids = [0xab; 64];
        let stored = GufoApiCacheEntry {
            sequence: 1,
            kind: GUFO_API_CACHE_STORED,
            id: ids.as_ptr(),
            parent: ids.as_ptr(),
            children: ids.as_ptr(),
            child_count: 3,
            depth_tokens: 5,
            bytes: 6,
            tier: view(b"ram"),
            purpose: view(b"prompt"),
            reason: view(b""),
            partition: ids.as_ptr(),
            last_used_at: 7,
        };
        for _ in 0..8 {
            // SAFETY: the visitor of the call that got it, and a whole entry.
            unsafe { entry.unwrap()(out, &raw const stored) };
        }
    }

    extern "C" fn list(
        _: *mut c_void,
        _: *mut u64,
        entry: GufoApiCacheEntryFn,
        _: GufoHttpBytesSink,
        out: *mut c_void,
    ) -> c_int {
        pass(entry, out);
        1
    }

    #[allow(clippy::too_many_arguments)]
    extern "C" fn since(
        _: *mut c_void,
        _: u64,
        _: usize,
        _: *mut u64,
        _: *mut bool,
        entry: GufoApiCacheEntryFn,
        _: GufoHttpBytesSink,
        out: *mut c_void,
    ) -> c_int {
        pass(entry, out);
        1
    }

    extern "C" fn subscribe(log: *mut c_void) -> *mut c_void {
        SUBSCRIBED.fetch_add(1, Ordering::SeqCst);
        log
    }

    extern "C" fn unsubscribe(_: *mut c_void) {
        SUBSCRIBED.fetch_sub(1, Ordering::SeqCst);
    }

    extern "C" fn sequence(_: *mut c_void) -> u64 {
        0
    }

    extern "C" fn open(_: *mut c_void) -> bool {
        OPEN.swap(false, Ordering::SeqCst)
    }

    extern "C" fn wait(_: *mut c_void, _: u64, _: u32) {}

    /// Refuses one allocation after the other: a route raises, its stream
    /// ends early, and the subscriber's place is free again.
    #[test]
    #[allow(unsafe_code)]
    fn refused_memory_ends_the_request_and_not_the_server() {
        let mut table = table(std::ptr::null_mut());
        let mut log = 0_u8;
        table.cache_events = GufoApiCacheEvents {
            log: (&raw mut log).cast(),
            instance: view(b"instance"),
            only_connection: false,
            list: Some(list),
            subscribe: Some(subscribe),
            unsubscribe: Some(unsubscribe),
            sequence: Some(sequence),
            since: Some(since),
            open: Some(open),
            wait: Some(wait),
        };
        // SAFETY: the callbacks above take any pointer.
        let host = unsafe { Host::new(&table) }.unwrap();
        let headers = HeaderMap::new();
        for path in ["/cache", "/cache/events"] {
            let call = Call {
                id: "",
                method: "GET",
                path,
                query: "after=0",
                client: "",
                headers: &headers,
                body: b"",
                cancel: GufoApiCancel {
                    cancelled: None,
                    context: std::ptr::null(),
                    retain: None,
                    release: None,
                },
            };
            let run = || {
                OPEN.store(true, Ordering::SeqCst);
                let mut sent = 0;
                let ended = answer_call(&host, &call).unwrap().and_then(|mut answer| {
                    sent = answer.body.len();
                    let Some(stream) = answer.stream.take() else { return Ok(()) };
                    let ended = (stream.run)(&mut |piece: &[u8]| {
                        sent += piece.len();
                        true
                    });
                    match ended {
                        Err(Broken::Raised(raised)) => Err(raised),
                        ended => {
                            assert!(ended.is_ok());
                            Ok(())
                        }
                    }
                });
                (ended.map_err(|Raised(why)| why), sent)
            };
            let whole = run();
            assert!(whole.0.is_ok() && whole.1 > 1000, "{path}: {}", whole.1);
            for nth in 1.. {
                let ((ended, sent), refused) = refuse_nth(nth, run);
                assert_eq!(SUBSCRIBED.load(Ordering::SeqCst), 0, "{path}");
                if !refused {
                    assert!(ended.is_ok() && sent == whole.1);
                    assert!(nth > 1, "{path}: no block was refused");
                    break;
                }
                assert_eq!(ended, Err(b"std::bad_alloc".to_vec()), "{path}, block {nth}");
            }
        }
    }
}
