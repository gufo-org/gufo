//! Parallel, resumable downloads of pinned Hugging Face files into the model
//! store's blobs (`download::Fetch` of src/cli/model/download.cpp). Each file
//! is resolved once to its CDN location, then fetched as byte ranges over
//! several connections; a file is hashed as soon as its last range lands,
//! while the others keep downloading. Files already in the store or in the
//! Hugging Face cache are not downloaded again.

use super::hub;
use super::sha256::file_hex;
use crate::error::{Error, Result, dump, fail, parse};
use crate::fields::{number, object};
use crate::fs;
use crate::host::Item;
use gufo_http_client::{Abort, Head, Hooks, Method, Request};
use gufo_json::Value;
use std::fs::File;
use std::io::{IsTerminal, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const FLUSH_BYTES: usize = 8 << 20;
const MAXIMUM_ATTEMPTS: u32 = 10;
/// Retries of one request while no server has answered any: about 30 s for a
/// network that is still coming up when connections are refused, 3 minutes
/// when each attempt runs into the connection timeout.
const UNREACHABLE_ATTEMPTS: u32 = 4;

/// How the transfer is set up.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub connections: usize,
    pub chunk_bytes: u64,
    /// Half the wait before the first retry; each further wait doubles.
    pub backoff: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self { connections: 16, chunk_bytes: 64 << 20, backoff: Duration::from_secs(1) }
    }
}

/// What the download needs from the host: standard error (`std::cerr`), the
/// free space of a directory (`fs::space`) and reflinks
/// (`platform::CloneFile`).
pub trait Disk {
    fn write_err(&mut self, text: &[u8]) -> Result<()>;
    fn available_space(&mut self, path: &Path) -> Result<u64>;
    fn clone_file(&mut self, from: &Path, to: &Path) -> Result<bool>;
}

/// `%.2f GB` from 1e9 bytes, else `%.1f MB`.
fn size_text(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1e9 { format!("{:.2} GB", value / 1e9) } else { format!("{:.1} MB", value / 1e6) }
}

fn display(path: &Path) -> &[u8] {
    fs::bytes(path)
}

/// A job's part file, shared by its workers.
type Out = Arc<Mutex<Option<File>>>;

struct Chunk {
    begin: u64,
    /// Exclusive.
    end: u64,
    /// The next byte to write.
    cursor: u64,
    done: bool,
    active: bool,
    attempts: u32,
    not_before: Instant,
}

struct Job {
    item: Item,
    part: PathBuf,
    progress: PathBuf,
    resolve_url: Vec<u8>,
    /// The CDN location of a ranged file, once resolved.
    url: Vec<u8>,
    ranged: bool,
    resolving: bool,
    resolve_attempts: u32,
    resolve_not_before: Instant,
    chunks: Vec<Chunk>,
    done: usize,
    active: usize,
    out: Out,
    hash: Option<JoinHandle<Result<String>>>,
    hashing: bool,
    finished: bool,
    verified_once: bool,
    /// The part file starts over: this call creates it at its full size.
    fresh: bool,
}

/// How a transfer's request ended.
enum Outcome {
    Ok,
    /// A callback stopped it.
    Stopped,
    /// The client's failure name.
    Failed(String),
}

/// One request on its own worker thread; the main thread reads it back after
/// the worker sent it.
struct Transfer {
    job: usize,
    /// None while resolving.
    chunk: Option<usize>,
    /// The chunk's cursor, advanced as the buffer is written.
    cursor: u64,
    end: u64,
    /// The range covers the whole file.
    whole: bool,
    out: Out,
    part: PathBuf,
    url: Vec<u8>,
    range: String,
    authenticate: bool,
    buffer: Vec<u8>,
    /// Wrong status or more bytes than requested.
    rejected: bool,
    status: u16,
    /// The Content-Range total, while resolving.
    total: u64,
    effective_url: Vec<u8>,
    outcome: Outcome,
}

struct Shared {
    stop: AtomicBool,
    done_bytes: AtomicU64,
}

/// Writes the buffer at the cursor of the transfer's chunk.
fn flush(transfer: &mut Transfer, shared: &Shared) -> Result<()> {
    if transfer.buffer.is_empty() {
        return Ok(());
    }
    {
        let mut out = transfer.out.lock().map_err(|_| Error::Internal)?;
        let written = out.as_mut().is_some_and(|file| {
            file.seek(SeekFrom::Start(transfer.cursor)).is_ok()
                && file.write_all(&transfer.buffer).is_ok()
        });
        if !written {
            return Err(fail(&[b"cannot write ", display(&transfer.part)]));
        }
    }
    transfer.cursor += transfer.buffer.len() as u64;
    shared.done_bytes.fetch_add(transfer.buffer.len() as u64, Ordering::Relaxed);
    transfer.buffer.clear();
    Ok(())
}

/// Runs one transfer: one connection, with its own TCP window. The low-speed
/// limit also covers connecting and waiting for the head; a stopped download
/// cancels every worker within a second.
fn work(transfer: &mut Transfer, shared: &Shared, token: &[u8], https_only: bool) {
    let range = format!("bytes={}", transfer.range);
    let authorization = [&b"Bearer "[..], token].concat();
    let mut headers: Vec<(&[u8], &[u8])> =
        vec![(b"User-Agent", b"gufo-model"), (b"Range", range.as_bytes())];
    // The client sends the token only while redirects keep the endpoint's
    // scheme, host and port.
    if transfer.authenticate && !token.is_empty() {
        headers.push((b"Authorization", &authorization));
    }
    let url = transfer.url.clone();
    let Ok(url) = std::str::from_utf8(&url) else {
        transfer.outcome = Outcome::Failed(gufo_http_client::Error::InvalidRequest.to_string());
        return;
    };
    let request = Request {
        method: Method::Get,
        url,
        headers: &headers,
        body: &[],
        connect_timeout: Duration::from_secs(30),
        total_timeout: None,
        // The body sink checks the range.
        max_body_bytes: u64::MAX,
        https_only,
        direct: false,
        max_redirects: 30,
        low_speed: Some((1024 * 60, Duration::from_secs(60))),
    };
    let resolving = transfer.chunk.is_none();
    let cell = std::cell::RefCell::new(&mut *transfer);
    // The final response: its status, its URL and, while resolving, the
    // Content-Range total. A server that ignores the range must not
    // overwrite other ranges.
    let mut head = |head: &Head| {
        let mut transfer = cell.borrow_mut();
        transfer.status = head.status;
        transfer.effective_url = head.url.as_bytes().to_vec();
        for value in head.headers.get_all("content-range") {
            let value = value.as_bytes();
            if let Some(slash) = value.iter().rposition(|&byte| byte == b'/') {
                transfer.total = leading_number(&value[slash + 1..]);
            }
        }
        if !resolving {
            let status = transfer.status;
            if status != 206 && !(status == 200 && transfer.whole) {
                transfer.rejected = true;
                return Err(Abort);
            }
        }
        Ok(())
    };
    let mut body = |bytes: &[u8]| {
        if resolving {
            return Ok(());
        }
        let mut transfer = cell.borrow_mut();
        let pending = transfer.cursor + transfer.buffer.len() as u64 + bytes.len() as u64;
        if transfer.rejected || pending > transfer.end {
            transfer.rejected = true;
            return Err(Abort);
        }
        if transfer.buffer.try_reserve(bytes.len()).is_err() {
            return Err(Abort);
        }
        transfer.buffer.extend_from_slice(bytes);
        if transfer.buffer.len() >= FLUSH_BYTES && flush(&mut transfer, shared).is_err() {
            return Err(Abort);
        }
        Ok(())
    };
    let stop = || shared.stop.load(Ordering::Relaxed);
    let hooks =
        Hooks { head: Some(&mut head), body: &mut body, allow: None, cancelled: Some(&stop) };
    let result = gufo_http_client::fetch(&request, hooks);
    let mut transfer = cell.borrow_mut();
    transfer.outcome = match result {
        Ok(_) => Outcome::Ok,
        Err(gufo_http_client::Error::Aborted) => Outcome::Stopped,
        Err(error) => Outcome::Failed(error.to_string()),
    };
}

/// `std::strtoull(text, nullptr, 10)`: leading spaces, an optional sign,
/// then the decimal digits; 0 without digits.
fn leading_number(text: &[u8]) -> u64 {
    let text = text.trim_ascii_start();
    let (negative, digits) = match text.first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let mut value: u64 = 0;
    for &byte in digits.iter().take_while(|byte| byte.is_ascii_digit()) {
        match value.checked_mul(10).and_then(|v| v.checked_add(u64::from(byte - b'0'))) {
            Some(next) => value = next,
            None => return u64::MAX,
        }
    }
    if negative { value.wrapping_neg() } else { value }
}

/// `as_size(def)` with the default `def`.
fn index_of(value: &Value, def: usize) -> usize {
    let Some(number) = value.as_number().map(|n| n.value()) else {
        return def;
    };
    let bound = 2f64.powi(usize::BITS as i32);
    if !number.is_finite() || number < 0.0 || number.floor() != number || number >= bound {
        return def;
    }
    number as usize
}

fn backoff(unit: Duration, attempts: u32) -> Instant {
    Instant::now() + unit * 30.min(1 << attempts.min(5))
}

/// The bytes of `path` on disk: the blocks POSIX allocated (a sparse file
/// holds only the ranges written), on Windows the length of a file that is
/// neither sparse nor compressed, else none.
#[cfg(unix)]
fn allocated(path: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).map_or(0, |m| m.blocks().saturating_mul(512))
}

#[cfg(windows)]
fn allocated(path: &Path) -> u64 {
    use std::os::windows::fs::MetadataExt;
    const SPARSE_OR_COMPRESSED: u32 = 0x200 | 0x800;
    std::fs::metadata(path)
        .map_or(0, |m| if m.file_attributes() & SPARSE_OR_COMPRESSED == 0 { m.len() } else { 0 })
}

/// The free space a prepared job still takes: its remaining ranges, less
/// what a resumed part file already holds of them.
fn needed_space(job: &Job) -> u64 {
    let remaining = job.chunks.iter().map(|chunk| chunk.end - chunk.cursor).sum::<u64>();
    if job.fresh {
        return remaining;
    }
    remaining.min(job.item.size.saturating_sub(allocated(&job.part)))
}

struct Downloader<'a, D: Disk> {
    disk: &'a mut D,
    store: PathBuf,
    options: Options,
    endpoint: Vec<u8>,
    token: Arc<Vec<u8>>,
    https_only: bool,
    user_cache: Option<PathBuf>,
    jobs: Vec<Job>,
    active: Vec<JoinHandle<()>>,
    running: usize,
    shared: Arc<Shared>,
    sender: Sender<Transfer>,
    receiver: Receiver<Transfer>,
    terminal: bool,
    /// Whether any request got a response.
    answered: bool,
    /// Whether the first failure to reach the server was reported.
    unreachable: bool,
    reused_files: usize,
    reused_bytes: u64,
    total: u64,
    started: Instant,
    reported: Instant,
}

impl<D: Disk> Drop for Downloader<'_, D> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        for handle in self.active.drain(..) {
            let _ = handle.join();
        }
        for job in &mut self.jobs {
            if let Some(hash) = job.hash.take() {
                let _ = hash.join();
            }
            // A part this call created that holds no finished range is only
            // reserved space (all of it on NTFS): the next call would start
            // it over anyway.
            if job.fresh && !job.finished && !job.progress.exists() {
                if let Ok(mut out) = job.out.lock() {
                    *out = None;
                }
                let _ = std::fs::remove_file(&job.part);
            }
        }
    }
}

impl<'a, D: Disk> Downloader<'a, D> {
    fn new(
        disk: &'a mut D,
        store: &Path,
        options: Options,
        user_cache: Option<&Path>,
    ) -> Result<Self> {
        let endpoint = hub::endpoint();
        let (sender, receiver) = channel();
        let now = Instant::now();
        Ok(Self {
            disk,
            store: store.to_path_buf(),
            options,
            // An http:// endpoint may redirect between http and https.
            https_only: !endpoint.starts_with(b"http://"),
            endpoint,
            token: Arc::new(hub::token(user_cache)?),
            user_cache: user_cache.map(Path::to_path_buf),
            jobs: Vec::new(),
            active: Vec::new(),
            running: 0,
            shared: Arc::new(Shared {
                stop: AtomicBool::new(false),
                done_bytes: AtomicU64::new(0),
            }),
            sender,
            receiver,
            terminal: std::io::stderr().is_terminal(),
            answered: false,
            unreachable: false,
            reused_files: 0,
            reused_bytes: 0,
            total: 0,
            started: now,
            reported: now,
        })
    }

    fn run(&mut self, items: &[Item]) -> Result<()> {
        fs::create_directories(&self.store.join("blobs"))?;
        fs::create_directories(&self.store.join("downloads"))?;
        let (mut remaining, mut needed) = (0u64, 0u64);
        let mut prepared = Vec::new();
        for item in items {
            if self.present(item) {
                continue;
            }
            let downloads = self.store.join("downloads");
            let escaped = hub::file_url(
                &self.endpoint,
                item.repo.as_bytes(),
                item.revision.as_bytes(),
                item.path.as_bytes(),
            );
            self.jobs.push(Job {
                item: item.clone(),
                part: downloads.join(format!("{}.part", item.sha256)),
                progress: downloads.join(format!("{}.progress", item.sha256)),
                resolve_url: escaped,
                url: Vec::new(),
                ranged: false,
                resolving: false,
                resolve_attempts: 0,
                resolve_not_before: Instant::now(),
                chunks: Vec::new(),
                done: 0,
                active: 0,
                out: Arc::new(Mutex::new(None)),
                hash: None,
                hashing: false,
                finished: false,
                verified_once: false,
                fresh: false,
            });
            let at = self.jobs.len() - 1;
            if self.reuse(at)? {
                continue;
            }
            self.prepare(at)?;
            let job = &self.jobs[at];
            remaining += job.chunks.iter().map(|chunk| chunk.end - chunk.cursor).sum::<u64>();
            needed += needed_space(job);
            prepared.push(at);
        }
        if self.jobs.is_empty() {
            return Ok(());
        }
        if self.reused_files > 0 {
            let cache = hub::hub_cache(self.user_cache.as_deref()).unwrap_or_default();
            let text = [
                format!(
                    "Reusing {} files ({}) from ",
                    self.reused_files,
                    size_text(self.reused_bytes)
                )
                .as_bytes(),
                display(&cache),
                b"\n",
            ]
            .concat();
            self.disk.write_err(&text)?;
        }
        let available = self.disk.available_space(&self.store)?;
        if available < needed {
            return Err(fail(&[
                b"downloading needs ",
                size_text(needed).as_bytes(),
                b", but ",
                display(&self.store),
                b" has ",
                size_text(available).as_bytes(),
                b" free",
            ]));
        }
        for at in prepared {
            self.allocate(at)?;
        }
        self.total = remaining;
        self.started = Instant::now();
        self.reported = self.started;
        if remaining > 0 {
            let text = format!(
                "Downloading {} over {} connections\n",
                size_text(remaining),
                self.options.connections
            );
            self.disk.write_err(text.as_bytes())?;
        }
        self.run_loop()?;
        self.report(true)
    }

    /// Already in the store: blobs are only ever written after verification.
    fn present(&self, item: &Item) -> bool {
        let blob = self.store.join("blobs").join(&item.sha256);
        std::fs::metadata(&blob).is_ok_and(|m| m.is_file() && m.len() == item.size)
    }

    /// Links a matching blob of the Hugging Face cache instead of downloading
    /// it (a reflink where no hard link reaches it, as across btrfs
    /// subvolumes; a copy only where neither can); it is verified like a
    /// download.
    fn reuse(&mut self, at: usize) -> Result<bool> {
        let Some(hub) = hub::hub_cache(self.user_cache.as_deref()) else {
            return Ok(false);
        };
        let job = &self.jobs[at];
        let repo = &job.item.repo;
        let (owner, name) = match repo.find('/') {
            Some(slash) => (&repo[..slash], &repo[slash + 1..]),
            None => (repo.as_str(), repo.as_str()),
        };
        let cached =
            hub.join(format!("models--{owner}--{name}")).join("blobs").join(&job.item.sha256);
        if !std::fs::metadata(&cached).is_ok_and(|m| m.is_file() && m.len() == job.item.size) {
            return Ok(false);
        }
        // A blob may be a symlink into a shared store, often relative: link
        // its target, since a link to the symlink dangles once moved.
        let Ok(cached) = std::fs::canonicalize(&cached) else {
            return Ok(false);
        };
        let (part, progress, size) = (job.part.clone(), job.progress.clone(), job.item.size);
        // Stage beside the resumable file. Only replace it once the
        // complete cached candidate is available for verification.
        let staged = part.with_extension("reuse");
        if let Err(error) = std::fs::remove_file(&staged)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Ok(false);
        }
        if std::fs::hard_link(&cached, &staged).is_err()
            && !self.disk.clone_file(&cached, &staged).unwrap_or(false)
            && (staged.exists() || std::fs::copy(&cached, &staged).is_err())
        {
            let _ = std::fs::remove_file(&staged);
            return Ok(false);
        }
        if std::fs::rename(&staged, &part).is_err() {
            let _ = std::fs::remove_file(&staged);
            return Ok(false);
        }
        let _ = std::fs::remove_file(&progress);
        self.reused_files += 1;
        self.reused_bytes += size;
        self.start_hash(at);
        Ok(true)
    }

    /// Splits the file into ranges and recovers the ones a previous run wrote.
    fn prepare(&mut self, at: usize) -> Result<()> {
        let chunk_bytes = self.options.chunk_bytes;
        let job = &mut self.jobs[at];
        let size = job.item.size;
        job.ranged = size > chunk_bytes;
        // A retry after a SHA-256 mismatch prepares the job again.
        job.chunks.clear();
        job.done = 0;
        let mut begin = 0;
        while begin < size {
            let end = size.min(begin + chunk_bytes);
            job.chunks.push(Chunk {
                begin,
                end,
                cursor: begin,
                done: false,
                active: false,
                attempts: 0,
                not_before: Instant::now(),
            });
            begin += chunk_bytes;
        }
        let resumable = std::fs::metadata(&job.part).is_ok_and(|m| m.is_file() && m.len() == size)
            && std::fs::metadata(&job.progress).is_ok();
        let mut resumed = false;
        if resumable {
            let text = fs::read_unchecked(&job.progress)?;
            if let Ok(state) = parse(&text) {
                let double =
                    |key: &str| state.get(key).and_then(Value::as_number).map(|n| n.value());
                if double("size").unwrap_or(0.0) == size as f64
                    && double("chunk").unwrap_or(0.0) == chunk_bytes as f64
                {
                    if let Some(done) = state.get("done").and_then(Value::as_array) {
                        for index in done {
                            let i = index_of(index, job.chunks.len());
                            if i < job.chunks.len() && !job.chunks[i].done {
                                job.chunks[i].done = true;
                                job.chunks[i].cursor = job.chunks[i].end;
                                job.done += 1;
                            }
                        }
                    }
                    resumed = true;
                }
            }
        }
        if !resumed {
            for chunk in &mut job.chunks {
                chunk.done = false;
                chunk.cursor = chunk.begin;
            }
            job.done = 0;
            let _ = std::fs::remove_file(&job.progress);
            // A new file: the old one may be a hard link into the Hugging
            // Face cache, which must not be truncated.
            let _ = std::fs::remove_file(&job.part);
        } else if job.done > 0 {
            let text = [&b"Resuming "[..], job.item.path.as_bytes(), b"\n"].concat();
            self.disk.write_err(&text)?;
        }
        job.fresh = !resumed;
        Ok(())
    }

    /// Creates a fresh part file at its full size, which NTFS allocates at
    /// once, so only after the free space was checked.
    fn allocate(&mut self, at: usize) -> Result<()> {
        let job = &self.jobs[at];
        if job.fresh {
            let created = File::create(&job.part).and_then(|file| file.set_len(job.item.size));
            if let Err(error) = created {
                let text = error.to_string();
                return Err(fail(&[b"cannot resize ", display(&job.part), b": ", text.as_bytes()]));
            }
        }
        if job.chunks.is_empty() || job.done == job.chunks.len() {
            self.start_hash(at);
        }
        Ok(())
    }

    fn save_progress(&self, job: &Job) -> Result<()> {
        let mut done = Vec::new();
        for (i, chunk) in job.chunks.iter().enumerate() {
            if chunk.done {
                done.push(number(i as u64)?);
            }
        }
        let state = object([
            ("size", number(job.item.size)?),
            ("chunk", number(self.options.chunk_bytes)?),
            ("done", Value::Array(done)),
        ])?;
        let mut temporary = job.progress.clone().into_os_string();
        temporary.push(".tmp");
        let temporary = PathBuf::from(temporary);
        if let Ok(mut file) = File::create(&temporary) {
            let _ = file.write_all(dump(&state)?.as_bytes());
        }
        fs::rename(&temporary, &job.progress)
    }

    fn start_hash(&mut self, at: usize) {
        let job = &mut self.jobs[at];
        if let Ok(mut out) = job.out.lock() {
            *out = None;
        }
        job.hashing = true;
        let part = job.part.clone();
        job.hash = Some(std::thread::spawn(move || file_hex(&part)));
    }

    fn finish_hash(&mut self, at: usize) -> Result<()> {
        let job = &mut self.jobs[at];
        job.hashing = false;
        let digest =
            job.hash.take().ok_or(Error::Internal)?.join().map_err(|_| Error::Internal)??;
        if digest == job.item.sha256 {
            fs::rename(&job.part, &self.store.join("blobs").join(&job.item.sha256))?;
            let _ = std::fs::remove_file(&job.progress);
            job.finished = true;
            return Ok(());
        }
        let _ = std::fs::remove_file(&job.progress);
        if job.verified_once {
            let text = format!(
                "{}/{}: SHA-256 {} does not match {}",
                job.item.repo, job.item.path, digest, job.item.sha256
            );
            return Err(Error::Message(text.into_bytes()));
        }
        // One fresh download: a resumed or cached copy may have been damaged.
        job.verified_once = true;
        let _ = std::fs::remove_file(&job.part);
        self.total += job.item.size;
        self.prepare(at)?;
        self.allocate(at)
    }

    fn add(&mut self, mut transfer: Transfer) {
        let (shared, token, sender) =
            (self.shared.clone(), self.token.clone(), self.sender.clone());
        let https_only = self.https_only;
        self.running += 1;
        self.active.push(std::thread::spawn(move || {
            work(&mut transfer, &shared, &token, https_only);
            let _ = sender.send(transfer);
        }));
    }

    fn start_resolve(&mut self, at: usize) {
        // One byte proves access and the size; the body is dropped.
        let job = &mut self.jobs[at];
        job.resolving = true;
        let transfer = Transfer {
            job: at,
            chunk: None,
            cursor: 0,
            end: 0,
            whole: false,
            out: job.out.clone(),
            part: job.part.clone(),
            url: job.resolve_url.clone(),
            range: "0-0".to_owned(),
            authenticate: true,
            buffer: Vec::new(),
            rejected: false,
            status: 0,
            total: 0,
            effective_url: Vec::new(),
            outcome: Outcome::Ok,
        };
        self.add(transfer);
    }

    fn start_chunk(&mut self, at: usize, index: usize) -> Result<()> {
        let job = &mut self.jobs[at];
        {
            let mut out = job.out.lock().map_err(|_| Error::Internal)?;
            if out.is_none() {
                let file = std::fs::OpenOptions::new().read(true).write(true).open(&job.part);
                let Ok(file) = file else {
                    return Err(fail(&[b"cannot open ", display(&job.part)]));
                };
                *out = Some(file);
            }
        }
        let size = job.item.size;
        let chunk = &mut job.chunks[index];
        let mut buffer = Vec::new();
        buffer.try_reserve(FLUSH_BYTES + (512 << 10))?;
        // A ranged file goes straight to its CDN location, without the token.
        let transfer = Transfer {
            job: at,
            chunk: Some(index),
            cursor: chunk.cursor,
            end: chunk.end,
            whole: chunk.cursor == 0 && chunk.end == size,
            out: job.out.clone(),
            part: job.part.clone(),
            url: if job.ranged { job.url.clone() } else { job.resolve_url.clone() },
            range: format!("{}-{}", chunk.cursor, chunk.end - 1),
            authenticate: !job.ranged,
            buffer,
            rejected: false,
            status: 0,
            total: 0,
            effective_url: Vec::new(),
            outcome: Outcome::Ok,
        };
        chunk.active = true;
        job.active += 1;
        self.add(transfer);
        Ok(())
    }

    /// Starts work until every connection is busy, in file order so files
    /// complete, and get hashed, one after another.
    fn fill(&mut self) -> Result<()> {
        let now = Instant::now();
        for at in 0..self.jobs.len() {
            if self.running >= self.options.connections {
                return Ok(());
            }
            let job = &self.jobs[at];
            if job.finished || job.hashing || job.done == job.chunks.len() {
                continue;
            }
            if job.ranged && job.url.is_empty() {
                if !job.resolving && now >= job.resolve_not_before {
                    self.start_resolve(at);
                }
                continue;
            }
            for index in 0..self.jobs[at].chunks.len() {
                if self.running >= self.options.connections {
                    return Ok(());
                }
                let chunk = &self.jobs[at].chunks[index];
                if !chunk.done && !chunk.active && now >= chunk.not_before {
                    self.start_chunk(at, index)?;
                }
            }
        }
        Ok(())
    }

    fn describe(&self, transfer: &Transfer) -> Error {
        let status = transfer.status;
        let item = &self.jobs[transfer.job].item;
        let revision: String = item.revision.chars().take(12).collect();
        let place = format!("{}@{} {}: ", item.repo, revision, item.path);
        let reason = if status == 401 || status == 403 {
            format!(
                "access denied (HTTP {status}). Accept the model's terms on Hugging Face and set HF_TOKEN."
            )
        } else if status == 404 {
            "not found at the pinned revision (HTTP 404)".to_owned()
        } else if status >= 400 {
            format!("HTTP {status}")
        } else if let Outcome::Failed(code) = &transfer.outcome {
            code.clone()
        } else {
            "unexpected response".to_owned()
        };
        Error::Message((place + &reason).into_bytes())
    }

    /// Whether a request that failed `attempts` times is given up. A server
    /// that never answered is given up sooner, and the first failure says why
    /// nothing moves.
    fn give_up(&mut self, transfer: &Transfer, attempts: u32) -> Result<()> {
        if self.answered {
            return match attempts > MAXIMUM_ATTEMPTS {
                true => Err(self.describe(transfer)),
                false => Ok(()),
            };
        }
        let reason = match &transfer.outcome {
            Outcome::Failed(code) => code.as_str(),
            _ => "no response",
        };
        let text = [b"cannot reach ", &self.endpoint[..], b": ", reason.as_bytes()].concat();
        if attempts > UNREACHABLE_ATTEMPTS {
            return Err(Error::Message(text));
        }
        if !std::mem::replace(&mut self.unreachable, true) {
            self.disk.write_err(&[b"Retrying: ", &text[..], b"\n"].concat())?;
        }
        Ok(())
    }

    /// On the main thread, after the worker sent the transfer back.
    fn complete(&mut self, mut transfer: Transfer) -> Result<()> {
        let at = transfer.job;
        let ok = matches!(transfer.outcome, Outcome::Ok);
        let status = transfer.status;
        self.answered |= status != 0;
        let Some(index) = transfer.chunk else {
            let job = &mut self.jobs[at];
            job.resolving = false;
            if ok && (status == 206 || status == 200) {
                if status == 206 && transfer.total != job.item.size {
                    let size = job.item.size;
                    let Error::Message(text) = self.describe(&transfer) else { unreachable!() };
                    let tail = format!(" is {} bytes; the lock says {size}", transfer.total);
                    return Err(Error::Message([text, tail.into_bytes()].concat()));
                }
                job.url = transfer.effective_url;
                return Ok(());
            }
            job.resolve_attempts += 1;
            let attempts = job.resolve_attempts;
            job.resolve_not_before = backoff(self.options.backoff, attempts);
            if matches!(status, 401 | 403 | 404) {
                return Err(self.describe(&transfer));
            }
            self.give_up(&transfer, attempts)?;
            return Ok(());
        };
        {
            let job = &mut self.jobs[at];
            job.chunks[index].active = false;
            job.active -= 1;
        }
        let flushed = if transfer.rejected { Ok(()) } else { flush(&mut transfer, &self.shared) };
        self.jobs[at].chunks[index].cursor = transfer.cursor;
        flushed?;
        let rejected = transfer.rejected;
        let chunk_done = {
            let chunk = &self.jobs[at].chunks[index];
            chunk.cursor == chunk.end
        };
        if ok && !rejected && chunk_done {
            let job = &mut self.jobs[at];
            job.chunks[index].done = true;
            job.done += 1;
            if let Ok(mut out) = job.out.lock()
                && let Some(file) = out.as_mut()
            {
                let _ = file.flush();
            }
            self.save_progress(&self.jobs[at])?;
            let job = &self.jobs[at];
            if job.done == job.chunks.len() && job.active == 0 {
                self.start_hash(at);
            }
            return Ok(());
        }
        if ok && !rejected && status < 400 {
            // A short body without an error: retry the remainder.
        } else if self.jobs[at].ranged && (status == 401 || status == 403 || status == 410) {
            // The signed CDN location expired: resolve the file again, once
            // for all the chunks that used it. The others retry after the
            // resolve.
            if transfer.url == self.jobs[at].url {
                self.jobs[at].resolve_attempts += 1;
                if self.jobs[at].resolve_attempts > MAXIMUM_ATTEMPTS {
                    return Err(self.describe(&transfer));
                }
                self.jobs[at].url.clear();
            }
        } else if status == 401 || status == 403 || status == 404 || status == 416 {
            return Err(self.describe(&transfer));
        }
        let chunk = &mut self.jobs[at].chunks[index];
        chunk.attempts += 1;
        let attempts = chunk.attempts;
        chunk.not_before = backoff(self.options.backoff, attempts);
        self.give_up(&transfer, attempts)
    }

    fn report(&mut self, last: bool) -> Result<()> {
        if self.total == 0 {
            return Ok(());
        }
        let now = Instant::now();
        let every =
            if self.terminal { Duration::from_millis(250) } else { Duration::from_secs(15) };
        if !last && now - self.reported < every {
            return Ok(());
        }
        self.reported = now;
        let seconds = (now - self.started).as_secs_f64();
        let done = self.shared.done_bytes.load(Ordering::Relaxed);
        let rate = if seconds > 0.0 { done as f64 / seconds } else { 0.0 };
        let speed = format!("{:.0} MB/s", rate / 1e6);
        let text = if last {
            format!("Downloaded {} in {:.1} s ({speed})", size_text(done), seconds)
        } else {
            let mut text = format!("{} / {}  {speed}", size_text(done), size_text(self.total));
            if rate > 0.0 {
                let left = ((self.total - self.total.min(done)) as f64 / rate) as i64;
                text += &format!("  {}m{}s left", left / 60, left % 60);
            }
            text
        };
        let line = if self.terminal {
            format!("\r\x1b[K{text}{}", if last { "\n" } else { "" })
        } else {
            format!("{text}\n")
        };
        self.disk.write_err(line.as_bytes())
    }

    fn run_loop(&mut self) -> Result<()> {
        loop {
            for at in 0..self.jobs.len() {
                let job = &self.jobs[at];
                if job.hashing && job.hash.as_ref().is_some_and(JoinHandle::is_finished) {
                    self.finish_hash(at)?;
                }
            }
            if self.jobs.iter().all(|job| job.finished) {
                return Ok(());
            }
            self.fill()?;
            let mut finished = Vec::new();
            match self.receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(transfer) => finished.push(transfer),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(Error::Internal),
            }
            finished.extend(self.receiver.try_iter());
            for transfer in finished {
                self.running -= 1;
                self.reap();
                self.complete(transfer)?;
            }
            self.report(false)?;
        }
    }

    /// Joins the workers that ended.
    fn reap(&mut self) {
        let (ended, running): (Vec<_>, Vec<_>) =
            self.active.drain(..).partition(JoinHandle::is_finished);
        self.active = running;
        for handle in ended {
            let _ = handle.join();
        }
    }
}

/// Brings every item into `<store>/blobs/<sha256>`, keeping partial
/// downloads in `<store>/downloads` for the next call. Fails when an item
/// cannot be fetched or does not match its SHA-256.
pub fn fetch(
    disk: &mut impl Disk,
    items: &[Item],
    store: &Path,
    options: Options,
    user_cache: Option<&Path>,
) -> Result<()> {
    Downloader::new(disk, store, options, user_cache)?.run(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_numbers_read_as_in_cpp() {
        assert_eq!(size_text(999_999_999), "1000.0 MB");
        assert_eq!(size_text(1_000_000_000), "1.00 GB");
        assert_eq!(size_text(2_621_440), "2.6 MB");
        assert_eq!(leading_number(b" 2621440"), 2_621_440);
        assert_eq!(leading_number(b"x"), 0);
        assert_eq!(leading_number(b"-1"), u64::MAX);
        let value = parse(b"[1,-1,1.5,\"2\"]").unwrap();
        let items = value.as_array().unwrap();
        let read: Vec<usize> = items.iter().map(|item| index_of(item, 9)).collect();
        assert_eq!(read, vec![1, 9, 9, 9]);
    }

    /// A disk that, like NTFS, takes a part file's whole length from its free
    /// space.
    struct Ntfs {
        capacity: u64,
        downloads: PathBuf,
        err: Vec<u8>,
    }

    impl Ntfs {
        fn parts(&self) -> u64 {
            let entries = std::fs::read_dir(&self.downloads).unwrap();
            entries.map(|entry| entry.unwrap().metadata().unwrap().len()).sum()
        }
    }

    impl Disk for Ntfs {
        fn write_err(&mut self, text: &[u8]) -> Result<()> {
            self.err.extend_from_slice(text);
            Ok(())
        }
        fn available_space(&mut self, _: &Path) -> Result<u64> {
            Ok(self.capacity.saturating_sub(self.parts()))
        }
        fn clone_file(&mut self, _: &Path, _: &Path) -> Result<bool> {
            Ok(false)
        }
    }

    /// An endpoint that answers 404 to every request.
    fn missing_endpoint() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut request = [0u8; 4096];
                let _ = std::io::Read::read(&mut stream, &mut request);
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            }
        });
        format!("http://{address}")
    }

    #[test]
    fn free_space_is_checked_before_part_files_take_it() {
        let _env = crate::host::env::lock();
        let endpoint = missing_endpoint();
        crate::host::env::set("HF_ENDPOINT", Some(Path::new(&endpoint)));
        let root = crate::fs::scratch("download-space");
        crate::host::env::set("HF_HUB_CACHE", Some(&root.join("hub")));
        let (store, mib) = (root.join("store"), 1u64 << 20);
        let options = Options { connections: 2, chunk_bytes: mib, ..Options::default() };
        let item = |name: &str, sha256: char| Item {
            repo: "a/b".into(),
            revision: "main".into(),
            path: name.into(),
            size: 3 * mib,
            sha256: sha256.to_string().repeat(64),
        };
        let items = [item("x", 'a'), item("y", 'b')];
        let downloads = store.join("downloads");
        let mut disk = Ntfs { capacity: 7 * mib, downloads: downloads.clone(), err: Vec::new() };
        let message = |result: Result<()>| match result {
            Err(Error::Message(text)) => String::from_utf8(text).unwrap(),
            other => panic!("{other:?}"),
        };

        // 6 MiB fit in 7: the transfer starts, then fails, and releases the
        // part files it created.
        let failed = message(fetch(&mut disk, &items, &store, options, Some(&root)));
        assert!(failed.contains("404"), "{failed}");
        assert_eq!(disk.parts(), 0);
        // 6 MiB do not fit in 5, and nothing was reserved for them.
        disk.capacity = 5 * mib;
        let refused = message(fetch(&mut disk, &items, &store, options, Some(&root)));
        assert!(refused.starts_with("downloading needs 6.3 MB, but "), "{refused}");
        assert!(refused.ends_with(" has 5.2 MB free"), "{refused}");
        assert_eq!(disk.parts(), 0);
        // A resumed part already holds its remaining ranges, and is kept.
        let part = downloads.join(format!("{}.part", items[0].sha256));
        let progress = downloads.join(format!("{}.progress", items[0].sha256));
        std::fs::write(&part, vec![0u8; (3 * mib) as usize]).unwrap();
        std::fs::write(&progress, format!(r#"{{"size":{},"chunk":{mib},"done":[0]}}"#, 3 * mib))
            .unwrap();
        disk.capacity = 4 * mib;
        let failed = message(fetch(&mut disk, &items[..1], &store, options, Some(&root)));
        assert!(failed.contains("404"), "{failed}");
        assert!(part.exists() && progress.exists());

        crate::host::env::set("HF_ENDPOINT", None);
        crate::host::env::set("HF_HUB_CACHE", None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_server_that_never_answers_is_given_up_early() {
        let _env = crate::host::env::lock();
        // A port nothing listens on.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        crate::host::env::set("HF_ENDPOINT", Some(Path::new(&endpoint)));
        let root = crate::fs::scratch("download-offline");
        crate::host::env::set("HF_HUB_CACHE", Some(&root.join("hub")));
        let store = root.join("store");
        for size in [1u64 << 10, 3 << 20] {
            let item = Item {
                repo: "a/b".into(),
                revision: "main".into(),
                path: "x".into(),
                size,
                sha256: "a".repeat(64),
            };
            let mut disk =
                Ntfs { capacity: 1 << 30, downloads: store.join("downloads"), err: Vec::new() };
            let options =
                Options { connections: 2, chunk_bytes: 1 << 20, backoff: Duration::from_millis(1) };
            let Err(Error::Message(text)) = fetch(&mut disk, &[item], &store, options, Some(&root))
            else {
                panic!("the fetch did not fail");
            };
            let text = String::from_utf8(text).unwrap();
            let reason = format!("cannot reach {endpoint}: ");
            assert!(text.starts_with(&reason), "{text}");
            let err = String::from_utf8(disk.err).unwrap();
            // Reported once, not for each attempt.
            assert_eq!(err.matches(&format!("Retrying: {reason}")).count(), 1, "{err}");
        }
        crate::host::env::set("HF_ENDPOINT", None);
        crate::host::env::set("HF_HUB_CACHE", None);
        let _ = std::fs::remove_dir_all(root);
    }
}
