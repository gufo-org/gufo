//! The C interface; see include/gufo/tp_pair.h.
#![allow(unsafe_code)]

use crate::Result;
use crate::broker::ResponseBroker;
use crate::bulk::BulkSocket;
use crate::control::ControlChannel;
use crate::link::Link;
use crate::net::{Failure, NO_SOCKET, Net, Socket, Wait};
use crate::pairing::{self, Hooks, Pairing, Settings, Transport, UnconnectedLink};
use gufo_ffi::{export_free, free_box, guard, input, output, try_box};
use gufo_tp_wire::abi::{
    GufoTpBulkHeader, GufoTpCommand, GufoTpConfig, GufoTpLinkInfo, GufoTpResponse, GufoTpText,
};
use gufo_tp_wire::frame::{Opener, Sealer};
use gufo_tp_wire::handshake::Channel;
use gufo_tp_wire::{
    GufoTpCommandSink, GufoTpOpener, GufoTpResponseSink, GufoTpSealer, GufoTpSink, command_from_c,
    command_to_c, response_from_c, response_to_c,
};
use std::ffi::{c_int, c_void};
use std::sync::Arc;
use std::time::Duration;

pub const GUFO_TP_SOCKET_INTERRUPTED: c_int = 1;
pub const GUFO_TP_SOCKET_TIMED_OUT: c_int = 2;

const NO_MEMORY: &str = "TP connection allocation failed";

/// Sockets, from src/platform/os/net.hpp.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpNet {
    pub send: unsafe extern "C" fn(i64, *const u8, usize, *mut c_int) -> i64,
    pub receive: unsafe extern "C" fn(i64, *mut u8, usize, *mut c_int) -> i64,
    pub error_text: unsafe extern "C" fn(GufoTpText, GufoTpSink),
    pub set_timeouts: unsafe extern "C" fn(i64, c_int),
    pub set_receive_timeout: unsafe extern "C" fn(i64, c_int),
    pub shut_down: unsafe extern "C" fn(i64),
    pub close: unsafe extern "C" fn(i64),
    pub listen: unsafe extern "C" fn(GufoTpText, u16, c_int, GufoTpSink) -> i64,
    pub local_port: unsafe extern "C" fn(i64) -> u16,
    pub wait_readable: unsafe extern "C" fn(i64, c_int) -> c_int,
    pub peer_closed: unsafe extern "C" fn(i64, c_int, GufoTpSink) -> c_int,
    pub accept: unsafe extern "C" fn(i64) -> i64,
    pub connect: unsafe extern "C" fn(GufoTpText, u16, c_int, GufoTpSink) -> i64,
    pub configure: unsafe extern "C" fn(i64),
    pub random: unsafe extern "C" fn(*mut u8, usize) -> c_int,
    pub warn: unsafe extern "C" fn(GufoTpText),
}

pub struct GufoTpLink(Box<dyn Link>);
pub struct GufoTpBulk(BulkSocket);

/// A link that C++ implements.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpForeignLink {
    pub context: *mut c_void,
    pub connect: unsafe extern "C" fn(*mut c_void, *const GufoTpLinkInfo, GufoTpSink) -> c_int,
    pub send: unsafe extern "C" fn(*mut c_void, *const u8, usize, GufoTpSink) -> c_int,
    pub receive: unsafe extern "C" fn(*mut c_void, *mut u8, usize, GufoTpSink) -> c_int,
    pub set_receive_timeout: unsafe extern "C" fn(*mut c_void, i64),
    pub shut_down: unsafe extern "C" fn(*mut c_void),
    pub drain: unsafe extern "C" fn(*mut c_void, i64) -> c_int,
    pub intact: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub free: unsafe extern "C" fn(*mut c_void),
    pub watch_socket: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpTransport {
    pub rdma: u8,
    pub has_device: u8,
}

/// `GufoTpHooks`' `settle`.
type SettleFn = unsafe extern "C" fn(
    *mut c_void,
    *mut GufoTpLink,
    *mut GufoTpSealer,
    *mut GufoTpOpener,
    *mut GufoTpTransport,
    GufoTpSink,
) -> c_int;

/// `GufoTpHooks`' `prepare_rdma`. The link is written only on success.
type PrepareFn = unsafe extern "C" fn(
    *mut c_void,
    i64,
    *mut GufoTpLinkInfo,
    *mut GufoTpForeignLink,
    GufoTpSink,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpHooks {
    pub context: *mut c_void,
    pub settle: Option<SettleFn>,
    pub prepare_rdma: PrepareFn,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpPairOptions {
    pub bind_address: GufoTpText,
    pub host: GufoTpText,
    pub token: GufoTpText,
    pub pair_timeout: i64,
    pub proof_timeout: i64,
    pub send_timeout: i64,
    pub port: u16,
    pub transport: GufoTpTransport,
}

#[repr(C)]
pub struct GufoTpPairing {
    pub link: *mut GufoTpLink,
    pub sealer: *mut GufoTpSealer,
    pub opener: *mut GufoTpOpener,
    pub port: u16,
}

// ---- Text from callbacks ----

unsafe extern "C" fn collect(context: *mut c_void, data: *const u8, len: usize) -> c_int {
    guard(1, || {
        // SAFETY: `with_text` passes a `String` that outlives the call, and
        // the callback a range valid for it.
        let (Some(text), Some(bytes)) =
            (unsafe { context.cast::<String>().as_mut() }, unsafe { input(data, len) })
        else {
            return 1;
        };
        *text = String::from_utf8_lossy(bytes).into_owned();
        0
    })
}

/// Runs `call` with a sink; returns its result and the text the sink got.
fn with_text<T>(call: impl FnOnce(GufoTpSink) -> T) -> (T, String) {
    let mut text = String::new();
    let sink = GufoTpSink { context: (&raw mut text).cast(), write: Some(collect) };
    let result = call(sink);
    (result, text)
}

/// A callback that returns 0 after it handed over its reason.
fn checked(call: impl FnOnce(GufoTpSink) -> c_int) -> Result<()> {
    let (done, error) = with_text(call);
    if done != 0 { Ok(()) } else { Err(error) }
}

// ---- Sockets ----

fn failure(code: c_int) -> Failure {
    match code {
        GUFO_TP_SOCKET_INTERRUPTED => Failure::Interrupted,
        GUFO_TP_SOCKET_TIMED_OUT => Failure::TimedOut,
        _ => Failure::Other,
    }
}

// SAFETY (every block below): the table's functions accept any socket value
// and ranges valid for the call, which the references guarantee.
impl Net for GufoTpNet {
    fn send(&self, socket: Socket, bytes: &[u8]) -> std::result::Result<usize, Failure> {
        let mut code = 0;
        // SAFETY: see above.
        let sent = unsafe { (self.send)(socket, bytes.as_ptr(), bytes.len(), &raw mut code) };
        usize::try_from(sent).map_err(|_| failure(code))
    }

    fn receive(&self, socket: Socket, bytes: &mut [u8]) -> std::result::Result<usize, Failure> {
        let mut code = 0;
        let len = bytes.len();
        // SAFETY: see above.
        let got = unsafe { (self.receive)(socket, bytes.as_mut_ptr(), len, &raw mut code) };
        usize::try_from(got).map_err(|_| failure(code))
    }

    fn error_text(&self, operation: &str) -> String {
        // SAFETY: see above.
        with_text(|text| unsafe { (self.error_text)(GufoTpText::new(operation.as_bytes()), text) })
            .1
    }

    fn set_timeouts(&self, socket: Socket, milliseconds: i32) {
        // SAFETY: see above.
        unsafe { (self.set_timeouts)(socket, milliseconds) }
    }

    fn set_receive_timeout(&self, socket: Socket, milliseconds: i32) {
        // SAFETY: see above.
        unsafe { (self.set_receive_timeout)(socket, milliseconds) }
    }

    fn shut_down(&self, socket: Socket) {
        // SAFETY: see above.
        unsafe { (self.shut_down)(socket) }
    }

    fn close(&self, socket: Socket) {
        // SAFETY: see above.
        unsafe { (self.close)(socket) }
    }

    fn listen(&self, address: &[u8], port: u16, backlog: i32) -> Result<Socket> {
        // SAFETY: see above.
        let (socket, error) = with_text(|error| unsafe {
            (self.listen)(GufoTpText::new(address), port, backlog, error)
        });
        if socket == NO_SOCKET { Err(error) } else { Ok(socket) }
    }

    fn local_port(&self, listener: Socket) -> u16 {
        // SAFETY: see above.
        unsafe { (self.local_port)(listener) }
    }

    fn wait_readable(&self, socket: Socket, milliseconds: i32) -> Wait {
        // SAFETY: see above.
        match unsafe { (self.wait_readable)(socket, milliseconds) } {
            1 => Wait::Ready,
            0 => Wait::TimedOut,
            _ => Wait::Failed,
        }
    }

    fn peer_closed(&self, socket: Socket, milliseconds: i32) -> Option<String> {
        // SAFETY: see above.
        let (closed, reason) =
            with_text(|reason| unsafe { (self.peer_closed)(socket, milliseconds, reason) });
        (closed != 0).then_some(reason)
    }

    fn accept(&self, listener: Socket) -> Socket {
        // SAFETY: see above.
        unsafe { (self.accept)(listener) }
    }

    fn connect(&self, host: &[u8], port: u16, milliseconds: i32) -> Result<Socket> {
        // SAFETY: see above.
        let (socket, error) = with_text(|error| unsafe {
            (self.connect)(GufoTpText::new(host), port, milliseconds, error)
        });
        if socket == NO_SOCKET { Err(error) } else { Ok(socket) }
    }

    fn configure(&self, socket: Socket) {
        // SAFETY: see above.
        unsafe { (self.configure)(socket) }
    }

    fn random(&self, bytes: &mut [u8]) -> bool {
        // SAFETY: see above.
        unsafe { (self.random)(bytes.as_mut_ptr(), bytes.len()) != 0 }
    }

    fn warn(&self, message: &str) {
        // SAFETY: see above.
        unsafe { (self.warn)(GufoTpText::new(message.as_bytes())) }
    }
}

// ---- Links that C++ implements ----

struct ForeignLink(GufoTpForeignLink);

// SAFETY: a foreign link takes calls from any thread, as `Link` requires:
// one sends while another receives, and any may shut it down.
unsafe impl Send for ForeignLink {}
// SAFETY: as above.
unsafe impl Sync for ForeignLink {}

// SAFETY (every block below): `context` is the live link the table came with,
// and each range is valid for the call.
impl Link for ForeignLink {
    fn send(&self, bytes: &[u8]) -> Result<()> {
        // SAFETY: see above.
        checked(|error| unsafe {
            (self.0.send)(self.0.context, bytes.as_ptr(), bytes.len(), error)
        })
    }

    fn receive(&self, bytes: &mut [u8]) -> Result<()> {
        // SAFETY: see above.
        checked(|error| unsafe {
            (self.0.receive)(self.0.context, bytes.as_mut_ptr(), bytes.len(), error)
        })
    }

    fn set_receive_timeout(&self, timeout: Duration) {
        let milliseconds = crate::link::milliseconds(timeout).into();
        // SAFETY: see above.
        unsafe { (self.0.set_receive_timeout)(self.0.context, milliseconds) }
    }

    fn shut_down(&self) {
        // SAFETY: see above.
        unsafe { (self.0.shut_down)(self.0.context) }
    }

    fn drain(&self, timeout: Duration) -> bool {
        let milliseconds = crate::link::milliseconds(timeout).into();
        // SAFETY: see above.
        unsafe { (self.0.drain)(self.0.context, milliseconds) != 0 }
    }

    fn watch_socket(&self) -> Socket {
        self.0.watch_socket
    }

    fn intact(&self) -> bool {
        // SAFETY: see above.
        unsafe { (self.0.intact)(self.0.context) != 0 }
    }
}

impl UnconnectedLink for ForeignLink {
    fn connect(self: Box<Self>, peer: &GufoTpLinkInfo) -> Result<Box<dyn Link>> {
        // SAFETY: the link is live and `peer` readable.
        checked(|error| unsafe { (self.0.connect)(self.0.context, peer, error) })?;
        Ok(self)
    }
}

impl Drop for ForeignLink {
    fn drop(&mut self) {
        // SAFETY: this is the link's only owner, and nothing uses it later.
        unsafe { (self.0.free)(self.0.context) }
    }
}

// ---- Pairing ----

impl From<GufoTpTransport> for Transport {
    fn from(c: GufoTpTransport) -> Self {
        Self { rdma: c.rdma != 0, has_device: c.has_device != 0 }
    }
}

/// Takes a handle's value out of the box `try_box` made for it.
///
/// # Safety
/// `handle` is null or came from `try_box`, and is not used afterwards.
unsafe fn unbox<T>(handle: *mut T) -> Option<T> {
    // SAFETY: the caller hands over a live box.
    (!handle.is_null()).then(|| *unsafe { Box::from_raw(handle) })
}

impl Hooks for GufoTpHooks {
    fn settles(&self) -> bool {
        self.settle.is_some()
    }

    fn settle(
        &self,
        link: Box<dyn Link>,
        sealer: Sealer,
        opener: Opener,
    ) -> Result<(Option<Transport>, Sealer, Opener)> {
        let Some(settle) = self.settle else { return Ok((None, sealer, opener)) };
        let mut link = GufoTpLink(link);
        let (mut sealer, mut opener) = (GufoTpSealer(sealer), GufoTpOpener(opener));
        let mut transport = GufoTpTransport { rdma: 0, has_device: 0 };
        // SAFETY: the hook gets its own context and handles lent for the call.
        checked(|error| unsafe {
            settle(
                self.context,
                &raw mut link,
                &raw mut sealer,
                &raw mut opener,
                &raw mut transport,
                error,
            )
        })?;
        Ok((Some(transport.into()), sealer.0, opener.0))
    }

    fn prepare_rdma(&self, socket: Socket) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)> {
        let mut local = GufoTpLinkInfo::default();
        let mut link = std::mem::MaybeUninit::<GufoTpForeignLink>::uninit();
        // SAFETY: the hook gets its own context and writable outputs.
        checked(|error| unsafe {
            (self.prepare_rdma)(self.context, socket, &raw mut local, link.as_mut_ptr(), error)
        })?;
        // SAFETY: a hook that succeeds has written the link.
        let link = ForeignLink(unsafe { link.assume_init() });
        Ok((local, Box::new(link)))
    }
}

fn duration(milliseconds: i64) -> Duration {
    // Far beyond any wait, and safe to add to the clock.
    Duration::from_millis(milliseconds.clamp(0, 1 << 40) as u64)
}

/// # Safety
/// Every range in `c` is valid for `'a`.
unsafe fn settings<'a>(c: &GufoTpPairOptions) -> Option<Settings<'a>> {
    // SAFETY: the caller guarantees each range.
    let text = |text: GufoTpText| unsafe { text.get() };
    Some(Settings {
        bind_address: text(c.bind_address)?,
        host: text(c.host)?,
        token: text(c.token)?,
        port: c.port,
        pair_timeout: duration(c.pair_timeout),
        proof_timeout: duration(c.proof_timeout),
        send_timeout: duration(c.send_timeout),
        transport: c.transport.into(),
    })
}

/// Hands an error to `sink`; `None` for a success.
fn report<T>(result: Result<T>, sink: GufoTpSink) -> Option<T> {
    result
        .map_err(|error| {
            // An empty error leaves the caller's own, and a failing error sink
            // changes nothing: the return value tells.
            if !error.is_empty() {
                let _ = sink.send(error.as_bytes());
            }
        })
        .ok()
}

fn hand_out(pairing: Pairing, out: &mut GufoTpPairing) -> Result<()> {
    let port = pairing.port;
    let handles = GufoTpPairing {
        link: try_box(GufoTpLink(pairing.link)),
        sealer: try_box(GufoTpSealer(pairing.sealer)),
        opener: try_box(GufoTpOpener(pairing.opener)),
        port,
    };
    if handles.link.is_null() || handles.sealer.is_null() || handles.opener.is_null() {
        // SAFETY: each is null or a box this call made and nobody saw.
        unsafe {
            free_box(handles.link);
            free_box(handles.sealer);
            free_box(handles.opener);
        }
        return Err(NO_MEMORY.to_owned());
    }
    *out = handles;
    Ok(())
}

/// Rank 0's listener, or -1.
///
/// # Safety
/// `net` lives as long as the process, `options` and its ranges for the call,
/// and `error`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bind(
    net: *const GufoTpNet,
    options: *const GufoTpPairOptions,
    error: GufoTpSink,
) -> i64 {
    gufo_ffi::guard_or(NO_SOCKET, || {
        // SAFETY: the caller guarantees both, and the options' ranges.
        let (net, settings) =
            unsafe { (net.as_ref()?, options.as_ref().and_then(|c| settings(c))?) };
        report(pairing::bind(net, &settings), error)
    })
}

/// Rank 0: pairs with the connection on `listener` that proves the token.
///
/// # Safety
/// As `gufo_tp_bind`; the hooks accept their context, `listener` is a
/// listening socket this call may close, and `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_accept(
    net: *const GufoTpNet,
    options: *const GufoTpPairOptions,
    hooks: GufoTpHooks,
    channel: u8,
    listener: i64,
    out: *mut GufoTpPairing,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees each, and the options' ranges.
        let (net, settings, out) =
            unsafe { (net.as_ref()?, options.as_ref().and_then(|c| settings(c))?, out.as_mut()?) };
        let channel = Channel::from_u8(channel)?;
        let paired = pairing::accept(net, &settings, &hooks, channel, listener);
        report(paired.and_then(|pairing| hand_out(pairing, out)), error).map(|()| 1)
    })
}

/// Rank 1: connects to the host and proves the token.
///
/// # Safety
/// As `gufo_tp_accept`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_connect(
    net: *const GufoTpNet,
    options: *const GufoTpPairOptions,
    hooks: GufoTpHooks,
    channel: u8,
    out: *mut GufoTpPairing,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees each, and the options' ranges.
        let (net, settings, out) =
            unsafe { (net.as_ref()?, options.as_ref().and_then(|c| settings(c))?, out.as_mut()?) };
        let channel = Channel::from_u8(channel)?;
        let paired = pairing::connect(net, &settings, &hooks, channel);
        report(paired.and_then(|pairing| hand_out(pairing, out)), error).map(|()| 1)
    })
}

// ---- Links ----

/// Sends all of `data`.
///
/// # Safety
/// `link` is live, `data` points to `len` readable bytes, and `error`'s
/// function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_send(
    link: *const GufoTpLink,
    data: *const u8,
    len: usize,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the link and the range.
        let (link, bytes) = unsafe { (link.as_ref()?, input(data, len)?) };
        report(link.0.send(bytes), error).map(|()| 1)
    })
}

/// Fills `data`.
///
/// # Safety
/// `link` is live, `data` points to `len` writable bytes, and `error`'s
/// function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_receive(
    link: *const GufoTpLink,
    data: *mut u8,
    len: usize,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the link and the range.
        let (link, bytes) = unsafe { (link.as_ref()?, output(data, len)?) };
        report(link.0.receive(bytes), error).map(|()| 1)
    })
}

/// Bounds each later receive; 0 waits without a limit.
///
/// # Safety
/// `link` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_set_receive_timeout(
    link: *const GufoTpLink,
    milliseconds: i64,
) {
    guard((), || {
        // SAFETY: the caller guarantees the link.
        if let Some(link) = unsafe { link.as_ref() } {
            link.0.set_receive_timeout(duration(milliseconds));
        }
    });
}

/// Fails both directions, from any thread.
///
/// # Safety
/// `link` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_shut_down(link: *const GufoTpLink) {
    guard((), || {
        // SAFETY: the caller guarantees the link.
        if let Some(link) = unsafe { link.as_ref() } {
            link.0.shut_down();
        }
    });
}

/// Waits until the peer has every byte sent; 1 when it does within
/// `milliseconds`.
///
/// # Safety
/// `link` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_drain(link: *const GufoTpLink, milliseconds: i64) -> c_int {
    guard(0, || {
        let timeout = Duration::from_millis(u64::try_from(milliseconds).unwrap_or(0));
        // SAFETY: the caller guarantees the connection.
        unsafe { link.as_ref() }.is_some_and(|link| link.0.drain(timeout)).into()
    })
}

/// The TCP connection that reports a lost peer.
///
/// # Safety
/// `link` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_watch_socket(link: *const GufoTpLink) -> i64 {
    // SAFETY: the caller guarantees the link.
    gufo_ffi::guard_or(NO_SOCKET, || Some(unsafe { link.as_ref() }?.0.watch_socket()))
}

/// 0 once a send failed part way.
///
/// # Safety
/// `link` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_link_intact(link: *const GufoTpLink) -> c_int {
    // SAFETY: the caller guarantees the link.
    gufo_ffi::guard_or(0, || Some(unsafe { link.as_ref() }?.0.intact().into()))
}

export_free! {
    /// Frees a link from `gufo_tp_accept` or `gufo_tp_connect`.
    gufo_tp_link_free(GufoTpLink)
}

// ---- Bulk connection ----

/// The link and keys of a pairing.
type Handles = (Box<dyn Link>, Sealer, Opener);

/// Takes the pairing's handles, also when one is missing.
///
/// # Safety
/// `pairing` holds the handles of one successful pairing, not used or freed
/// afterwards.
unsafe fn take(pairing: *const GufoTpPairing) -> Option<Handles> {
    // SAFETY: the caller guarantees the pairing and hands over each box.
    let (link, sealer, opener) = unsafe {
        let pairing = pairing.as_ref()?;
        (unbox(pairing.link), unbox(pairing.sealer), unbox(pairing.opener))
    };
    Some((link?.0, sealer?.0, opener?.0))
}

/// A bulk connection over `pairing`, whose handles it takes, also when it
/// returns null.
///
/// # Safety
/// `pairing` holds the handles of one successful pairing on the bulk
/// channel, not used or freed afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_new(pairing: *const GufoTpPairing) -> *mut GufoTpBulk {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller hands over the pairing.
        let (link, sealer, opener) = unsafe { take(pairing) }?;
        Some(try_box(GufoTpBulk(BulkSocket::new(link, sealer, opener))))
    })
}

/// Sends a header and its payload as one frame.
///
/// # Safety
/// `bulk` is live, `header` readable, `payload` points to `len` readable
/// bytes, and `error`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_send(
    bulk: *const GufoTpBulk,
    header: *const GufoTpBulkHeader,
    payload: *const u8,
    len: usize,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the connection, header and range.
        let (bulk, header, payload) =
            unsafe { (bulk.as_ref()?, header.as_ref()?, input(payload, len)?) };
        report(bulk.0.send(header, payload), error).map(|()| 1)
    })
}

/// Waits for the next frame and reports its header.
///
/// # Safety
/// `bulk` is live, `header` writable, and `error`'s function accepts its
/// context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_receive_header(
    bulk: *const GufoTpBulk,
    header: *mut GufoTpBulkHeader,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the connection and the output.
        let (bulk, header) = unsafe { (bulk.as_ref()?, header.as_mut()?) };
        *header = report(bulk.0.receive_header(), error)?;
        Some(1)
    })
}

/// Copies out the next `len` bytes of the current frame's payload.
///
/// # Safety
/// `bulk` is live, `data` points to `len` writable bytes, and `error`'s
/// function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_receive_payload(
    bulk: *const GufoTpBulk,
    data: *mut u8,
    len: usize,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the connection and the range.
        let (bulk, data) = unsafe { (bulk.as_ref()?, output(data, len)?) };
        report(bulk.0.receive_payload(data), error).map(|()| 1)
    })
}

/// Wakes both directions; every later send fails.
///
/// # Safety
/// `bulk` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_shut_down(bulk: *const GufoTpBulk) {
    guard((), || {
        // SAFETY: the caller guarantees the connection.
        if let Some(bulk) = unsafe { bulk.as_ref() } {
            bulk.0.shut_down();
        }
    });
}

/// Waits until the peer has every byte sent; 1 when it does within
/// `milliseconds`.
///
/// # Safety
/// `bulk` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_drain(bulk: *const GufoTpBulk, milliseconds: i64) -> c_int {
    guard(0, || {
        let timeout = Duration::from_millis(u64::try_from(milliseconds).unwrap_or(0));
        // SAFETY: the caller guarantees the connection.
        unsafe { bulk.as_ref() }.is_some_and(|bulk| bulk.0.drain(timeout)).into()
    })
}

export_free! {
    /// Ends and frees a connection from `gufo_tp_bulk_new`.
    gufo_tp_bulk_free(GufoTpBulk)
}

// ---- Control channel ----

pub struct GufoTpControl(Arc<ControlChannel>);
pub struct GufoTpBroker(ResponseBroker);

/// Who hears of a peer that went away.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpWatch {
    pub context: *mut c_void,
    pub lost: unsafe extern "C" fn(*mut c_void, GufoTpText),
    pub free: unsafe extern "C" fn(*mut c_void),
}

/// Owns a watch's context until its thread ends.
struct Lost(GufoTpWatch);

// SAFETY: the context is made for the watch's thread, which alone uses it.
unsafe impl Send for Lost {}

impl Lost {
    fn tell(self, reason: &str) {
        // SAFETY: the context is live until `free`, which `drop` calls after.
        unsafe { (self.0.lost)(self.0.context, GufoTpText::new(reason.as_bytes())) }
    }
}

impl Drop for Lost {
    fn drop(&mut self) {
        // SAFETY: this is the context's only owner, and nothing uses it later.
        unsafe { (self.0.free)(self.0.context) }
    }
}

/// A sink's answer: 0 for a value it took.
fn taken(status: c_int) -> bool {
    status == 0
}

/// `rank`'s control channel over `pairing`, whose handles it takes, also when
/// it returns null.
///
/// # Safety
/// `net` lives as long as the process; `pairing` holds the handles of one
/// successful pairing on the control channel, not used or freed afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_new(
    net: *const GufoTpNet,
    pairing: *const GufoTpPairing,
    rank: u32,
) -> *mut GufoTpControl {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller hands over the pairing and guarantees the table.
        let ((link, sealer, opener), net) = unsafe { (take(pairing)?, net.as_ref()?) };
        let channel = ControlChannel::new(net, rank, link, sealer, opener);
        Some(try_box(GufoTpControl(Arc::new(channel))))
    })
}

/// Calls `watch.lost` once if the peer goes away before the handshake.
///
/// # Safety
/// `control` is live; `watch`'s functions accept its context from any thread.
/// The context is freed, also when this fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_watch_peer(
    control: *const GufoTpControl,
    watch: GufoTpWatch,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        let lost = Lost(watch);
        // SAFETY: the caller guarantees the channel.
        let control = unsafe { control.as_ref() }?;
        report(control.0.watch_peer(move |reason| lost.tell(&reason)), error).map(|()| 1)
    })
}

/// Exchanges and compares both ranks' configurations.
///
/// # Safety
/// `control` is live, `config` readable, `decode_rows` writable, and
/// `error`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_handshake(
    control: *const GufoTpControl,
    config: *const GufoTpConfig,
    timeout: i64,
    decode_rows: *mut u32,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees each.
        let (control, config, decode_rows) =
            unsafe { (control.as_ref()?, config.as_ref()?, decode_rows.as_mut()?) };
        *decode_rows = report(control.0.handshake(config, duration(timeout)), error)?.decode_rows;
        Some(1)
    })
}

/// Whether this rank may send a command with `prompt_tokens` tokens now.
///
/// # Safety
/// `control` is live, and `error`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_check_command(
    control: *const GufoTpControl,
    prompt_tokens: usize,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the channel.
        let control = unsafe { control.as_ref() }?;
        report(control.0.check_command(prompt_tokens), error).map(|()| 1)
    })
}

/// Rank 0: sends a command.
///
/// # Safety
/// `control` is live, `command` and its ranges readable, and `error`'s
/// function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_send_command(
    control: *const GufoTpControl,
    command: *const GufoTpCommand,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the channel, the command and its
        // ranges.
        let (control, command) = unsafe { (control.as_ref()?, command_from_c(command.as_ref()?)?) };
        report(control.0.send_command(&command), error).map(|()| 1)
    })
}

/// Rank 1: waits for the next command and hands it to `accept`. When that
/// returns nonzero, this fails without an error of its own.
///
/// # Safety
/// `control` is live, and each sink's function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_receive_command(
    control: *const GufoTpControl,
    accept: GufoTpCommandSink,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the channel.
        let control = unsafe { control.as_ref() }?;
        let deliver = accept.accept?;
        let received = control.0.receive_command(|command| {
            let mut tools = Vec::new();
            let view = command_to_c(command, &mut tools);
            // SAFETY: the view borrows `command` and `tools`, which live
            // across the call.
            taken(unsafe { deliver(accept.context, &raw const view) })
        });
        report(received, error).map(|()| 1)
    })
}

/// Rank 1: sends a response.
///
/// # Safety
/// `control` is live, `response` and its ranges readable, and `error`'s
/// function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_send_response(
    control: *const GufoTpControl,
    response: *const GufoTpResponse,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the channel, the response and its
        // ranges.
        let (control, response) =
            unsafe { (control.as_ref()?, response_from_c(response.as_ref()?)?) };
        report(control.0.send_response(&response), error).map(|()| 1)
    })
}

/// Rank 0: as `gufo_tp_control_receive_command`, for the next response.
///
/// # Safety
/// As `gufo_tp_control_receive_command`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_receive_response(
    control: *const GufoTpControl,
    accept: GufoTpResponseSink,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the channel.
        let control = unsafe { control.as_ref() }?;
        let deliver = accept.accept?;
        let received = control.0.receive_response(|response| {
            let view = response_to_c(response);
            // SAFETY: the view borrows `response`, which lives across the call.
            taken(unsafe { deliver(accept.context, &raw const view) })
        });
        report(received, error).map(|()| 1)
    })
}

/// Ends the channel, from any thread: every wait and later call fails.
///
/// # Safety
/// `control` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_interrupt(control: *const GufoTpControl) {
    guard((), || {
        // SAFETY: the caller guarantees the channel.
        if let Some(control) = unsafe { control.as_ref() } {
            control.0.interrupt();
        }
    });
}

export_free! {
    /// Lets go of a channel from `gufo_tp_control_new`, which ends once no
    /// broker holds it.
    gufo_tp_control_free(GufoTpControl)
}

// ---- Response broker ----

/// Rank 0's response broker over `control`, which it keeps; routes at most
/// `capacity` results at once.
///
/// # Safety
/// `control` is live, and `error`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_new(
    control: *const GufoTpControl,
    capacity: usize,
    error: GufoTpSink,
) -> *mut GufoTpBroker {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees the channel.
        let control = unsafe { control.as_ref() }?;
        let broker = report(ResponseBroker::new(Arc::clone(&control.0), capacity), error)?;
        Some(try_box(GufoTpBroker(broker)))
    })
}

/// Awaits instruction `index`'s acknowledgement; sequence 0 is no request's.
///
/// # Safety
/// `broker` is live, and `error`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_register_instruction(
    broker: *const GufoTpBroker,
    sequence: u64,
    index: u64,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let broker = unsafe { broker.as_ref() }?;
        report(broker.0.register_instruction(sequence, index), error).map(|()| 1)
    })
}

/// Waits for the awaited acknowledgement; rank 1's refusal is the error.
///
/// # Safety
/// As `gufo_tp_broker_register_instruction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_wait_for_instruction(
    broker: *const GufoTpBroker,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let broker = unsafe { broker.as_ref() }?;
        report(broker.0.wait_for_instruction(), error).map(|()| 1)
    })
}

/// Withdraws the acknowledgement of an instruction that was never sent.
///
/// # Safety
/// As `gufo_tp_broker_register_instruction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_cancel_instruction(
    broker: *const GufoTpBroker,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let broker = unsafe { broker.as_ref() }?;
        report(broker.0.cancel_instruction(), error).map(|()| 1)
    })
}

/// Awaits the result of request `sequence`.
///
/// # Safety
/// As `gufo_tp_broker_register_instruction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_register_response(
    broker: *const GufoTpBroker,
    sequence: u64,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let broker = unsafe { broker.as_ref() }?;
        report(broker.0.register_response(sequence), error).map(|()| 1)
    })
}

/// Withdraws the result of a request that was never sent.
///
/// # Safety
/// As `gufo_tp_broker_register_instruction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_cancel_response(
    broker: *const GufoTpBroker,
    sequence: u64,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let broker = unsafe { broker.as_ref() }?;
        report(broker.0.cancel_response(sequence), error).map(|()| 1)
    })
}

/// Waits for the result of request `sequence` and hands it to `accept`.
///
/// # Safety
/// `broker` is live, and each sink's function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_wait_for_response(
    broker: *const GufoTpBroker,
    sequence: u64,
    accept: GufoTpResponseSink,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let broker = unsafe { broker.as_ref() }?;
        let deliver = accept.accept?;
        let reply = report(broker.0.wait_for_response(sequence), error)?;
        let view = response_to_c(&reply.response());
        // SAFETY: the view borrows `reply`, which lives across the call.
        taken(unsafe { deliver(accept.context, &raw const view) }).then_some(1)
    })
}

/// Ends the broker and its channel over `reason`, and waits for its reader.
///
/// # Safety
/// `broker` is live and `reason` readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_fail_all(broker: *const GufoTpBroker, reason: GufoTpText) {
    guard((), || {
        // SAFETY: the caller guarantees the broker and the text.
        if let Some(broker) = unsafe { broker.as_ref() } {
            // SAFETY: as above.
            let reason = unsafe { reason.str_lossy() }.unwrap_or_default();
            broker.0.fail_all(reason.into_owned());
        }
    });
}

/// 1 after handing over why the broker stopped, 0 while it works.
///
/// # Safety
/// `broker` is live, and `reason`'s function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_broker_failure(
    broker: *const GufoTpBroker,
    reason: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees the broker.
        let failure = unsafe { broker.as_ref() }?.0.failure()?;
        let _ = reason.send(failure.as_bytes());
        Some(1)
    })
}

export_free! {
    /// Ends and frees a broker from `gufo_tp_broker_new`.
    gufo_tp_broker_free(GufoTpBroker)
}
