//! The C interface; see include/gufo/tp_pair.h.
#![allow(unsafe_code)]

use crate::Result;
use crate::broker::ResponseBroker;
use crate::bulk::BulkSocket;
use crate::control::ControlChannel;
use crate::decision::{Choice, decide};
use crate::link::Link;
use crate::net::{Failure, NO_SOCKET, Net, Socket, Wait};
use crate::pairing::{self, Hooks, Pairing, Settings, UnconnectedLink};
use crate::ranks::{Devices, RankSettings, bulk_socket, pair_ranks, split_address};
use gufo_ffi::{export_free, free_box, guard, input, output, try_box};
use gufo_tp_wire::abi::{
    GufoTpBulkHeader, GufoTpCommand, GufoTpConfig, GufoTpLinkInfo, GufoTpResponse, GufoTpText,
};
use gufo_tp_wire::frame::{Opener, Sealer};
use gufo_tp_wire::handshake::Channel;
use gufo_tp_wire::transport::{Decision, Device, Offer, Transport};
use gufo_tp_wire::{
    GufoTpCommandSink, GufoTpResponseSink, GufoTpSink, command_from_c, command_to_c,
    response_from_c, response_to_c,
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
    pub info: unsafe extern "C" fn(GufoTpText),
}

/// A paired connection.
pub struct GufoTpPairing(Pairing);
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

/// `GufoTpHooks`' `prepare_rdma`. The link is written only on success.
type PrepareFn = unsafe extern "C" fn(
    *mut c_void,
    GufoTpText,
    i64,
    *mut GufoTpLinkInfo,
    *mut GufoTpForeignLink,
    GufoTpSink,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpHooks {
    pub context: *mut c_void,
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
    pub rdma: u8,
    pub rdma_device: GufoTpText,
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

    fn info(&self, message: &str) {
        // SAFETY: see above.
        unsafe { (self.info)(GufoTpText::new(message.as_bytes())) }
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

impl Hooks for GufoTpHooks {
    fn settles(&self) -> bool {
        false
    }

    fn settle(
        &self,
        _: Box<dyn Link>,
        sealer: Sealer,
        opener: Opener,
    ) -> Result<(Option<Vec<u8>>, Sealer, Opener)> {
        Ok((None, sealer, opener))
    }

    fn prepare_rdma(
        &self,
        device: &[u8],
        socket: Socket,
    ) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)> {
        let mut local = GufoTpLinkInfo::default();
        let mut link = std::mem::MaybeUninit::<GufoTpForeignLink>::uninit();
        // SAFETY: the hook gets its own context and writable outputs.
        checked(|error| unsafe {
            (self.prepare_rdma)(
                self.context,
                GufoTpText::new(device),
                socket,
                &raw mut local,
                link.as_mut_ptr(),
                error,
            )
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
        rdma_device: if c.rdma != 0 { Some(text(c.rdma_device)?.to_vec()) } else { None },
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
/// listening socket, which this call closes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_accept(
    net: *const GufoTpNet,
    options: *const GufoTpPairOptions,
    hooks: GufoTpHooks,
    channel: u8,
    listener: i64,
    error: GufoTpSink,
) -> *mut GufoTpPairing {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees each, and the options' ranges.
        let (net, settings) =
            unsafe { (net.as_ref()?, options.as_ref().and_then(|c| settings(c))?) };
        let channel = Channel::from_u8(channel)?;
        let paired = pairing::accept(net, &settings, &hooks, channel, listener);
        report(paired, error).map(|pairing| try_box(GufoTpPairing(pairing)))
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
    error: GufoTpSink,
) -> *mut GufoTpPairing {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees each, and the options' ranges.
        let (net, settings) =
            unsafe { (net.as_ref()?, options.as_ref().and_then(|c| settings(c))?) };
        let channel = Channel::from_u8(channel)?;
        let paired = pairing::connect(net, &settings, &hooks, channel);
        report(paired, error).map(|pairing| try_box(GufoTpPairing(pairing)))
    })
}

/// The port rank 0 listened on; 0 for rank 1.
///
/// # Safety
/// `pairing` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_pairing_port(pairing: *const GufoTpPairing) -> u16 {
    // SAFETY: the caller guarantees the pairing.
    gufo_ffi::guard_or(0, || Some(unsafe { pairing.as_ref() }?.0.port))
}

export_free! {
    /// Closes and frees a pairing that no channel took.
    gufo_tp_pairing_free(GufoTpPairing)
}

// ---- Bulk connection ----

/// Takes a pairing out of the box `try_box` made for it.
///
/// # Safety
/// `pairing` is null or came from `gufo_tp_accept` or `gufo_tp_connect`, and
/// is not used afterwards.
unsafe fn take(pairing: *mut GufoTpPairing) -> Option<Pairing> {
    // SAFETY: the caller hands over a live box.
    (!pairing.is_null()).then(|| unsafe { Box::from_raw(pairing) }.0)
}

/// A bulk connection over `pairing`, which it takes, also when it returns
/// null.
///
/// # Safety
/// `pairing` came from a successful pairing on the bulk channel, and is not
/// used or freed afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_new(pairing: *mut GufoTpPairing) -> *mut GufoTpBulk {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller hands over the pairing.
        let pairing = unsafe { take(pairing) }?;
        Some(try_box(GufoTpBulk(bulk_socket(pairing))))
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

/// Bounds each later receive; 0 waits without a limit.
///
/// # Safety
/// `bulk` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_set_receive_timeout(
    bulk: *const GufoTpBulk,
    milliseconds: i64,
) {
    guard((), || {
        // SAFETY: the caller guarantees the connection.
        if let Some(bulk) = unsafe { bulk.as_ref() } {
            bulk.0.set_receive_timeout(duration(milliseconds));
        }
    });
}

/// The TCP connection that reports a lost peer.
///
/// # Safety
/// `bulk` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_bulk_watch_socket(bulk: *const GufoTpBulk) -> i64 {
    // SAFETY: the caller guarantees the connection.
    gufo_ffi::guard_or(NO_SOCKET, || Some(unsafe { bulk.as_ref() }?.0.watch_socket()))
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

/// `rank`'s control channel over `pairing`, which it takes, also when it
/// returns null.
///
/// # Safety
/// `net` lives as long as the process; `pairing` came from a successful
/// pairing on the control channel, and is not used or freed afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_control_new(
    net: *const GufoTpNet,
    pairing: *mut GufoTpPairing,
    rank: u32,
) -> *mut GufoTpControl {
    gufo_ffi::guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller hands over the pairing and guarantees the table.
        let (pairing, net) = unsafe { (take(pairing)?, net.as_ref()?) };
        let channel = ControlChannel::new(net, rank, pairing.link, pairing.sealer, pairing.opener);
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

// ---- A rank's three connections ----

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpDevice {
    pub name: GufoTpText,
    pub node_desc: GufoTpText,
    pub active: u8,
}

/// What a rank brings to the choice of the transport.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpOffer {
    pub rdma_device: GufoTpText,
    pub devices_error: GufoTpText,
    pub devices: *const GufoTpDevice,
    pub device_count: usize,
    pub transport: u8,
}

/// Rank 0's choice of the transport.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpDecision {
    pub rdma_device0: GufoTpText,
    pub rdma_device1: GufoTpText,
    pub text: GufoTpText,
    pub transport: u8,
    pub by_cable: u8,
    pub failed: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpOfferSink {
    pub context: *mut c_void,
    pub accept: Option<unsafe extern "C" fn(*mut c_void, *const GufoTpOffer) -> c_int>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpDecisionSink {
    pub context: *mut c_void,
    pub accept: Option<unsafe extern "C" fn(*mut c_void, *const GufoTpDecision) -> c_int>,
}

/// Writes the devices of rank 0 and of rank 1, and whether a cable chose them.
pub type GufoTpSelect = unsafe extern "C" fn(
    *const GufoTpOffer,
    *const GufoTpOffer,
    GufoTpSink,
    GufoTpSink,
    *mut u8,
    GufoTpSink,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpDevices {
    pub hooks: GufoTpHooks,
    pub list: unsafe extern "C" fn(*mut c_void, GufoTpOfferSink),
    pub select: GufoTpSelect,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpRankOptions {
    pub bind: GufoTpText,
    pub peer: GufoTpText,
    pub token: GufoTpText,
    pub rdma_device: GufoTpText,
    pub pair_timeout: i64,
    pub proof_timeout: i64,
    pub send_timeout: i64,
    pub rank: u32,
    pub world_size: u32,
    pub transport: u8,
}

/// A rank whose connections to its peer are paired.
#[repr(C)]
pub struct GufoTpRanks {
    pub control: *mut GufoTpControl,
    pub bulk: *mut GufoTpBulk,
    pub bootstrap: *mut GufoTpBulk,
    pub port: u16,
}

const TRANSPORT_TCP: u8 = 1;
const TRANSPORT_RDMA: u8 = 2;

fn transport_from_c(code: u8) -> Option<Option<Transport>> {
    match code {
        0 => Some(None),
        TRANSPORT_TCP => Some(Some(Transport::Tcp)),
        TRANSPORT_RDMA => Some(Some(Transport::Rdma)),
        _ => None,
    }
}

fn transport_to_c(transport: Option<Transport>) -> u8 {
    match transport {
        None => 0,
        Some(Transport::Tcp) => TRANSPORT_TCP,
        Some(Transport::Rdma) => TRANSPORT_RDMA,
    }
}

/// # Safety
/// Every range in `c` is valid for the call.
unsafe fn offer_from_c(c: &GufoTpOffer) -> Option<Offer> {
    // SAFETY: the caller guarantees each range.
    let text = |text: GufoTpText| Some(unsafe { text.get() }?.to_vec());
    // SAFETY: as above.
    let devices = unsafe { input(c.devices, c.device_count) }?;
    Some(Offer {
        transport: transport_from_c(c.transport)?,
        rdma_device: text(c.rdma_device)?,
        devices_error: text(c.devices_error)?,
        devices: devices
            .iter()
            .map(|device| {
                Some(Device {
                    name: text(device.name)?,
                    node_desc: text(device.node_desc)?,
                    active: device.active != 0,
                })
            })
            .collect::<Option<_>>()?,
    })
}

/// The C view of `offer`; `devices` keeps what it points to.
fn offer_to_c(offer: &Offer, devices: &mut Vec<GufoTpDevice>) -> GufoTpOffer {
    devices.extend(offer.devices.iter().map(|device| GufoTpDevice {
        name: GufoTpText::new(&device.name),
        node_desc: GufoTpText::new(&device.node_desc),
        active: device.active.into(),
    }));
    GufoTpOffer {
        rdma_device: GufoTpText::new(&offer.rdma_device),
        devices_error: GufoTpText::new(&offer.devices_error),
        devices: devices.as_ptr(),
        device_count: devices.len(),
        transport: transport_to_c(offer.transport),
    }
}

fn selected(select: GufoTpSelect, rank0: &Offer, rank1: &Offer) -> Result<Choice> {
    let (mut devices0, mut devices1) = (Vec::new(), Vec::new());
    let (view0, view1) = (offer_to_c(rank0, &mut devices0), offer_to_c(rank1, &mut devices1));
    let mut by_cable = 0;
    let ((chosen, second), first) = with_text(|first| {
        with_text(|second| {
            checked(|why| {
                let by_cable = &raw mut by_cable;
                // SAFETY: the views borrow the offers, which live across the
                // call, and `by_cable` is writable.
                unsafe { select(&raw const view0, &raw const view1, first, second, by_cable, why) }
            })
        })
    });
    chosen.map(|()| Choice {
        device: [first.into_bytes(), second.into_bytes()],
        by_cable: by_cable != 0,
    })
}

fn deliver(decision: &Decision, accept: GufoTpDecisionSink) -> Option<()> {
    let view = GufoTpDecision {
        rdma_device0: GufoTpText::new(&decision.rdma_device[0]),
        rdma_device1: GufoTpText::new(&decision.rdma_device[1]),
        text: GufoTpText::new(&decision.text),
        transport: transport_to_c(Some(decision.transport)),
        by_cable: decision.by_cable.into(),
        failed: decision.failed.into(),
    };
    // SAFETY: the view borrows `decision`, which lives across the call.
    taken(unsafe { accept.accept?(accept.context, &raw const view) }).then_some(())
}

/// Rank 0's choice for both ranks' offers.
///
/// # Safety
/// Both offers and their ranges are readable, and `select` and `accept`'s
/// function follow the header's contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_decide(
    rank0: *const GufoTpOffer,
    rank1: *const GufoTpOffer,
    select: GufoTpSelect,
    accept: GufoTpDecisionSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees both offers and their ranges.
        let (rank0, rank1) =
            unsafe { (offer_from_c(rank0.as_ref()?)?, offer_from_c(rank1.as_ref()?)?) };
        let decision = decide(&rank0, &rank1, |zero, one| selected(select, zero, one));
        deliver(&decision, accept).map(|()| 1)
    })
}

/// Splits `HOST:PORT`; `host` borrows from `text`. 0 when a part is missing.
///
/// # Safety
/// `text` is readable, and `host` and `port` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_split_address(
    text: GufoTpText,
    host: *mut GufoTpText,
    port: *mut u16,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees each.
        let (text, host, port) = unsafe { (text.get()?, host.as_mut()?, port.as_mut()?) };
        let (name, number) = split_address(text)?;
        (*host, *port) = (GufoTpText::new(name), number);
        Some(1)
    })
}

unsafe extern "C" fn add_devices(context: *mut c_void, listed: *const GufoTpOffer) -> c_int {
    guard(1, || {
        // SAFETY: `list` passes the `Offer` that `Devices::list` borrows, and
        // the callback an offer whose ranges are valid for the call.
        let (offer, listed) = unsafe {
            let Some(offer) = context.cast::<Offer>().as_mut() else { return 1 };
            let Some(listed) = listed.as_ref().and_then(|c| offer_from_c(c)) else { return 1 };
            (offer, listed)
        };
        (offer.devices, offer.devices_error) = (listed.devices, listed.devices_error);
        0
    })
}

impl Devices for GufoTpDevices {
    fn list(&self, offer: &mut Offer) {
        let sink = GufoTpOfferSink { context: (&raw mut *offer).cast(), accept: Some(add_devices) };
        // SAFETY: the callback gets its own context and a sink for the call.
        unsafe { (self.list)(self.hooks.context, sink) }
    }

    fn select(&self, rank0: &Offer, rank1: &Offer) -> Result<Choice> {
        selected(self.select, rank0, rank1)
    }

    fn prepare_rdma(
        &self,
        device: &[u8],
        socket: Socket,
    ) -> Result<(GufoTpLinkInfo, Box<dyn UnconnectedLink>)> {
        self.hooks.prepare_rdma(device, socket)
    }
}

/// Pairs this rank's three connections with its peer.
///
/// # Safety
/// `net` lives as long as the process, `options` and its ranges for the call;
/// `devices`' functions follow the header's contract, `out` is writable, and
/// each sink's function accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_pair_ranks(
    net: *const GufoTpNet,
    options: *const GufoTpRankOptions,
    devices: GufoTpDevices,
    out: *mut GufoTpRanks,
    accept: GufoTpDecisionSink,
    error: GufoTpSink,
) -> c_int {
    gufo_ffi::guard_or(0, || {
        // SAFETY: the caller guarantees each.
        let (net, c, out) = unsafe { (net.as_ref()?, options.as_ref()?, out.as_mut()?) };
        // SAFETY: the caller guarantees the options' ranges.
        let text = |text: GufoTpText| unsafe { text.get() };
        let settings = RankSettings {
            rank: c.rank,
            world_size: c.world_size,
            bind: text(c.bind)?,
            peer: text(c.peer)?,
            token: text(c.token)?,
            transport: transport_from_c(c.transport)?,
            rdma_device: text(c.rdma_device)?,
            pair_timeout: duration(c.pair_timeout),
            proof_timeout: duration(c.proof_timeout),
            send_timeout: duration(c.send_timeout),
        };
        let ranks = report(pair_ranks(net, &settings, &devices), error)?;
        deliver(&ranks.decision, accept)?;
        let made = GufoTpRanks {
            control: try_box(GufoTpControl(ranks.control)),
            bulk: try_box(GufoTpBulk(ranks.bulk)),
            bootstrap: try_box(GufoTpBulk(ranks.bootstrap)),
            port: ranks.port,
        };
        if made.control.is_null() || made.bulk.is_null() || made.bootstrap.is_null() {
            // SAFETY: each is null or a box this call made and nobody saw.
            unsafe {
                free_box(made.control);
                free_box(made.bulk);
                free_box(made.bootstrap);
            }
            return report(Err(NO_MEMORY.to_owned()), error);
        }
        *out = made;
        Some(1)
    })
}
