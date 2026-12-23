//! The sockets this crate uses, all of them through src/platform/os/net.hpp.

/// A socket as the operating system names it, or `NO_SOCKET`.
pub type Socket = i64;
pub const NO_SOCKET: Socket = -1;

/// What a failed send or receive ran into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    Interrupted,
    TimedOut,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wait {
    Ready,
    TimedOut,
    Failed,
}

/// Socket calls. Timeouts are in milliseconds; 0 waits without a limit.
pub trait Net: Send + Sync {
    fn send(&self, socket: Socket, bytes: &[u8]) -> Result<usize, Failure>;
    /// 0 once the peer closed.
    fn receive(&self, socket: Socket, bytes: &mut [u8]) -> Result<usize, Failure>;
    /// The last failure on this thread, as `operation: reason`.
    fn error_text(&self, operation: &str) -> String;
    fn set_timeouts(&self, socket: Socket, milliseconds: i32);
    fn set_receive_timeout(&self, socket: Socket, milliseconds: i32);
    /// Stops both directions and wakes the calls that wait on them.
    fn shut_down(&self, socket: Socket);
    fn close(&self, socket: Socket);
    fn listen(&self, address: &[u8], port: u16, backlog: i32) -> crate::Result<Socket>;
    fn local_port(&self, listener: Socket) -> u16;
    fn wait_readable(&self, socket: Socket, milliseconds: i32) -> Wait;
    /// Waits for the peer to close or reset the connection, without taking
    /// bytes that arrive; returns how it ended.
    fn peer_closed(&self, socket: Socket, milliseconds: i32) -> Option<String>;
    /// A pending connection, or `NO_SOCKET`.
    fn accept(&self, listener: Socket) -> Socket;
    fn connect(&self, host: &[u8], port: u16, milliseconds: i32) -> crate::Result<Socket>;
    /// Sets the buffers and the keepalive of a connection of the pair.
    fn configure(&self, socket: Socket);
    /// Fills `bytes` from the system's secure source.
    fn random(&self, bytes: &mut [u8]) -> bool;
    /// Writes a warning to the server log.
    fn warn(&self, message: &str);
    fn info(&self, message: &str);
}

/// Closes its socket unless it was handed on.
pub struct Owned<'a> {
    net: &'a dyn Net,
    socket: Socket,
}

impl<'a> Owned<'a> {
    pub fn new(net: &'a dyn Net, socket: Socket) -> Self {
        Self { net, socket }
    }

    pub fn get(&self) -> Socket {
        self.socket
    }

    pub fn hand_on(mut self) -> Socket {
        std::mem::replace(&mut self.socket, NO_SOCKET)
    }
}

impl Drop for Owned<'_> {
    fn drop(&mut self) {
        if self.socket != NO_SOCKET {
            self.net.close(self.socket);
        }
    }
}
