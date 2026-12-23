//! Reporting a peer that goes away while this rank loads its model.

use crate::Result;
use crate::net::{Net, Socket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

/// How long one look at the connection waits, and so how long `stop` may.
const LOOK_MILLISECONDS: i32 = 100;

pub struct Watch {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}

impl Watch {
    /// Calls `on_lost` once if the peer closes `socket` or its connection
    /// fails before `stop`. The peer's configuration may arrive meanwhile and
    /// stays queued. The thread owns all it uses, so `on_lost` may release the
    /// channel; `stop` must come before the socket closes.
    pub fn start(
        net: &'static dyn Net,
        socket: Socket,
        on_lost: impl FnOnce(String) + Send + 'static,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let look = move || {
            while !stopped.load(Ordering::Acquire) {
                let Some(reason) = net.peer_closed(socket, LOOK_MILLISECONDS) else { continue };
                if !stopped.load(Ordering::Acquire) {
                    on_lost(format!("TP control peer went away before the handshake: {reason}"));
                }
                return;
            }
        };
        let thread = thread::Builder::new()
            .spawn(look)
            .map_err(|error| format!("TP peer watch cannot start: {error}"))?;
        Ok(Self { stop, thread })
    }

    /// Set once the watch is told to stop.
    #[cfg(test)]
    pub fn stopping(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Ends the watch: `on_lost` is not called after this returns. Called
    /// from `on_lost` itself, it lets the thread end on its own.
    pub fn stop(self) {
        self.stop.store(true, Ordering::Release);
        if self.thread.thread().id() != thread::current().id() {
            // A panic in the watch has nothing left to stop.
            let _ = self.thread.join();
        }
    }
}
