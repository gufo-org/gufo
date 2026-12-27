//! Text on its way from a client to the runner that speaks it.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// What a reader of a [`TextQueue`] gets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    Text(String),
    /// Nothing came in time.
    Waiting,
    End,
    Cancelled,
}

/// The text of one utterance, from the thread that reads the socket to the
/// thread that speaks. The speech protocol bounds an utterance's text, which
/// bounds the queue.
#[derive(Debug, Default)]
pub struct TextQueue {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Debug, Default)]
struct State {
    texts: VecDeque<String>,
    finished: bool,
    cancelled: bool,
}

impl TextQueue {
    pub fn push(&self, text: &str) {
        let mut state = self.lock();
        if text.is_empty() || state.finished || state.cancelled {
            return;
        }
        state.texts.push_back(text.to_owned());
        drop(state);
        self.changed.notify_one();
    }

    /// No more text comes; the reader still gets what is queued.
    pub fn finish(&self) {
        self.lock().finished = true;
        self.changed.notify_all();
    }

    /// The reader stops at once.
    pub fn cancel(&self) {
        self.lock().cancelled = true;
        self.changed.notify_all();
    }

    pub fn is_cancelled(&self) -> bool {
        self.lock().cancelled
    }

    /// Whether words are queued that nobody read.
    pub fn holds_words(&self) -> bool {
        self.lock().texts.iter().any(|text| has_words(text))
    }

    /// Waits at most `wait` for the next text.
    pub fn pull(&self, wait: Duration) -> Input {
        let (mut state, _) = self
            .changed
            .wait_timeout_while(self.lock(), wait, |state| {
                state.texts.is_empty() && !state.finished && !state.cancelled
            })
            .unwrap_or_else(PoisonError::into_inner);
        if state.cancelled {
            return Input::Cancelled;
        }
        match state.texts.pop_front() {
            Some(text) => Input::Text(text),
            None if state.finished => Input::End,
            None => Input::Waiting,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Whether `text` holds more than JSON whitespace.
pub fn has_words(text: &str) -> bool {
    text.bytes().any(|byte| !matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: Duration = Duration::ZERO;
    const LONG: Duration = Duration::from_secs(20);

    #[test]
    fn a_reader_gets_queued_text_before_the_end() {
        let queue = TextQueue::default();
        assert_eq!(queue.pull(NOW), Input::Waiting);
        queue.push("one ");
        queue.push("");
        queue.push("two");
        queue.finish();
        queue.push("late");
        assert_eq!(queue.pull(NOW), Input::Text("one ".into()));
        assert_eq!(queue.pull(NOW), Input::Text("two".into()));
        assert_eq!(queue.pull(LONG), Input::End);
    }

    #[test]
    fn cancelling_drops_queued_text() {
        let queue = TextQueue::default();
        queue.push("one");
        queue.cancel();
        assert_eq!(queue.pull(LONG), Input::Cancelled);
        queue.finish();
        assert_eq!(queue.pull(LONG), Input::Cancelled);
    }

    #[test]
    fn whitespace_is_not_words() {
        let queue = TextQueue::default();
        queue.push(" \t\r\n");
        assert!(!queue.holds_words());
        queue.push("a");
        assert!(queue.holds_words());
    }

    #[test]
    fn a_change_wakes_a_waiting_reader() {
        type Change = fn(&TextQueue);
        let changes: [(Change, Input); 3] = [
            (|queue| queue.push("text"), Input::Text("text".into())),
            (TextQueue::finish, Input::End),
            (TextQueue::cancel, Input::Cancelled),
        ];
        for (change, expected) in changes {
            let queue = TextQueue::default();
            let started = std::time::Instant::now();
            std::thread::scope(|scope| {
                let reader = scope.spawn(|| queue.pull(LONG));
                std::thread::sleep(Duration::from_millis(5));
                change(&queue);
                assert_eq!(reader.join().expect("reader"), expected);
            });
            assert!(started.elapsed() < LONG / 2);
        }
    }
}
