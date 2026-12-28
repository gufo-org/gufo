//! Requests of a runner that answers several in one call.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// How a request left the queue.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome<R> {
    Answered(R),
    /// It was cancelled when its turn came.
    Cancelled,
    /// Its batch ended without an answer for it.
    Lost,
}

enum Place<T, R> {
    Waiting,
    /// The request in front asks whether this one still wants an answer.
    Asked,
    Joined,
    /// This thread runs the batch.
    Leads(Vec<Arc<Request<T, R>>>),
    Running,
    Left(Outcome<R>),
    /// Its thread has taken the outcome.
    Gone,
}

/// A request in the queue. `place` changes under the queue's lock only.
struct Request<T, R> {
    value: T,
    place: Mutex<Place<T, R>>,
}

impl<T, R> Request<T, R> {
    fn put(&self, place: Place<T, R>) -> Place<T, R> {
        let mut held = self.place.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *held, place)
    }

    fn is(&self, test: impl FnOnce(&Place<T, R>) -> bool) -> bool {
        test(&self.place.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

struct Queue<T, R> {
    waiting: VecDeque<Arc<Request<T, R>>>,
    running: bool,
}

/// The queue: first come, first served, one batch at a time. A request never
/// waits for company: a batch takes what waits when the runner is free.
pub struct Batches<T, R> {
    queue: Mutex<Queue<T, R>>,
    changed: Condvar,
}

impl<T, R> Default for Batches<T, R> {
    fn default() -> Self {
        let queue = Queue { waiting: VecDeque::new(), running: false };
        Self { queue: Mutex::new(queue), changed: Condvar::new() }
    }
}

/// Ends a batch, also when its runner panics.
struct Batch<'a, T, R> {
    owner: &'a Batches<T, R>,
    members: Vec<Arc<Request<T, R>>>,
    /// How many of them the runner took; the others wait again, in front.
    taken: usize,
}

impl<T, R> Drop for Batch<'_, T, R> {
    fn drop(&mut self) {
        let mut queue = self.owner.lock();
        for (index, member) in self.members.iter().enumerate().rev() {
            if !member.is(|place| matches!(place, Place::Running)) {
                continue;
            }
            if index < self.taken {
                member.put(Place::Left(Outcome::Lost));
            } else {
                member.put(Place::Waiting);
                queue.waiting.push_front(Arc::clone(member));
            }
        }
        queue.running = false;
        drop(queue);
        self.owner.changed.notify_all();
    }
}

impl<T: Copy, R> Batches<T, R> {
    /// Answers `value` in a batch of at most `most` requests. One of their
    /// threads calls `decide` with the values, oldest first. It reports each
    /// answer with its index, and that request returns at once; it returns how
    /// many requests it took, and the others wait again. `cancelled` is asked
    /// when the turn comes.
    pub fn run(
        &self,
        most: usize,
        value: T,
        cancelled: impl Fn() -> bool,
        decide: impl Fn(&[T], &mut dyn FnMut(usize, R)) -> usize,
    ) -> Outcome<R> {
        let own = Arc::new(Request { value, place: Mutex::new(Place::Waiting) });
        let mut queue = self.lock();
        queue.waiting.push_back(Arc::clone(&own));
        loop {
            let front = queue.waiting.front().is_some_and(|front| Arc::ptr_eq(front, &own));
            match own.put(Place::Running) {
                Place::Left(outcome) => {
                    // Its batch may still run and must not queue it again.
                    own.put(Place::Gone);
                    return outcome;
                }
                Place::Leads(members) => {
                    drop(queue);
                    self.lead(members, &decide);
                    queue = self.lock();
                }
                Place::Asked => {
                    if cancelled() {
                        queue.waiting.retain(|other| !Arc::ptr_eq(other, &own));
                        own.put(Place::Left(Outcome::Cancelled));
                    } else {
                        own.put(Place::Joined);
                    }
                    self.changed.notify_all();
                }
                Place::Waiting if front && !queue.running => {
                    if cancelled() {
                        queue.waiting.pop_front();
                        self.changed.notify_all();
                        return Outcome::Cancelled;
                    }
                    queue.running = true;
                    queue = self.gather(queue, most);
                }
                place => {
                    own.put(place);
                    queue = self.wait(queue);
                }
            }
        }
    }

    fn lead(
        &self,
        members: Vec<Arc<Request<T, R>>>,
        decide: &impl Fn(&[T], &mut dyn FnMut(usize, R)) -> usize,
    ) {
        let values: Vec<T> = members.iter().map(|member| member.value).collect();
        // A panic loses the whole batch.
        let mut batch = Batch { owner: self, taken: members.len(), members };
        let members = &batch.members;
        let taken = decide(&values, &mut |index, answer| {
            let _queue = self.lock();
            if let Some(member) = members.get(index)
                && member.is(|place| matches!(place, Place::Running))
            {
                member.put(Place::Left(Outcome::Answered(answer)));
                self.changed.notify_all();
            }
        });
        batch.taken = taken.max(1);
    }

    /// Takes the request in front and those behind it that still want an
    /// answer. The youngest leads: a runner answers oldest first, so no
    /// other request waits for the end of the batch.
    fn gather<'a>(
        &'a self,
        mut queue: MutexGuard<'a, Queue<T, R>>,
        most: usize,
    ) -> MutexGuard<'a, Queue<T, R>> {
        let mut members: Vec<_> = queue.waiting.pop_front().into_iter().collect();
        while members.len() < most {
            let Some(next) = queue.waiting.front().map(Arc::clone) else { break };
            next.put(Place::Asked);
            self.changed.notify_all();
            while next.is(|place| matches!(place, Place::Asked)) {
                queue = self.wait(queue);
            }
            if next.is(|place| matches!(place, Place::Joined)) {
                queue.waiting.pop_front();
                next.put(Place::Running);
                members.push(next);
            }
        }
        if let Some(leader) = members.last().map(Arc::clone) {
            leader.put(Place::Leads(members));
        }
        self.changed.notify_all();
        queue
    }

    fn wait<'a>(&self, queue: MutexGuard<'a, Queue<T, R>>) -> MutexGuard<'a, Queue<T, R>> {
        self.changed.wait(queue).unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T, R> Batches<T, R> {
    /// The requests that wait for their turn.
    #[cfg(test)]
    pub fn waiting(&self) -> usize {
        self.lock().waiting.len()
    }

    fn lock(&self) -> MutexGuard<'_, Queue<T, R>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
