//! Requests waiting for a session, in turn over their clients.

use crate::request::Job;
use gufo_metrics::Value;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The queued requests of one client; never empty.
type Client = VecDeque<Box<Job>>;

pub struct Queue {
    clients: VecDeque<Client>,
    /// Changes only under the queue's lock.
    count: Arc<AtomicUsize>,
    pub stopping: bool,
    /// The process-wide count, to which other schedulers add theirs.
    deferred: &'static Value,
}

fn client_id(client: &Client) -> &str {
    client.front().map_or("", |job| &job.request.options.client_id)
}

impl Queue {
    pub fn new(count: Arc<AtomicUsize>, deferred: &'static Value) -> Self {
        Self { clients: VecDeque::new(), count, stopping: false, deferred }
    }

    pub fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn client_len(&self, id: &str) -> usize {
        self.clients.iter().find(|client| client_id(client) == id).map_or(0, VecDeque::len)
    }

    fn removed(&mut self, count: usize) {
        self.count.fetch_sub(count, Ordering::Release);
        self.deferred.add_i64(-i64::try_from(count).unwrap_or(0));
    }

    pub fn push(&mut self, job: Box<Job>) {
        let id = &job.request.options.client_id;
        match self.clients.iter_mut().find(|client| client_id(client) == id) {
            Some(client) => client.push_back(job),
            None => self.clients.push_back(VecDeque::from([job])),
        }
        self.count.fetch_add(1, Ordering::Release);
        self.deferred.add_i64(1);
    }

    /// The first client's oldest request; that client then goes last. `take`
    /// runs before the request leaves the count.
    pub fn pop(&mut self, take: impl FnOnce(&mut Job)) -> Option<Box<Job>> {
        let mut client = self.clients.pop_front()?;
        let mut job = client.pop_front()?;
        take(&mut job);
        self.removed(1);
        if !client.is_empty() {
            self.clients.push_back(client);
        }
        Some(job)
    }

    pub fn remove(&mut self, id: u64) -> Option<Box<Job>> {
        let (at, job) = self.clients.iter_mut().enumerate().find_map(|(at, client)| {
            let index = client.iter().position(|job| job.id() == id)?;
            Some((at, client.remove(index)?))
        })?;
        if self.clients[at].is_empty() {
            self.clients.remove(at);
        }
        self.removed(1);
        Some(job)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Job> {
        self.clients.iter().flatten().map(|job| &**job)
    }

    pub fn drain(&mut self) -> VecDeque<Box<Job>> {
        let jobs: VecDeque<_> = self.clients.drain(..).flatten().collect();
        self.removed(jobs.len());
        jobs
    }
}
