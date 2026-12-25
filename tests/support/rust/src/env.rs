//! The environment of the test process. Tests that read or write it hold
//! `lock`.

use std::ffi::OsString;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

static LOCK: Mutex<()> = Mutex::new(());

pub fn lock() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Variables set for as long as this lives; it holds the lock.
pub struct Vars {
    before: Vec<(&'static str, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl Vars {
    /// Removes every variable listed with `None`, then sets the others in
    /// their order. So a value stays where Windows, which ignores the case of
    /// names, takes `HTTPS_PROXY` and `https_proxy` for one variable. If a name
    /// has several values, the last one counts; a slice keeps their order,
    /// which a `HashMap` would not.
    pub fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
        let mut this = Self { before: Vec::new(), _lock: lock() };
        let (removed, valued): (Vec<_>, Vec<_>) = vars.iter().partition(|var| var.1.is_none());
        for &(name, value) in removed.into_iter().chain(valued) {
            this.before.push((name, std::env::var_os(name)));
            set(name, value.map(Path::new));
        }
        this
    }
}

impl Drop for Vars {
    /// In reverse, so that a name listed twice gets its first value back.
    fn drop(&mut self) {
        for (name, value) in self.before.iter().rev() {
            set(name, value.as_deref().map(Path::new));
        }
    }
}

/// Sets or removes a variable; the caller holds `lock`.
#[allow(unsafe_code)]
pub fn set(name: &str, value: Option<&Path>) {
    // SAFETY: every test that reads or writes the environment holds the lock,
    // and the threads of the code under test never write it.
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
}
