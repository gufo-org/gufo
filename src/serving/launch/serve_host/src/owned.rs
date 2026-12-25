//! A launch whose Rust caller owns the service it starts.

use crate::ffi::{GufoServeHost, HostRef};
use crate::launch::Exit;
use gufo_ffi::{guard, guard_or};
use std::ffi::c_void;
use std::rc::Rc;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoServeLaunch {
    pub context: *mut c_void,
    pub launch: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            host: *const GufoServeHost,
            service: *mut *const c_void,
        ) -> i32,
    >,
    pub release: Option<unsafe extern "C" fn(context: *mut c_void)>,
}

struct Owner<T, F> {
    launch: Option<F>,
    /// Shared, as C++ holds a pointer to it until `release`.
    service: Option<Rc<T>>,
}

/// Calls `serve` with the C side of `launch`, which runs at most once. The
/// service it returns lives until C++ releases it, or `serve` returns.
pub fn with_launch<T, F, R>(launch: F, serve: impl FnOnce(GufoServeLaunch) -> R) -> R
where
    F: FnOnce(&HostRef) -> Result<T, Exit>,
{
    let mut owner = Owner::<T, F> { launch: Some(launch), service: None };
    serve(GufoServeLaunch {
        context: (&raw mut owner).cast(),
        launch: Some(run::<T, F>),
        release: Some(release::<T, F>),
    })
}

/// # Safety
/// `context` is a live `Owner<T, F>` that nothing else uses; `host` is null or
/// valid for the call, and `service` null or writable.
#[allow(unsafe_code)]
unsafe extern "C" fn run<T, F>(
    context: *mut c_void,
    host: *const GufoServeHost,
    service: *mut *const c_void,
) -> i32
where
    F: FnOnce(&HostRef) -> Result<T, Exit>,
{
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees.
        let (owner, host, service) = unsafe {
            (context.cast::<Owner<T, F>>().as_mut()?, HostRef::from_ptr(host)?, service.as_mut()?)
        };
        Some(match owner.launch.take()?(&host) {
            Ok(started) => {
                *service = Rc::as_ptr(owner.service.insert(Rc::new(started))).cast();
                0
            }
            Err(exit) => exit.0,
        })
    })
}

/// # Safety
/// As `run`; nothing uses the service any more.
#[allow(unsafe_code)]
unsafe extern "C" fn release<T, F>(context: *mut c_void) {
    // SAFETY: as the caller guarantees.
    guard((), || unsafe { (*context.cast::<Owner<T, F>>()).service = None });
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::ffi::{GufoServeBytes, GufoServeOpen, GufoServeWriteFn};
    use std::cell::Cell;

    /// Counts its drops.
    struct Service<'a>(&'a Cell<u32>);
    impl Drop for Service<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    extern "C" fn yes(_: *mut c_void) -> bool {
        true
    }
    extern "C" fn prepare(_: *mut c_void, _: GufoServeBytes) -> bool {
        true
    }
    extern "C" fn print(_: *mut c_void, _: GufoServeBytes) {}
    extern "C" fn started(_: *mut c_void, _: GufoServeBytes, _: GufoServeBytes) {}
    extern "C" fn completed(_: *mut c_void, _: GufoServeBytes, _: bool) {}
    extern "C" fn open(
        _: *mut c_void,
        _: GufoServeBytes,
        _: GufoServeWriteFn,
        _: *mut c_void,
    ) -> GufoServeOpen {
        0
    }

    fn host() -> GufoServeHost {
        GufoServeHost {
            context: std::ptr::null_mut(),
            parse_provider_options: Some(yes),
            prepare_server: Some(prepare),
            check_only: Some(yes),
            print_error: Some(print),
            load_started: Some(started),
            open_runner: Some(open),
            load_completed: Some(completed),
            modality: std::ptr::null(),
        }
    }

    fn start(launch: &GufoServeLaunch) -> (i32, *const c_void) {
        let mut service = std::ptr::null();
        // SAFETY: the launch and the host live through the call.
        let exit = unsafe { launch.launch.unwrap()(launch.context, &host(), &raw mut service) };
        (exit, service)
    }

    #[test]
    fn a_service_lives_until_it_is_released() {
        let drops = Cell::new(0);
        with_launch(
            |_| Ok(Service(&drops)),
            |launch| {
                let (exit, service) = start(&launch);
                assert_eq!((exit, service.is_null(), drops.get()), (0, false, 0));
                // A launch runs once.
                assert_eq!(start(&launch), (Exit::RETHROW.0, std::ptr::null()));
                // SAFETY: the context is live, and the service unused.
                unsafe { launch.release.unwrap()(launch.context) };
                assert_eq!(drops.get(), 1);
            },
        );
        assert_eq!(drops.get(), 1);
        with_launch(|_| Ok(Service(&drops)), |launch| assert!(!start(&launch).1.is_null()));
        assert_eq!(drops.get(), 2);
    }

    #[test]
    fn a_launch_that_starts_nothing_gives_its_exit_status() {
        let failed = |exit: Exit| with_launch(|_| Err::<(), _>(exit), |launch| start(&launch));
        assert_eq!(failed(Exit::FAILED), (1, std::ptr::null()));
        assert_eq!(failed(Exit::CHECKED), (0, std::ptr::null()));
        let panics = |_: &HostRef| -> Result<(), Exit> { panic!("bug") };
        assert_eq!(with_launch(panics, |launch| start(&launch)).0, Exit::RETHROW.0);
    }
}
