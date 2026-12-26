use std::ffi::c_void;

use crate::GufoCliBytes;
use crate::values::GufoCliOut;
use gufo_api::GufoApiDecisionRunner;

#[repr(C)]
pub struct GufoCliDecideRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub context: u64,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

pub type GufoCliDecisionRunFn =
    unsafe extern "C" fn(context: *mut c_void, runner: *const GufoApiDecisionRunner);

pub type GufoCliDecideFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliDecideRequest,
        context: *mut c_void,
        run: GufoCliDecisionRunFn,
        out: GufoCliOut,
    ),
>;
