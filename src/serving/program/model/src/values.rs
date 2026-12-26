use std::ffi::c_void;

use crate::GufoCliBytes;

#[repr(C)]
pub struct GufoCliLoraFile {
    pub path: GufoCliBytes,
    pub scale: f32,
    /// 0 LoRA, 1 steering ablation, 2 steering addition.
    pub kind: u8,
}

#[repr(C)]
pub struct GufoCliLora {
    pub files: *const GufoCliLoraFile,
    pub count: usize,
    pub init_without_apply: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliOut {
    pub out: *mut c_void,
    pub failed: Option<unsafe extern "C" fn(*mut c_void, i32, GufoCliBytes)>,
    pub text: Option<unsafe extern "C" fn(*mut c_void, GufoCliBytes)>,
}

/// `sampling::SamplingConfig`; the options that are set are the ones the
/// command line supplied (`sampling::SamplingOverrides`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliSampling {
    pub temperature: GufoCliFloat,
    pub top_k: GufoCliSigned,
    pub top_p: GufoCliFloat,
    pub min_p: GufoCliFloat,
    pub min_keep: GufoCliUnsigned,
    pub seed: GufoCliSigned,
    pub repeat_penalty: GufoCliFloat,
    pub repeat_last_n: GufoCliUnsigned,
    pub frequency_penalty: GufoCliFloat,
    pub presence_penalty: GufoCliFloat,
}

/// A string option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliString {
    pub set: bool,
    pub value: GufoCliBytes,
}

/// An unsigned option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliUnsigned {
    pub set: bool,
    pub value: u64,
}

/// A signed option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliSigned {
    pub set: bool,
    pub value: i64,
}

/// A `float` option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliFloat {
    pub set: bool,
    pub value: f32,
}
