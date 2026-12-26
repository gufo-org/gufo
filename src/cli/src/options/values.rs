//! Option values the typed requests carry: a value that is not `set` keeps
//! the C++ default, so defaults live only on the C++ side.

use gufo_program_model::{
    GufoCliBytes, GufoCliFloat, GufoCliSigned, GufoCliString, GufoCliUnsigned,
};

pub(crate) fn string(value: &Option<Vec<u8>>) -> GufoCliString {
    match value {
        Some(value) => GufoCliString { set: true, value: GufoCliBytes::new(value) },
        None => GufoCliString { set: false, value: GufoCliBytes::EMPTY },
    }
}

pub(crate) fn unsigned(value: Option<u64>) -> GufoCliUnsigned {
    GufoCliUnsigned { set: value.is_some(), value: value.unwrap_or(0) }
}

pub(crate) fn signed(value: Option<i64>) -> GufoCliSigned {
    GufoCliSigned { set: value.is_some(), value: value.unwrap_or(0) }
}

pub(crate) fn float(value: Option<f32>) -> GufoCliFloat {
    GufoCliFloat { set: value.is_some(), value: value.unwrap_or(0.0) }
}

pub(crate) fn texts(values: &[Vec<u8>]) -> Vec<GufoCliBytes> {
    values.iter().map(|value| GufoCliBytes::new(value)).collect()
}
