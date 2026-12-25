#![no_main]
use std::panic;

/// The audio decoder catches Symphonia's panics on malformed input and rejects
/// the input, so only other panics are findings.
fn allow_symphonia_panics() {
    let report = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        if !info.location().is_some_and(|at| at.file().contains("/symphonia-")) {
            report(info);
        }
    }));
}

libfuzzer_sys::fuzz_target!(init: allow_symphonia_panics(), |data: &[u8]| {
    gufo_fuzz::media(data)
});
