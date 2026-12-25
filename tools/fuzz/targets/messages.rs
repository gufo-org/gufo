#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| gufo_fuzz::messages(data));
