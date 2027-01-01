#![allow(unsafe_code)]

use crate::{
    GufoModelBytes, GufoModelFacts, GufoModelSettings, ModelRecord, gufo_model_record_name,
    gufo_model_record_new, gufo_model_record_release, gufo_model_record_retain,
    gufo_model_record_serves, gufo_model_record_settings, take,
};
use gufo_chat_request::{GufoChatReasoning, GufoChatSampling};
use std::sync::Arc;

fn settings(enabled: i32) -> GufoModelSettings {
    let sampling = |top_k| GufoChatSampling { set: 0x3ff, top_k, ..GufoChatSampling::default() };
    GufoModelSettings {
        context: 4096,
        images: true,
        lora_count: 2,
        max_tokens: 77,
        reasoning: GufoChatReasoning {
            enabled,
            effort: -1,
            preserve_thinking: -1,
            has_budget: 0,
            budget_tokens: 0,
        },
        sampling: [sampling(1), sampling(2), sampling(3)],
    }
}

fn facts(names: &[GufoModelBytes], enabled: i32) -> GufoModelFacts {
    GufoModelFacts {
        names: names.as_ptr(),
        names_len: names.len(),
        path: GufoModelBytes::new(b"/m"),
        version: GufoModelBytes::new(b""),
        ftype: GufoModelBytes::new(b"Q5_K mixed"),
        settings: settings(enabled),
    }
}

fn record(enabled: i32) -> Option<Arc<ModelRecord>> {
    let names = [&b"own"[..], b"alias", b"b\xff"].map(GufoModelBytes::new);
    // SAFETY: the names are static; the reference goes to `take`.
    unsafe { take(gufo_model_record_new(&facts(&names, enabled))) }
}

#[test]
fn a_version_copies_what_it_was_made_of() {
    let name = b"own".to_vec();
    let names = [GufoModelBytes::new(&name)];
    let made = facts(&names, -1);
    // SAFETY: the name and the list outlive the call.
    let made = unsafe { take(gufo_model_record_new(&raw const made)) }.unwrap();
    drop(name);
    assert_eq!(made.names.primary, b"own");
    assert_eq!((&made.path[..], &made.version[..]), (&b"/m"[..], &b""[..]));
    assert_eq!(made.ftype, b"Q5_K mixed");
    assert_eq!((made.settings.context, made.settings.max_tokens), (4096, 77));
}

#[test]
fn the_default_sampling_follows_the_default_thinking_mode() {
    for (enabled, top_k) in [(-1, 1), (0, 2), (1, 3)] {
        assert_eq!(record(enabled).unwrap().default_sampling().top_k, top_k);
    }
}

#[test]
fn a_version_lives_until_its_last_reference() {
    let first = record(-1).unwrap();
    let raw = Arc::as_ptr(&first);
    // SAFETY: `first` keeps the version alive; each added reference is given
    // back once.
    unsafe {
        gufo_model_record_retain(raw);
        assert_eq!(Arc::strong_count(&first), 2);
        gufo_model_record_release(raw);
        assert_eq!(Arc::strong_count(&first), 1);
        assert_eq!(gufo_model_record_name(raw).get(), Some(&b"own"[..]));
        for (name, serves) in
            [(&b"own"[..], 1), (b"alias", 1), (b"b\xff", 1), (b"b", 0), (b"Own", 0), (b"", 0)]
        {
            assert_eq!(gufo_model_record_serves(raw, GufoModelBytes::new(name)), serves);
        }
        assert!((*gufo_model_record_settings(raw)).images);
    }
}

#[test]
fn a_caller_error_makes_no_version() {
    let missing = GufoModelBytes { data: std::ptr::null(), len: 1 };
    let own = GufoModelBytes::new(b"own");
    let names = [own];
    // SAFETY: null stands for the caller error the functions check for.
    unsafe {
        assert!(gufo_model_record_new(std::ptr::null()).is_null());
        assert!(gufo_model_record_new(&facts(&[], -1)).is_null());
        assert!(gufo_model_record_new(&facts(&[own, missing], -1)).is_null());
        assert!(gufo_model_record_new(&facts(&[own], 2)).is_null());
        let path = GufoModelFacts { path: missing, ..facts(&names, -1) };
        assert!(gufo_model_record_new(&raw const path).is_null());
        gufo_model_record_retain(std::ptr::null());
        gufo_model_record_release(std::ptr::null());
        assert_eq!(gufo_model_record_name(std::ptr::null()).len, 0);
        assert_eq!(gufo_model_record_serves(std::ptr::null(), own), -1);
        assert!(gufo_model_record_settings(std::ptr::null()).is_null());
    }
}
