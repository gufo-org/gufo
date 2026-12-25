//! No client-sized allocation follows the parse, and the parse fails
//! without aborting. A global allocator refuses
//! a second live block of 8 MiB or more while armed, so the first large value
//! the parser builds fits and the next one fails.
#![allow(unsafe_code)]

use gufo_ffi::testing::{OneBigBlock, armed};
use gufo_speech_request::{
    Conditioning, Failure, GufoSpeechOptions, GufoSpeechStrings, GufoSpeechText, Host, Outcome,
    Voices, decode,
};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

/// Serves every model and has no presets.
struct Anyone;

impl<'h> Host<'h> for Anyone {
    fn serves_model(&mut self, _: &str) -> Outcome<'h, bool> {
        Ok(true)
    }
    fn preset(&mut self, _: &[u8]) -> Outcome<'h, bool> {
        Ok(false)
    }
    fn reference_audio(&mut self, _: &str) -> Outcome<'h, Result<(), &'h [u8]>> {
        Ok(Ok(()))
    }
    fn accept(&mut self, _: &GufoSpeechStrings) -> Outcome<'h, ()> {
        Ok(())
    }
}

/// The code of the rejection, if there is one.
fn refusal(body: &str) -> Option<&'static str> {
    let names = [GufoSpeechText::new(b"v")];
    let conditioning = Conditioning {
        // SAFETY: the name is a static string.
        voices: unsafe { Voices::new(&names) }.unwrap(),
        default_voice: b"v",
        unconditioned: true,
        require_voice: false,
        reference_presets: false,
        reference_audio: 0,
        instructions: 1,
    };
    let options = GufoSpeechOptions {
        max_new_tokens: 3000,
        temperature: 1.0,
        top_p: 1.0,
        predictor_temperature: 1.0,
        predictor_top_p: 1.0,
        repetition_penalty: 1.0,
        ..GufoSpeechOptions::default()
    };
    match armed(|| decode(body.as_bytes(), &conditioning, options, &mut Anyone)) {
        Ok(_) => None,
        Err(Failure::Rejected(rejection)) => Some(rejection.code),
        Err(failure) => panic!("{failure:?}"),
    }
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn large_bodies_fail_without_aborting() {
    // The second large string fails while the parser builds it, which C++
    // answered as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"input":"{big}","instructions":"{big}"}}"#);
    assert_eq!(refusal(&body), Some("parse_error"));
    // One large string parses; everything after the parse borrows it.
    let body = format!(r#"{{"model":"m","input":"hi","instructions":"{big}"}}"#);
    assert_eq!(refusal(&body), None);
}
