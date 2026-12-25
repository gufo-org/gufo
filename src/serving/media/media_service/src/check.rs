//! What a model must declare.

use crate::model::{Capability, Facts, OptionKind};

/// Request options arrive from clients: no paths, one declaration per name.
fn check_options(options: &[(Vec<u8>, OptionKind)]) -> Result<(), Vec<u8>> {
    for (index, (name, kind)) in options.iter().enumerate() {
        let refuse = |reason: &[u8]| Err([b"request option ", &name[..], reason].concat());
        if name.is_empty() {
            return Err(b"a request option has no name".to_vec());
        }
        if *kind == OptionKind::Path {
            return refuse(b" cannot be a path");
        }
        if options[..index].iter().any(|(earlier, _)| earlier == name) {
            return refuse(b" is declared twice");
        }
    }
    Ok(())
}

pub fn check(facts: &Facts) -> Result<(), Vec<u8>> {
    check_options(&facts.options)?;
    let problem = match facts.capability {
        Capability::AudioGeneration
            if !(1..=192_000).contains(&facts.sample_rate)
                || !(1..=8).contains(&facts.channels) =>
        {
            "audio generation runner declares an invalid sample rate or channel count"
        }
        Capability::AudioGeneration if facts.plan_only && !facts.score_output => {
            "audio generation runner declares plan_only without score_output"
        }
        Capability::FramePostprocess
            if !facts.factors.iter().all(|factor| (2..=16).contains(factor)) =>
        {
            "frame postprocess runner declares an upscale factor outside [2, 16]"
        }
        Capability::ObjectGeneration if facts.formats.is_empty() => {
            "object generation runner declares no output format"
        }
        _ => return Ok(()),
    };
    Err(problem.into())
}
