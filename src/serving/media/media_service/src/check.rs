//! What a runner must declare.

/// A request option of a runner.
#[derive(Debug, Clone, Copy)]
pub struct RequestOption<'a> {
    pub name: &'a [u8],
    pub is_path: bool,
}

/// Request options arrive from clients: no paths, one declaration per name.
pub fn check_options(options: &[RequestOption<'_>]) -> Result<(), Vec<u8>> {
    for (index, option) in options.iter().enumerate() {
        let refuse = |reason: &[u8]| Err([b"request option ", option.name, reason].concat());
        if option.name.is_empty() {
            return Err(b"a request option has no name".to_vec());
        }
        if option.is_path {
            return refuse(b" cannot be a path");
        }
        if options[..index].iter().any(|earlier| earlier.name == option.name) {
            return refuse(b" is declared twice");
        }
    }
    Ok(())
}

pub fn check_audio(
    sample_rate: u32,
    channels: u32,
    plan_only: bool,
    score_output: bool,
) -> Result<(), &'static str> {
    if !(1..=192_000).contains(&sample_rate) || !(1..=8).contains(&channels) {
        return Err("audio generation runner declares an invalid sample rate or channel count");
    }
    if plan_only && !score_output {
        return Err("audio generation runner declares plan_only without score_output");
    }
    Ok(())
}

pub fn check_factors(factors: &[i32]) -> Result<(), &'static str> {
    if factors.iter().all(|factor| (2..=16).contains(factor)) {
        Ok(())
    } else {
        Err("frame postprocess runner declares an upscale factor outside [2, 16]")
    }
}
