//! `gufo serve audio-generation`, `frame-postprocess` and `object-generation`
//! after parsing: the checks, the model load and what users read when one of
//! them fails.

use gufo_serve_host::{Exit, LaunchHost, prepare};

const MAX_TTL_SECONDS: u64 = 365 * 24 * 60 * 60;

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    pub ttl_seconds: u64,
    /// For example "audio-generation".
    pub subcommand: &'a str,
    /// For example "audio_generation".
    pub capability: &'a str,
}

/// Why the model is not served; each with its reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenError {
    /// The provider or its options do not fit.
    Invalid(Vec<u8>),
    Failed(Vec<u8>),
    /// The runner loaded, but the job store did not start.
    NotReady(Vec<u8>),
}

/// The C++ side of the launch.
pub trait MediaHost {
    /// Whether a job store could use the root now.
    fn check_root(&self) -> Result<(), Vec<u8>>;
    /// Finds the provider that claims the model and returns its ID.
    fn select_provider(&self) -> Result<Vec<u8>, OpenError>;
    /// Loads the runner, starts and keeps the service, and returns the served
    /// model ID.
    fn open_service(&self) -> Result<Vec<u8>, OpenError>;
}

/// Starts the server's service, or returns the exit status after the error
/// was reported.
pub fn launch(
    host: &impl LaunchHost,
    media: &impl MediaHost,
    config: &LaunchConfig<'_>,
) -> Result<(), Exit> {
    let subcommand = config.subcommand;
    let report = |label: &str, reason: &[u8], exit| {
        host.print_error(&[label.as_bytes(), reason].concat());
        exit
    };
    let not_enabled = |reason: &[u8]| {
        report(&format!("Error enabling the {subcommand} service: "), reason, Exit::FAILED)
    };
    let stopped = |error| match error {
        OpenError::Invalid(reason) => report("Error: ", &reason, Exit::USAGE),
        OpenError::Failed(reason) => {
            report(&format!("Error loading {subcommand} model: "), &reason, Exit::FAILED)
        }
        OpenError::NotReady(reason) => not_enabled(&reason),
    };
    prepare(host, subcommand)?;
    if config.model.is_empty() {
        let line = format!("Error: --model <DIR> is required for the {subcommand} server");
        return Err(report(&line, b"", Exit::USAGE));
    }
    if !(1..=MAX_TTL_SECONDS).contains(&config.ttl_seconds) {
        let line = format!("Error: --ttl must be between 1 and {MAX_TTL_SECONDS} seconds");
        return Err(report(&line, b"", Exit::USAGE));
    }
    // Refuse a root another server holds before spending minutes loading.
    media.check_root().map_err(|reason| not_enabled(&reason))?;
    if host.check_only() {
        return Err(Exit::CHECKED);
    }
    host.load_started(config.capability, config.model);
    let provider = media.select_provider().map_err(stopped)?;
    let model_id = media.open_service().map_err(stopped)?;
    let details = [b"model=", &model_id[..], b" provider=", &provider, b" experimental=true"];
    host.load_completed(&details.concat(), true);
    Ok(())
}
