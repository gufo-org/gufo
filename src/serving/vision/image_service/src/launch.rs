//! `gufo serve image` after parsing: the checks, the model load and what
//! users read when one of them fails.

use crate::Failure;
use crate::adapters::Adapters;
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, prepare, require_model};

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    pub adapters: Adapters<'a>,
}

/// Why no provider runs the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectFailure {
    /// The provider options do not fit; the reason.
    Invalid(Vec<u8>),
    Failed(Vec<u8>),
    /// The host rethrows what the selection threw.
    Raised,
}

/// Starts the server's service, which the host keeps, or returns the exit
/// status after the error was reported. `select` finds the provider of the
/// model by its metadata alone and returns its ID.
pub fn launch(
    host: &impl LaunchHost,
    select: impl FnOnce() -> Result<Vec<u8>, SelectFailure>,
    config: &LaunchConfig<'_>,
) -> Result<(), Exit> {
    let report = |parts: &[&[u8]], exit| {
        host.print_error(&parts.concat());
        Err(exit)
    };
    prepare(host, "image")?;
    require_model(host, "image", config.model)?;
    // Usage errors stop before the runner loads any weights.
    match config.adapters.check() {
        Ok(()) => {}
        Err(Failure::Invalid(reason)) => return report(&[b"Error: ", &reason], Exit::USAGE),
        Err(Failure::Failed(_) | Failure::Raised) => return Err(Exit::RETHROW),
    }
    if host.check_only() {
        return Err(Exit::CHECKED);
    }
    let provider = match select() {
        Ok(provider) => provider,
        Err(SelectFailure::Invalid(reason)) => {
            return report(&[b"Error: ", &reason], Exit::USAGE);
        }
        Err(SelectFailure::Failed(reason)) => {
            return report(&[b"Error loading image model: ", &reason], Exit::FAILED);
        }
        Err(SelectFailure::Raised) => return Err(Exit::RETHROW),
    };
    let kind = String::from_utf8_lossy(&provider).replace('-', "_");
    host.load_started(&kind, config.model);
    let model_id = match host.open_runner(config.model) {
        Ok(model_id) => model_id,
        Err(OpenFailure::Refused(reason) | OpenFailure::Threw(reason)) => {
            let label: &[u8] = b"Error loading image model ";
            return report(&[label, &provider, b": ", &reason], Exit::FAILED);
        }
    };
    let mut details =
        [b"model=", &model_id[..], b" provider=", &provider, b" weights=mapped upload=on_demand"]
            .concat();
    if !config.adapters.files.is_empty() {
        details.extend_from_slice(format!(" loras={}", config.adapters.files.len()).as_bytes());
    }
    host.load_completed(&details, true);
    Ok(())
}
