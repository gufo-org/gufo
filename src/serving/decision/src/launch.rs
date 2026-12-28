//! `gufo serve decision` after parsing: the checks, the model load and what
//! users read when one of them fails.

use crate::service::Service;
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames, prepare};

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    pub served_model_names: ServedNames,
    /// Longest complete decision prompt; `None` is the model's own default.
    pub context_tokens: Option<usize>,
}

/// Loads the model and returns the service to start, or the exit status
/// after the error was reported. `loaded_context` is the longest prompt of the
/// runner `host` opened.
pub fn launch(
    host: &impl LaunchHost,
    config: LaunchConfig<'_>,
    loaded_context: impl FnOnce() -> usize,
) -> Result<Service, Exit> {
    prepare(host, "decision")?;
    if config.model.is_empty() || config.context_tokens == Some(0) {
        host.print_error(
            b"Error: --model and a positive --context are required for decision server",
        );
        return Err(Exit::USAGE);
    }
    if host.check_only() {
        return Err(Exit::CHECKED);
    }
    host.load_started("decision", config.model);
    let runner_name = host.open_runner(config.model).map_err(|failure| match failure {
        OpenFailure::Refused(reason) | OpenFailure::Threw(reason) => {
            host.print_error(&[b"Error loading decision model: ", &reason[..]].concat());
            Exit::FAILED
        }
    })?;
    let service = Service::new(config.served_model_names, runner_name);
    let context = format!(" context_tokens={}", loaded_context());
    let details = [b"model=", &service.names().primary[..], context.as_bytes()].concat();
    host.load_completed(&details, true);
    Ok(service)
}
