//! `gufo serve decision` after parsing: the checks, the model load and what
//! users read when one of them fails.

use crate::service::Service;
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames, prepare};

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    pub served_model_names: ServedNames,
    /// Longest complete decision prompt.
    pub context_tokens: usize,
}

/// Loads the model and returns the service to start, or the exit status
/// after the error was reported.
pub fn launch(host: &impl LaunchHost, config: LaunchConfig<'_>) -> Result<Service, Exit> {
    prepare(host, "decision")?;
    if config.model.is_empty() || config.context_tokens == 0 {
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
        OpenFailure::Refused(reason) => {
            host.print_error(&[b"Error loading decision model: ", &reason[..]].concat());
            Exit::FAILED
        }
        OpenFailure::Threw(_) => Exit::RETHROW,
    })?;
    let service = Service::new(config.served_model_names, runner_name);
    let context = format!(" context_tokens={}", config.context_tokens);
    let details = [b"model=", &service.names().primary[..], context.as_bytes()].concat();
    host.load_completed(&details, true);
    Ok(service)
}
