//! `gufo serve embedding` and `gufo serve rerank` after parsing: the checks,
//! the model load and what users read when one of them fails.

use crate::capability::{Capability, GUFO_EMBED_MAX_INPUT_TOKENS};
use crate::prompts::{self, Prompts};
use crate::service::Service;
use gufo_serve_host::{Exit, LaunchHost, ServedNames, begin};
use std::path::Path;

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    /// `model` as this system opens it.
    pub model_path: &'a Path,
    pub served_model_names: ServedNames,
    pub default_prompt_name: &'a [u8],
}

pub enum OpenFailure {
    /// The model cannot run; the reason.
    Refused(Vec<u8>),
    /// The load raised; the exception's text.
    Threw(Vec<u8>),
}

/// Loads model runners and keeps them for the service's requests.
pub trait RunnerHost {
    /// The runner's own model name, empty when it has none.
    fn open(&self, model: &[u8]) -> Result<Vec<u8>, OpenFailure>;
}

/// Loads the model and returns the service to start, or the exit status
/// after the error was reported.
pub fn launch(
    capability: Capability,
    host: &impl LaunchHost,
    runners: &impl RunnerHost,
    config: LaunchConfig<'_>,
) -> Result<Service, Exit> {
    begin(host, capability.subcommand(), config.model)?;
    let fail = |parts: &[&[u8]]| {
        host.print_error(&parts.concat());
        Exit::FAILED
    };
    host.load_started(capability.load_kind(), config.model);
    let mut prompts =
        Prompts { default_name: config.default_prompt_name.to_vec(), ..Prompts::default() };
    if capability == Capability::Embedding {
        prompts.by_name =
            prompts::load(config.model_path).map_err(|error| fail(&[b"Error: ", &error]))?;
    }
    let mut names = config.served_model_names;
    let runner = match runners.open(config.model) {
        Ok(runner_name) => {
            if capability == Capability::Rerank {
                names.primary = rerank_name(names.primary, runner_name, config.model);
            }
            Ok(())
        }
        Err(OpenFailure::Refused(reason)) => Err(reason),
        Err(OpenFailure::Threw(what)) => {
            let label = capability.model_label().as_bytes();
            return Err(fail(&[b"Error loading ", label, b": ", &what]));
        }
    };
    let service = Service::new(capability, names, prompts, runner);
    if let Err(reason) = service.ready() {
        let label = capability.service_label().as_bytes();
        return Err(fail(&[b"Error enabling ", label, b": ", reason]));
    }
    let mut details = [b"model=", &service.names().primary[..]].concat();
    if capability == Capability::Embedding {
        details
            .extend_from_slice(format!(" context_tokens={GUFO_EMBED_MAX_INPUT_TOKENS}").as_bytes());
    }
    host.load_completed(&details);
    Ok(service)
}

/// The name clients see: the one given, else the runner's, else the model
/// directory's.
pub(crate) fn rerank_name(given: Vec<u8>, runner: Vec<u8>, model: &[u8]) -> Vec<u8> {
    let directory = model
        .rsplit(|&byte| std::path::is_separator(char::from(byte)))
        .next()
        .unwrap_or_default()
        .to_vec();
    [given, runner, directory]
        .into_iter()
        .find(|name| !name.is_empty())
        .unwrap_or_else(|| b"rerank".to_vec())
}
