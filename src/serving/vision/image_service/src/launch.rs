//! `gufo serve image` after parsing: the checks, the model load and what
//! users read when one of them fails.

use crate::adapters::Adapters;
use crate::ffi::GufoImageHost;
use crate::model::GufoImageService;
use crate::service::{Model, Service};
use crate::{Failure, invalid};
use gufo_serve_host::{Exit, HostRef, LaunchHost, ServedNames, prepare, require_model};

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    /// The provider names the model when these are empty.
    pub names: ServedNames,
    pub adapters: Adapters<'a>,
    /// The steps of a request that names none; 0 leaves them to the model.
    pub steps_default: i32,
}

/// What opens the model.
pub(crate) trait ImageHost {
    type Model: Model;
    /// Finds the provider of the model by its metadata alone; its ID.
    fn select_provider(&self) -> Result<Vec<u8>, Failure>;
    /// Loads the model of the selected provider.
    fn open_model(&self) -> Result<Self::Model, Failure>;
}

/// Loads the model and registers the adapters.
pub(crate) fn start<I: ImageHost>(
    image: &I,
    names: ServedNames,
    adapters: Adapters<'_>,
) -> Result<(Service, I::Model), Failure> {
    if names.primary.is_empty() {
        return invalid("image model ID must not be empty");
    }
    let model = image.open_model()?;
    Ok((Service::new(names, adapters, &model)?, model))
}

fn default_name(provider: &[u8]) -> Vec<u8> {
    match provider {
        b"qwen-image-21" | b"qwen-image-2.1" => b"Qwen-Image-2.1".to_vec(),
        provider => provider.to_vec(),
    }
}

fn reason(failure: Failure) -> Vec<u8> {
    match failure {
        Failure::Invalid(reason) | Failure::NoGpuMemory(reason) | Failure::Failed(reason) => reason,
        Failure::DeviceLost => b"the GPU device was lost".to_vec(),
        Failure::Cancelled => b"cancelled".to_vec(),
        Failure::Unknown => b"unknown failure".to_vec(),
    }
}

/// The server's service and its model, or the exit status after the error was
/// reported.
pub(crate) fn launch<I: ImageHost>(
    host: &impl LaunchHost,
    image: &I,
    config: LaunchConfig<'_>,
) -> Result<(Service, I::Model), Exit> {
    let report = |parts: &[&[u8]], exit| {
        host.print_error(&parts.concat());
        exit
    };
    let LaunchConfig { model, mut names, adapters, .. } = config;
    prepare(host, "image")?;
    require_model(host, "image", model)?;
    // Usage errors stop before the runner loads any weights.
    adapters.check().map_err(|failure| report(&[b"Error: ", &reason(failure)], Exit::USAGE))?;
    if host.check_only() {
        return Err(Exit::CHECKED);
    }
    let provider = image.select_provider().map_err(|failure| match failure {
        Failure::Invalid(reason) => report(&[b"Error: ", &reason], Exit::USAGE),
        other => report(&[b"Error loading image model: ", &reason(other)], Exit::FAILED),
    })?;
    if names.primary.is_empty() {
        names.primary = default_name(&provider);
    }
    let kind = String::from_utf8_lossy(&provider).replace('-', "_");
    host.load_started(&kind, model);
    let count = adapters.files.len();
    let started = start(image, names, adapters).map_err(|failure| {
        report(&[b"Error loading image model ", &provider, b": ", &reason(failure)], Exit::FAILED)
    })?;
    let id = &started.0.names().primary[..];
    let mut details =
        [b"model=", id, b" provider=", &provider, b" weights=mapped upload=on_demand"].concat();
    if count != 0 {
        details.extend_from_slice(format!(" loras={count}").as_bytes());
    }
    host.load_completed(&details, true);
    Ok(started)
}

/// Runs the launch of the serve command.
///
/// # Safety
/// The modality of `host` is null or a `GufoImageHost`, whose callbacks are
/// valid for the call, and those of its model until the service is dropped,
/// on any thread.
#[allow(unsafe_code)]
pub unsafe fn serve(host: &HostRef, config: LaunchConfig<'_>) -> Result<GufoImageService, Exit> {
    // SAFETY: as the caller guarantees.
    let image = unsafe { host.modality().cast::<GufoImageHost>().as_ref() }.ok_or(Exit::RETHROW)?;
    let steps_default = config.steps_default;
    let (service, model) = launch(host, &image, config)?;
    Ok(GufoImageService::new(service, model, steps_default))
}
