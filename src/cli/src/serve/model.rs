//! The embedding, rerank, decision, media, image and video servers: Rust runs
//! the launch and owns the service it starts, C++ opens the model and runs its
//! requests.

use super::{decision, embedding, image, media, rerank, string, video};
use crate::args::os_string;
use crate::options::values::{bytes, or_empty};
use gufo_decision::GufoDecisionService;
use gufo_embed::{Capability, GufoEmbedService};
use gufo_image_service::GufoImageService;
use gufo_media_service::GufoMediaService;
use gufo_program_model::{GufoCliBytes, GufoCliModelKind, GufoCliServeModel};
use gufo_serve_host::{Exit, GufoServeLaunch, HostRef, ServedNames, with_launch};
use gufo_video_jobs::GufoVideoJobs;

const EMBEDDING: GufoCliModelKind = 0;
const RERANK: GufoCliModelKind = 1;
const DECISION: GufoCliModelKind = 2;
const AUDIO_GENERATION: GufoCliModelKind = 3;
const FRAME_POSTPROCESS: GufoCliModelKind = 4;
const OBJECT_GENERATION: GufoCliModelKind = 5;
const IMAGE: GufoCliModelKind = 6;
const VIDEO: GufoCliModelKind = 7;

impl embedding::Config {
    fn launch(&self, host: &HostRef) -> Result<GufoEmbedService, Exit> {
        let names = &self.served_model_names;
        embed(Capability::Embedding, host, or_empty(&self.model), names, &self.default_prompt_name)
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| self.launch(host),
            |launch| {
                serve(&parts(EMBEDDING, launch, or_empty(&self.model), &self.served_model_names))
            },
        )
    }
}

impl rerank::Config {
    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| {
                embed(
                    Capability::Rerank,
                    host,
                    or_empty(&self.model),
                    &self.served_model_names,
                    b"",
                )
            },
            |launch| serve(&parts(RERANK, launch, or_empty(&self.model), &self.served_model_names)),
        )
    }
}

impl decision::Config {
    #[allow(unsafe_code)]
    fn launch(&self, host: &HostRef) -> Result<GufoDecisionService, Exit> {
        let config = gufo_decision::LaunchConfig {
            model: or_empty(&self.model),
            served_model_names: ServedNames::new(self.served_model_names.iter().cloned()),
            context_tokens: self.context_tokens(),
        };
        let loaded_context = || {
            // SAFETY: C++ sets the modality of a decision model to a
            // GufoDecisionLaunch that outlives the launch.
            unsafe { gufo_decision::loaded_context(host) }
        };
        gufo_decision::launch(host, config, loaded_context).map(Into::into)
    }

    fn context_tokens(&self) -> Option<usize> {
        self.context.map(|tokens| usize::try_from(tokens).unwrap_or(usize::MAX))
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| self.launch(host),
            |launch| {
                serve(&GufoCliServeModel {
                    mmproj: bytes(&self.mmproj),
                    // The launch refused an explicit 0, so 0 stands for no
                    // --context.
                    context: self.context_tokens().unwrap_or(0),
                    ..parts(DECISION, launch, or_empty(&self.model), &self.served_model_names)
                })
            },
        )
    }
}

impl media::Config {
    #[allow(unsafe_code)]
    fn launch(
        &self,
        capability: gufo_media_service::Capability,
        host: &HostRef,
    ) -> Result<GufoMediaService, Exit> {
        let config = gufo_media_service::ServeConfig {
            capability,
            model: or_empty(&self.model),
            root: self.root.as_deref(),
            ttl_seconds: self.ttl_seconds,
            names: ServedNames::new(self.served_model_names.iter().cloned()),
        };
        // SAFETY: C++ sets the modality of a media model to a GufoMediaHost,
        // and frees that model after the service (`OwnedModel`).
        unsafe { gufo_media_service::serve(host, &config) }
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        use gufo_media_service::Capability;
        let (kind, capability) = match &self.modality[..] {
            b"frame-postprocess" => (FRAME_POSTPROCESS, Capability::FramePostprocess),
            b"object-generation" => (OBJECT_GENERATION, Capability::ObjectGeneration),
            _ => (AUDIO_GENERATION, Capability::AudioGeneration),
        };
        with_launch(
            |host| self.launch(capability, host),
            |launch| serve(&parts(kind, launch, or_empty(&self.model), &self.served_model_names)),
        )
    }
}

impl image::Config {
    #[allow(unsafe_code)]
    fn launch(&self, host: &HostRef) -> Result<GufoImageService, Exit> {
        use gufo_image_service::{Adapter, Adapters, LaunchConfig, Lora};
        let files = self.loras.iter().map(|(name, path)| Adapter::new(name, path));
        let defaults = self.lora_defaults.iter().map(|(name, scale)| Lora { name, scale: *scale });
        let config = LaunchConfig {
            model: or_empty(&self.model),
            names: ServedNames::new(self.served_model_names.iter().cloned()),
            adapters: Adapters {
                files: files.collect(),
                defaults: defaults.collect(),
                schedules: self.lora_sigmas.clone(),
            },
            // The parser accepts 2 to 100.
            steps_default: self.steps_default.map_or(0, |steps| i32::try_from(steps).unwrap_or(0)),
        };
        // SAFETY: C++ sets the modality of an image model to a GufoImageHost,
        // and frees that model after the service (`OwnedModel`).
        unsafe { gufo_image_service::serve(host, config) }
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| self.launch(host),
            |launch| serve(&parts(IMAGE, launch, or_empty(&self.model), &self.served_model_names)),
        )
    }
}

impl video::Config {
    #[allow(unsafe_code)]
    fn launch(&self, host: &HostRef) -> Result<GufoVideoJobs, Exit> {
        let config = gufo_video_jobs::LaunchConfig {
            model: or_empty(&self.model),
            root: self.root.as_deref(),
            ttl_seconds: self.ttl_seconds,
            aliases: self.served_model_names.clone(),
            loras: self.loras.count(),
        };
        // SAFETY: C++ sets the modality of a video model to a GufoVideoHost,
        // and frees that model after the service (`OwnedModel`).
        unsafe { gufo_video_jobs::serve(host, config) }
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        let loras = self.loras.ffi();
        with_launch(
            |host| self.launch(host),
            |launch| {
                serve(&GufoCliServeModel {
                    manifest: string(&self.manifest),
                    loras: loras.as_ptr(),
                    lora_count: loras.len(),
                    ..parts(VIDEO, launch, or_empty(&self.model), &self.served_model_names)
                })
            },
        )
    }
}

fn parts(
    kind: GufoCliModelKind,
    launch: GufoServeLaunch,
    model: &[u8],
    names: &[Vec<u8>],
) -> GufoCliServeModel {
    GufoCliServeModel {
        kind,
        launch,
        model: GufoCliBytes::new(model),
        served_model_name: names
            .first()
            .map_or(GufoCliBytes::EMPTY, |name| GufoCliBytes::new(name)),
        mmproj: GufoCliBytes::EMPTY,
        context: 0,
        manifest: string(&None),
        loras: std::ptr::null(),
        lora_count: 0,
    }
}

fn embed(
    capability: Capability,
    host: &HostRef,
    model: &[u8],
    names: &[Vec<u8>],
    default_prompt_name: &[u8],
) -> Result<GufoEmbedService, Exit> {
    let model_path = os_string(model);
    let config = gufo_embed::LaunchConfig {
        model,
        model_path: model_path.as_ref(),
        served_model_names: ServedNames::new(names.iter().cloned()),
        default_prompt_name,
    };
    gufo_embed::launch(capability, host, config).map(Into::into)
}
