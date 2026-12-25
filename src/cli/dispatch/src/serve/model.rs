//! The embedding, rerank and decision servers: Rust runs the launch and owns
//! the service it starts, C++ opens the model and runs its requests.

use super::{decision, embedding, rerank};
use crate::abi::GufoCliBytes;
use crate::args::os_string;
use gufo_decision::GufoDecisionService;
use gufo_embed::{Capability, GufoEmbedService};
use gufo_serve_host::{Exit, GufoServeLaunch, HostRef, ServedNames, with_launch};

/// `GufoCliModelKind`, which C++ reads.
pub type GufoCliModelKind = u32;

const EMBEDDING: GufoCliModelKind = 0;
const RERANK: GufoCliModelKind = 1;
const DECISION: GufoCliModelKind = 2;

/// What C++ needs to open the model of a [`GufoServeLaunch`].
#[repr(C)]
pub struct GufoCliServeModel {
    pub kind: GufoCliModelKind,
    pub launch: GufoServeLaunch,
    pub model: GufoCliBytes,
    pub served_model_name: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub context: usize,
}

impl embedding::Config {
    fn launch(&self, host: &HostRef) -> Result<GufoEmbedService, Exit> {
        let names = &self.served_model_names;
        embed(Capability::Embedding, host, &self.model, names, &self.default_prompt_name)
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| self.launch(host),
            |launch| serve(&parts(EMBEDDING, launch, &self.model, &self.served_model_names)),
        )
    }
}

impl rerank::Config {
    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| embed(Capability::Rerank, host, &self.model, &self.served_model_names, b""),
            |launch| serve(&parts(RERANK, launch, &self.model, &self.served_model_names)),
        )
    }
}

impl decision::Config {
    fn launch(&self, host: &HostRef) -> Result<GufoDecisionService, Exit> {
        let config = gufo_decision::LaunchConfig {
            model: &self.model,
            served_model_names: ServedNames::new(self.served_model_names.iter().cloned()),
            context_tokens: self.context_tokens(),
        };
        gufo_decision::launch(host, config).map(Into::into)
    }

    fn context_tokens(&self) -> usize {
        self.context.map_or(8192, |tokens| usize::try_from(tokens).unwrap_or(usize::MAX))
    }

    pub(super) fn serve<R>(&self, serve: impl FnOnce(&GufoCliServeModel) -> R) -> R {
        with_launch(
            |host| self.launch(host),
            |launch| {
                serve(&GufoCliServeModel {
                    mmproj: GufoCliBytes::new(&self.mmproj),
                    context: self.context_tokens(),
                    ..parts(DECISION, launch, &self.model, &self.served_model_names)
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
