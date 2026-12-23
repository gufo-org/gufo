//! What a server is: its names, its model's capabilities and its adapters.

use crate::adapters::{Adapter, Adapters, Listing, listings};
use crate::gate::Gate;
use crate::generate::Raised;
use crate::request::{Background, Request};
use crate::{Failure, invalid};
use gufo_serve_host::ServedNames;

/// `ext::ImageCapabilities`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    pub edits: bool,
    pub transparent_background: bool,
    pub guidance: bool,
    pub image_to_image: bool,
    pub inpainting: bool,
}

impl Capabilities {
    /// Of a runner that declares none.
    const UNDECLARED: Self = Self {
        edits: true,
        transparent_background: true,
        guidance: false,
        image_to_image: false,
        inpainting: false,
    };
}

/// `ext::ImageLoraInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    pub format: Vec<u8>,
    pub targets: usize,
    pub min_rank: i32,
    pub max_rank: i32,
}

/// The runner, while a service starts.
pub trait Model {
    /// `None` when it declares none.
    fn capabilities(&self) -> Result<Option<Capabilities>, Raised>;
    /// Registers the adapter at `index`.
    fn add_adapter(&self, index: usize) -> Result<AdapterInfo, Raised>;
    fn log(&self, line: &[u8]);
}

/// Requests run on their callers' threads and may overlap.
pub struct Service {
    names: ServedNames,
    capabilities: Option<Capabilities>,
    adapters: Vec<Adapter>,
    /// Names and scales a request without adapters gets, in order.
    defaults: Vec<(Vec<u8>, f32)>,
    pub(crate) gate: Gate,
}

impl Service {
    pub fn new(
        names: ServedNames,
        adapters: Adapters<'_>,
        model: &impl Model,
    ) -> Result<Self, Failure> {
        if names.primary.is_empty() {
            return invalid("image model ID must not be empty");
        }
        let capabilities = model.capabilities()?;
        adapters.check()?;
        for (index, Adapter { name, file, .. }) in adapters.files.iter().enumerate() {
            let info = model.add_adapter(index)?;
            let numbers =
                format!(" targets={} rank={}-{}", info.targets, info.min_rank, info.max_rank);
            model.log(
                &[
                    b"event=lora_registered name=",
                    &name[..],
                    b" file=",
                    file,
                    b" format=",
                    &info.format,
                    numbers.as_bytes(),
                ]
                .concat(),
            );
        }
        let defaults = adapters.defaults.iter().map(|lora| (lora.name.to_vec(), lora.scale));
        Ok(Self {
            names,
            capabilities,
            defaults: defaults.collect(),
            adapters: adapters.files,
            gate: Gate::default(),
        })
    }

    pub fn names(&self) -> &ServedNames {
        &self.names
    }

    /// What the runner declared.
    pub fn capabilities(&self) -> Option<Capabilities> {
        self.capabilities
    }

    /// Requests that wait for the model or hold it.
    pub fn pending(&self) -> usize {
        self.gate.pending()
    }

    pub fn adapters(&self) -> &[Adapter] {
        &self.adapters
    }

    pub fn default_adapters(&self) -> &[(Vec<u8>, f32)] {
        &self.defaults
    }

    pub fn listings(&self) -> Vec<Listing> {
        listings(&self.adapters)
    }

    pub(crate) fn has_adapters(&self) -> bool {
        !self.adapters.is_empty()
    }

    /// Whether the model can do what `request` asks. The runner's own check
    /// comes next.
    pub fn check(&self, request: &Request<'_>) -> Result<(), Failure> {
        let can = self.capabilities.unwrap_or(Capabilities::UNDECLARED);
        let guided =
            !request.negative_prompt.is_empty() || request.guidance_scale.unwrap_or(1.0) > 1.0;
        let transparent = request.background == Background::Transparent;
        let needs = [
            (!request.images.is_empty(), can.edits, "image edits"),
            (guided, can.guidance, "negative_prompt or guidance_scale"),
            (request.strength < 1.0, can.image_to_image, "image to image (strength)"),
            (request.mask.is_some(), can.inpainting, "inpainting (mask)"),
            (
                transparent,
                can.transparent_background,
                "transparent backgrounds; use background auto or opaque",
            ),
        ];
        match needs.iter().find(|(asked, able, _)| *asked && !*able) {
            None => Ok(()),
            Some((_, _, what)) => invalid(
                [b"model ", &self.names.primary[..], b" does not support ", what.as_bytes()]
                    .concat(),
            ),
        }
    }
}
