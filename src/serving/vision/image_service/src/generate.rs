//! The images of one request.

use crate::Failure;
use crate::numbers::{general, shortest};
use crate::pixels::{Pixels, encode_png, flatten};
use crate::request::{Background, Request};
use crate::service::Service;
use std::fmt::Write as _;

/// Seeds are exact in a JSON double: they stay below 2^53.
const SEED_MASK: u64 = (1 << 53) - 1;

/// The C++ side raised an exception, which it rethrows after the call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Raised;

/// `ext::ImageMetrics`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Metrics {
    pub prompt_ms: f64,
    pub denoise_ms: f64,
    pub vae_ms: f64,
    pub total_ms: f64,
    pub lora_ms: f64,
    pub resident_weight_bytes: usize,
    pub steps: i32,
    pub guidance_scale: Option<f32>,
}

/// What a runner returned; the pixels stay with the caller.
pub struct Rendered<'a> {
    pub image: Pixels<&'a mut [u8]>,
    pub metrics: Metrics,
}

/// The caller's side of a request: its runner, its client and its results.
pub trait Job {
    /// Whether the client left.
    fn cancelled(&self) -> Result<bool, Raised>;
    /// Generates one image with `seed`, and with `prompt` in place of the
    /// request's when given.
    fn run(&self, seed: u64, prompt: Option<&[u8]>) -> Result<Rendered<'_>, Raised>;
    /// Takes the PNG of the image `run` returned last, whose pixels are gone
    /// afterwards.
    fn image(&self, seed: u64, png: &[u8]) -> Result<(), Raised>;
    fn log(&self, line: &[u8]);
}

/// What the log calls a request.
#[derive(Debug, Clone, Copy)]
pub struct Label<'a> {
    pub request_id: &'a [u8],
    pub mode: &'a [u8],
}

impl Service {
    /// Generates `count` images, the seed one higher for each.
    pub fn generate(
        &self,
        request: &Request<'_>,
        count: usize,
        label: Label<'_>,
        job: &impl Job,
    ) -> Result<(), Failure> {
        let mut seed = request.seed;
        for _ in 0..count {
            let Rendered { image, metrics } = self.run(request, seed, job)?;
            if request.background == Background::Opaque {
                flatten(image.bytes);
            }
            let Pixels { width, height, bytes } = image;
            let png = encode_png(&Pixels { width, height, bytes: &*bytes })?;
            job.image(seed, &png)?;
            job.log(&self.describe(request, seed, label, &metrics));
            seed = (seed + 1) & SEED_MASK;
        }
        Ok(())
    }

    /// One turn on the model.
    pub fn run<'a>(
        &self,
        request: &Request<'_>,
        seed: u64,
        job: &'a impl Job,
    ) -> Result<Rendered<'a>, Failure> {
        let waiter = self.gate.arrive();
        let Some(_turn) = waiter.enter(|| job.cancelled())? else {
            return Err(Failure::Failed("image request cancelled"));
        };
        // A runner that declares no capabilities expects this framing.
        let framed = (self.capabilities().is_none()
            && request.background == Background::Transparent)
            .then(|| {
                [
                    b"This is an RGBA image with transparency. ",
                    request.prompt,
                    b" The image has alpha channel and the background is transparent.",
                ]
                .concat()
            });
        Ok(job.run(seed, framed.as_deref())?)
    }

    fn describe(
        &self,
        request: &Request<'_>,
        seed: u64,
        label: Label<'_>,
        metrics: &Metrics,
    ) -> Vec<u8> {
        let mut line =
            [b"request=", label.request_id, b" event=generated mode=", label.mode].concat();
        let mut text = format!(
            " seed={seed} size={}x{} references={} steps={}",
            request.width,
            request.height,
            request.images.len(),
            metrics.steps
        );
        // Writing to a String does not fail.
        if let Some(start) = &request.init_image {
            let strength = general(request.strength);
            let _ =
                write!(text, " init_image={}x{} strength={strength}", start.width, start.height);
        }
        if request.mask.is_some() {
            text.push_str(" mask=1");
        }
        if let Some(scale) = request.guidance_scale.or(metrics.guidance_scale) {
            let _ = write!(text, " guidance_scale={}", shortest(scale));
        }
        line.extend_from_slice(text.as_bytes());
        if self.has_adapters() {
            line.extend_from_slice(b" loras=");
            line.extend_from_slice(&applied(request));
            line.extend_from_slice(format!(" lora_ms={}", general(metrics.lora_ms)).as_bytes());
        }
        let times = format!(
            " prompt_ms={} denoise_ms={} vae_ms={} total_ms={} resident_weight_mib={}",
            general(metrics.prompt_ms),
            general(metrics.denoise_ms),
            general(metrics.vae_ms),
            general(metrics.total_ms),
            metrics.resident_weight_bytes / (1024 * 1024)
        );
        line.extend_from_slice(times.as_bytes());
        line
    }
}

/// The adapters that change the image, as `name:scale`.
fn applied(request: &Request<'_>) -> Vec<u8> {
    let used = request.loras.iter().filter(|lora| lora.scale != 0.0);
    let texts: Vec<_> = used
        .map(|lora| [lora.name, b":", general(f64::from(lora.scale)).as_bytes()].concat())
        .collect();
    if texts.is_empty() { b"none".to_vec() } else { texts.join(&b","[..]) }
}
