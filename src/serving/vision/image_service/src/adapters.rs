//! The adapters a server registers at startup.

use crate::request::{Lora, check_loras};
use crate::{Failure, invalid};

/// One `--lora`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Adapter {
    pub name: Vec<u8>,
    /// The last component of `path`.
    pub file: Vec<u8>,
    /// As the command line has it.
    pub path: Vec<u8>,
}

fn is_separator(byte: u8) -> bool {
    byte == b'/' || (cfg!(windows) && byte == b'\\')
}

impl Adapter {
    pub fn new(name: &[u8], path: &[u8]) -> Self {
        let file = path.rsplit(|byte| is_separator(*byte)).next().unwrap_or(path);
        Self { name: name.to_vec(), file: file.to_vec(), path: path.to_vec() }
    }

    /// The path with forward slashes.
    fn generic_path(&self) -> Vec<u8> {
        self.path.iter().map(|&byte| if is_separator(byte) { b'/' } else { byte }).collect()
    }
}

/// One `--lora-sigmas`: the noise levels a few-step adapter was distilled for.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
    /// The model shifts them for the resolution.
    pub shift: bool,
}

impl Schedule {
    fn valid(&self) -> bool {
        let sigmas = &self.sigmas;
        (2..=100).contains(&sigmas.len())
            && sigmas.first() == Some(&1.0)
            && sigmas.iter().all(|&sigma| sigma > 0.0)
            && sigmas.windows(2).all(|pair| pair[1] < pair[0])
    }
}

/// The registered adapters and the ones a request gets when it names none.
#[derive(Debug, Clone, Default)]
pub struct Adapters<'a> {
    pub files: Vec<Adapter>,
    pub defaults: Vec<Lora<'a>>,
    /// By adapter name.
    pub schedules: Vec<(Vec<u8>, Schedule)>,
}

impl Adapters<'_> {
    /// Checks names, defaults and schedules; reads no file.
    pub fn check(&self) -> Result<(), Failure> {
        let allowed = |byte: &u8| byte.is_ascii_alphanumeric() || b"._-".contains(byte);
        for (index, Adapter { name, .. }) in self.files.iter().enumerate() {
            if !(1..=64).contains(&name.len()) || !name.iter().all(allowed) {
                return invalid(
                    [b"LoRA name '", &name[..], b"' must be 1-64 of [A-Za-z0-9._-]"].concat(),
                );
            }
            if self.files[..index].iter().any(|earlier| earlier.name == *name) {
                return invalid([b"duplicate --lora name '", &name[..], b"'"].concat());
            }
        }
        for Lora { name, .. } in &self.defaults {
            if !self.files.iter().any(|adapter| adapter.name == *name) {
                return invalid([b"--lora-default names unknown adapter '", *name, b"'"].concat());
            }
        }
        for (index, (name, schedule)) in self.schedules.iter().enumerate() {
            if !self.files.iter().any(|adapter| adapter.name == *name) {
                return invalid(
                    [b"--lora-sigmas names unknown adapter '", &name[..], b"'"].concat(),
                );
            }
            if self.schedules[..index].iter().any(|(earlier, _)| earlier == name) {
                return invalid([b"duplicate --lora-sigmas name '", &name[..], b"'"].concat());
            }
            if !schedule.valid() {
                return invalid(
                    [
                        b"--lora-sigmas of '",
                        &name[..],
                        b"' must be 2 to 100 values that decrease from 1 and stay above 0",
                    ]
                    .concat(),
                );
            }
        }
        check_loras(&self.defaults)
    }
}

/// How `GET /sdapi/v1/loras` lists an adapter, as stable-diffusion.cpp does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    /// What selects it: the file name, or `NAME/file name` when several
    /// adapters share that.
    pub path: Vec<u8>,
    /// The file name, or the whole path when shared.
    pub display_path: Vec<u8>,
}

/// One listing per adapter, in their order.
pub fn listings(files: &[Adapter]) -> Vec<Listing> {
    let shared = |file: &[u8]| files.iter().filter(|adapter| adapter.file == file).count() > 1;
    let listing = |adapter: &Adapter| {
        let Adapter { name, file, .. } = adapter;
        if shared(file) {
            let display_path = adapter.generic_path();
            Listing { path: [&name[..], b"/", file].concat(), display_path }
        } else {
            Listing { path: file.clone(), display_path: file.clone() }
        }
    };
    files.iter().map(listing).collect()
}
