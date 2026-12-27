//! `gufo serve decision`.

use super::Modality;
use crate::options::command::{Bytes, path, text};

#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Config {
    /// Decision model artifact
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Image/audio projector sidecar of models that take one
    #[arg(long, value_name = "GGUF", value_parser = path(), help_heading = "Model")]
    pub mmproj: Option<Bytes>,
    /// Public API model ID (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "NAME", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
    /// Longest complete decision prompt (default: the model's, usually 8192)
    #[arg(short, long, value_name = "N", help_heading = "Model")]
    pub context: Option<u64>,
}

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn modality(self) -> Modality {
        Modality::Decision(self)
    }
}
