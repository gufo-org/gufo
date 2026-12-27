//! `gufo serve embedding`.

use super::Modality;
use crate::options::command::{Bytes, path, text};

#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Config {
    /// EmbeddingGemma 2 model directory
    #[arg(short, long, value_name = "DIR", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Public API model ID (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "NAME", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
    /// Checkpoint prompt for text inputs without prompt_name (default: none)
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Model")]
    pub default_prompt_name: Bytes,
}

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn modality(self) -> Modality {
        Modality::Embedding(self)
    }
}
