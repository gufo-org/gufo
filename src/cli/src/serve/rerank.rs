//! `gufo serve rerank`.

use super::Modality;
use crate::options::command::{Bytes, path, text};

#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Config {
    /// Reranking model directory
    #[arg(short, long, value_name = "DIR", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Public API model ID (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "NAME", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
}

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn modality(self) -> Modality {
        Modality::Rerank(self)
    }
}
