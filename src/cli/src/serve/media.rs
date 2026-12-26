//! `gufo serve audio-generation`, `gufo serve frame-postprocess` and
//! `gufo serve object-generation` (`MediaServeConfig`): the experimental
//! media modalities, one set of options for the three.

use clap::ArgMatches;

use super::Modality;
use crate::options::command::{Bytes, path, text};

#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Config {
    /// The subcommand.
    #[arg(skip)]
    pub modality: Bytes,
    /// Model directory
    #[arg(short, long, value_name = "DIR", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Storage root for media jobs (default: media-jobs)
    #[arg(long, value_name = "DIR", value_parser = path(), help_heading = "Storage")]
    pub root: Option<Bytes>,
    /// Completed-job TTL in seconds (default: 3600)
    #[arg(long = "ttl", value_name = "SEC", help_heading = "Storage")]
    pub ttl_seconds: Option<u64>,
    /// Public API model ID (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "NAME", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
}

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn finish(&mut self, modality: &[u8], _: &ArgMatches) -> Result<(), String> {
        self.modality = modality.to_vec();
        Ok(())
    }
    fn modality(self) -> Modality {
        Modality::Media(self)
    }
}
