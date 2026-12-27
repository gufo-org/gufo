//! `gufo serve video`; it takes no provider options.

use super::Modality;
use crate::options::command::{Bytes, path, text};

#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Config {
    /// Operator-supplied MiniMax H3 directory
    #[arg(short, long, value_name = "DIR", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Storage root for persistent video jobs (default: video-jobs)
    #[arg(long, value_name = "DIR", value_parser = path(), help_heading = "Storage")]
    pub root: Option<Bytes>,
    /// Pinned H3 manifest override
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Storage")]
    pub manifest: Option<Bytes>,
    /// Completed-artifact TTL in seconds (default: 3600)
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
    fn modality(self) -> Modality {
        Modality::Video(self)
    }
}
