//! The steps every modality's launch starts with.

/// The C++ server around a launch.
pub trait LaunchHost {
    /// Parses and keeps the provider options; false after a usage error.
    fn parse_provider_options(&self) -> bool;
    /// Validates the server options and sets up the process for
    /// `subcommand`; false after a usage error.
    fn prepare_server(&self, subcommand: &str) -> bool;
    fn check_only(&self) -> bool;
    /// Writes one line to stderr.
    fn print_error(&self, line: &[u8]);
    fn load_started(&self, kind: &str, artifact: &[u8]);
    fn load_completed(&self, details: &[u8]);
}

/// A launch that ends without a server: its exit status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exit(pub i32);

impl Exit {
    /// Every check passed and `check_only` asked for no more.
    pub const CHECKED: Self = Self(0);
    pub const FAILED: Self = Self(1);
    pub const USAGE: Self = Self(2);
}

/// Every check that needs no model file, in the order users see their
/// errors: provider options, server options, then the model path.
pub fn begin(host: &impl LaunchHost, subcommand: &str, model: &[u8]) -> Result<(), Exit> {
    if !host.parse_provider_options() || !host.prepare_server(subcommand) {
        return Err(Exit::USAGE);
    }
    if model.is_empty() {
        host.print_error(
            format!("Error: --model <DIR> is required for {subcommand} server").as_bytes(),
        );
        return Err(Exit::USAGE);
    }
    if host.check_only() { Err(Exit::CHECKED) } else { Ok(()) }
}
