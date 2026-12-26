//! What a launch asks of the C++ server around it, and the steps launches
//! share.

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
    /// Loads the model's runner, which stays in C++, and returns the
    /// runner's own model name: empty when it has none.
    fn open_runner(&self, model: &[u8]) -> Result<Vec<u8>, OpenFailure>;
    /// `gpu_loaded` is false when the weights load later.
    fn load_completed(&self, details: &[u8], gpu_loaded: bool);
}

/// A launch that ends without a server: its exit status, or, when negative,
/// what the host does instead of returning one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exit(pub i32);

impl Exit {
    /// Every check passed and `check_only` asked for no more.
    pub const CHECKED: Self = Self(0);
    pub const FAILED: Self = Self(1);
    pub const USAGE: Self = Self(2);
    /// The host rethrows a callback's exception, or reports a launcher bug.
    pub const RETHROW: Self = Self(-1);
    /// [`Exit::USAGE`], after which the front end prints the usage.
    pub const USAGE_HELP: Self = Self(-2);
}

/// Why a model did not load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenFailure {
    /// The model cannot run; the reason.
    Refused(Vec<u8>),
    /// The load raised; the exception's text.
    Threw(Vec<u8>),
}

/// Provider options, then server options: users see their errors before
/// those of the modality's own options. The launch checks those next, and
/// ends with [`Exit::CHECKED`] when [`LaunchHost::check_only`] asks for it.
pub fn prepare(host: &impl LaunchHost, subcommand: &str) -> Result<(), Exit> {
    if host.parse_provider_options() && host.prepare_server(subcommand) {
        Ok(())
    } else {
        Err(Exit::USAGE)
    }
}

/// The check of a modality whose one requirement is a model directory.
pub fn require_model(host: &impl LaunchHost, subcommand: &str, model: &[u8]) -> Result<(), Exit> {
    if !model.is_empty() {
        return Ok(());
    }
    host.print_error(
        format!("Error: --model <DIR> is required for {subcommand} server").as_bytes(),
    );
    Err(Exit::USAGE)
}
