//! The server options every modality shares, checked before a model loads.

use gufo_http_server::is_listen_address;

/// The shared server options of a command line, with its defaults applied.
#[derive(Debug, Clone, Copy)]
pub struct ServerOptions<'a> {
    /// In the native encoding, as the arguments came.
    pub host: &'a [u8],
    pub port: i32,
    pub session_count: u64,
    pub max_connections: u64,
    pub max_request_bytes: u64,
    pub verbose: bool,
    /// The level of `--log-level`, when given.
    pub log_level: Option<LogLevel>,
}

/// `gufo::server::LogLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
}

impl LogLevel {
    pub fn from_raw(raw: i32) -> Option<Self> {
        [Self::Debug, Self::Info, Self::Warn, Self::Error]
            .into_iter()
            .find(|level| *level as i32 == raw)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

impl ServerOptions<'_> {
    /// The level to log at, or what is wrong with the options. `--verbose` is
    /// shorthand for `--log-level=debug`, so the two together are a conflict to
    /// report, not a precedence to resolve silently.
    pub fn check(&self) -> Result<LogLevel, &'static str> {
        if !std::str::from_utf8(self.host).is_ok_and(is_listen_address) {
            return Err("--host must be an IPv4 or IPv6 address");
        }
        if !(0..=65535).contains(&self.port) {
            return Err("--port must be between 0 and 65535");
        }
        if self.session_count == 0 || self.max_connections == 0 || self.max_request_bytes == 0 {
            return Err("server limits must be positive");
        }
        match (self.verbose, self.log_level) {
            (true, Some(_)) => Err("--verbose is shorthand for --log-level=debug, so \
                                    it cannot combine with --log-level"),
            (true, None) => Ok(LogLevel::Debug),
            (false, level) => Ok(level.unwrap_or(LogLevel::Info)),
        }
    }

    /// The log line of the options. It is written before the model opens: a
    /// load that fails or hangs never reaches `event=listening`, which repeats
    /// the listener's limits on purpose.
    pub fn line(&self, level: LogLevel) -> String {
        format!(
            "event=options host={} port={} max_connections={} max_request_bytes={} log_level={}",
            String::from_utf8_lossy(self.host),
            self.port,
            self.max_connections,
            self.max_request_bytes,
            level.name(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULTS: ServerOptions<'_> = ServerOptions {
        host: b"127.0.0.1",
        port: 8080,
        session_count: 1,
        max_connections: 16,
        max_request_bytes: 1 << 27,
        verbose: false,
        log_level: None,
    };

    #[test]
    fn the_first_wrong_option_is_reported() {
        let host = "--host must be an IPv4 or IPv6 address";
        let port = "--port must be between 0 and 65535";
        let limits = "server limits must be positive";
        for (options, message) in [
            (ServerOptions { host: b"localhost", port: -1, ..DEFAULTS }, host),
            (ServerOptions { host: b"", ..DEFAULTS }, host),
            (ServerOptions { host: b"\xff", ..DEFAULTS }, host),
            (ServerOptions { port: -1, session_count: 0, ..DEFAULTS }, port),
            (ServerOptions { port: 65536, ..DEFAULTS }, port),
            (ServerOptions { session_count: 0, ..DEFAULTS }, limits),
            (ServerOptions { max_connections: 0, ..DEFAULTS }, limits),
            (ServerOptions { max_request_bytes: 0, ..DEFAULTS }, limits),
        ] {
            assert_eq!(options.check(), Err(message), "{options:?}");
        }
        for port in [0, 65535] {
            assert!(ServerOptions { host: b"::1", port, ..DEFAULTS }.check().is_ok());
        }
    }

    #[test]
    fn verbose_and_a_log_level_exclude_each_other() {
        let level = |verbose, log_level| ServerOptions { verbose, log_level, ..DEFAULTS }.check();
        assert_eq!(level(false, None), Ok(LogLevel::Info));
        assert_eq!(level(true, None), Ok(LogLevel::Debug));
        assert_eq!(level(false, Some(LogLevel::Error)), Ok(LogLevel::Error));
        assert_eq!(
            level(true, Some(LogLevel::Debug)),
            Err(
                "--verbose is shorthand for --log-level=debug, so it cannot combine with --log-level"
            )
        );
    }

    #[test]
    fn the_line_names_the_resolved_options() {
        assert_eq!(
            DEFAULTS.line(LogLevel::Warn),
            "event=options host=127.0.0.1 port=8080 max_connections=16 \
             max_request_bytes=134217728 log_level=warn"
        );
    }
}
