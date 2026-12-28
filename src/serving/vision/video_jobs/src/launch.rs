//! `gufo serve video` after parsing: the checks, the start of the job service
//! and what users read when one of them fails.

use crate::os;
use crate::service::Options;
use gufo_serve_host::{Exit, LaunchHost};

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub model: &'a [u8],
    /// `video-jobs` without one.
    pub root: Option<&'a [u8]>,
    /// An hour without one.
    pub ttl_seconds: Option<u64>,
    /// Video's canonical names select presets, so every name of the command
    /// line is another one of the root model (#957).
    pub aliases: Vec<Vec<u8>>,
    /// How many LoRAs the model runs with.
    pub loras: usize,
}

/// Starts the job service with `open`, or returns the exit status after the
/// error was reported. A job loads the model, not the launch.
pub(crate) fn launch<S>(
    host: &impl LaunchHost,
    config: LaunchConfig<'_>,
    open: impl FnOnce(Options, Vec<Vec<u8>>) -> Result<S, Vec<u8>>,
) -> Result<S, Exit> {
    // No provider options: the job service has none to pass on.
    if !host.prepare_server("video") {
        return Err(Exit::USAGE);
    }
    let ttl = i64::try_from(config.ttl_seconds.unwrap_or(3600)).unwrap_or(0);
    if ttl == 0 {
        host.print_error(b"Error: --ttl must be a positive duration");
        return Err(Exit::USAGE);
    }
    if config.model.is_empty() {
        host.print_error(b"Error: --model <DIR> is required for video server");
        return Err(Exit::USAGE_HELP);
    }
    if host.check_only() {
        return Err(Exit::CHECKED);
    }
    host.load_started("video_inventory", config.model);
    let options = Options {
        storage_root: os::path(config.root.unwrap_or(b"video-jobs")),
        queue_capacity: 1,
        artifact_ttl: ttl,
    };
    let service = open(options, config.aliases).map_err(|reason| {
        host.print_error(&[b"Error enabling MiniMax H3 video service: ", &reason[..]].concat());
        Exit::FAILED
    })?;
    let mut details = String::from("model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy");
    if config.loras > 0 {
        details.push_str(&format!(" loras={}", config.loras));
    }
    host.load_completed(details.as_bytes(), false);
    Ok(service)
}

#[cfg(test)]
mod tests {
    use super::{LaunchConfig, launch};
    use gufo_serve_host::{Exit, LaunchHost, OpenFailure};
    use std::cell::RefCell;

    #[derive(Default)]
    struct Server {
        port_fails: bool,
        check_only: bool,
        refused: bool,
        log: RefCell<Vec<String>>,
    }

    impl Server {
        fn say(&self, line: String) {
            self.log.borrow_mut().push(line);
        }
    }

    impl LaunchHost for Server {
        fn parse_provider_options(&self) -> bool {
            unreachable!("the video server takes no provider options")
        }
        fn prepare_server(&self, subcommand: &str) -> bool {
            self.say(format!("prepare {subcommand}"));
            !self.port_fails
        }
        fn check_only(&self) -> bool {
            self.check_only
        }
        fn print_error(&self, line: &[u8]) {
            self.say(String::from_utf8_lossy(line).into_owned());
        }
        fn load_started(&self, kind: &str, _: &[u8]) {
            self.say(format!("started {kind}"));
        }
        fn open_runner(&self, _: &[u8]) -> Result<Vec<u8>, OpenFailure> {
            unreachable!("the launch opens the service itself")
        }
        fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
            assert!(!gpu_loaded);
            self.say(format!("completed {}", String::from_utf8_lossy(details)));
        }
    }

    fn start(
        server: &Server,
        model: &str,
        ttl_seconds: u64,
        loras: usize,
    ) -> (Result<(), Exit>, Vec<String>) {
        let config = LaunchConfig {
            model: model.as_bytes(),
            root: None,
            ttl_seconds: Some(ttl_seconds),
            aliases: vec![b"alias".to_vec()],
            loras,
        };
        let result = launch(server, config, |options, aliases| {
            assert_eq!(options.storage_root, std::path::Path::new("video-jobs"));
            assert_eq!((options.queue_capacity, options.artifact_ttl), (1, 1));
            assert_eq!(aliases, [b"alias"]);
            if server.refused { Err(b"no".to_vec()) } else { Ok(()) }
        });
        (result, server.log.take())
    }

    #[test]
    fn a_launch_serves_or_says_why_not() {
        const LONGEST: u64 = i64::MAX.unsigned_abs();
        let ttl = "Error: --ttl must be a positive duration";
        let model = "Error: --model <DIR> is required for video server";
        let checked = || Server { check_only: true, ..Server::default() };
        let bad_port = Server { port_fails: true, ..Server::default() };
        let refused = Server { refused: true, ..Server::default() };
        for (server, path, seconds, result, last) in [
            (bad_port, "", 0, Err(Exit::USAGE), "prepare video"),
            (checked(), "", 0, Err(Exit::USAGE), ttl),
            (checked(), "/m", LONGEST + 1, Err(Exit::USAGE), ttl),
            (checked(), "", LONGEST, Err(Exit::USAGE_HELP), model),
            (checked(), "/m", LONGEST, Err(Exit::CHECKED), "prepare video"),
            (refused, "/m", 1, Err(Exit::FAILED), "Error enabling MiniMax H3 video service: no"),
            (
                Server::default(),
                "/m",
                1,
                Ok(()),
                "completed model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy",
            ),
        ] {
            let (answer, log) = start(&server, path, seconds, 0);
            assert_eq!((answer, log.last().map(String::as_str)), (result, Some(last)));
        }
        let (_, log) = start(&Server::default(), "/m", 1, 2);
        assert!(log.last().is_some_and(|line| line.ends_with(" weights=lazy loras=2")));
    }
}
