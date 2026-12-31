use super::*;
use crate::options::provider::Declared;
use gufo_image_service::Schedule;
use gufo_program_model::GufoCliLoraFile;

fn declared() -> Vec<Declared> {
    vec![Declared {
        name: b"--fast".to_vec(),
        boolean: true,
        hint: b"VALUE".to_vec(),
        description: b"(p)".to_vec(),
    }]
}

/// The request of `gufo serve MODALITY ARGS`, or clap's message.
fn parsed(modality: &str, args: &[&str]) -> Result<Request, String> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    let modality = modality.as_bytes();
    let read = reader(modality).read;
    read(modality, &declared(), &args).map_err(|error| error.to_string())
}

fn llm(args: &[&str]) -> (Server, text::Config) {
    let request = parsed("llm", args).unwrap();
    match request.modality {
        Modality::Text(config) => (request.server, *config),
        other => panic!("{other:?}"),
    }
}

fn speech(modality: &str, args: &[&str]) -> speech::Config {
    match parsed(modality, args).unwrap().modality {
        Modality::Speech(config) => config,
        other => panic!("{other:?}"),
    }
}

fn image(args: &[&str]) -> image::Config {
    match parsed("image", args).unwrap().modality {
        Modality::Image(config) => config,
        other => panic!("{other:?}"),
    }
}

#[test]
fn text_options_keep_defaults_unless_given() {
    let line = ["-m", "a.gguf", "-t", "0.5", "--served-model-name", "x", "--fast", "-j", "2"];
    let tokens = parsed("llm", &line).unwrap().provider_options;
    let (server, config) = llm(&line);
    assert_eq!(server.session_count, Some(2));
    assert_eq!(tokens, [b"--fast".to_vec()]);
    assert_eq!(config.model.as_deref(), Some(&b"a.gguf"[..]));
    assert_eq!(config.sampling.temperature, Some(0.5));
    assert_eq!(config.sampling.top_p, None);
    assert_eq!(config.served_model_names, [b"x".to_vec()]);
    assert_eq!(config.max_pending_requests_per_client, None);
}

#[test]
fn the_ram_cache_is_off_or_a_byte_count() {
    let cache = |line: &[&str]| {
        let line = [&["-m", "a.gguf"], line].concat();
        let (_, config) = llm(&line);
        let (ffi, _arrays) = config.ffi();
        (ffi.cache_ram_off, ffi.cache_ram_bytes.set.then_some(ffi.cache_ram_bytes.value))
    };
    assert_eq!(cache(&[]), (false, None));
    assert_eq!(cache(&["--cache-ram-bytes", "off"]), (true, None));
    assert_eq!(cache(&["--cache-ram-bytes", "0"]), (false, Some(0)));
    assert_eq!(cache(&["--cache-ram-bytes", "17179869184"]), (false, Some(1 << 34)));
}

#[test]
fn log_levels_cross_as_the_log_counts_them() {
    let level = |line: &[&str]| {
        let line = [&["-m", "a.gguf"], line].concat();
        let (server, _) = llm(&line);
        let level = server.ffi().log_level;
        level.set.then_some(level.value)
    };
    assert_eq!(level(&[]), None);
    for (number, name) in ["debug", "info", "warn", "error"].into_iter().enumerate() {
        assert_eq!(level(&["--log-level", name]), Some(number as u64), "{name}");
    }
}

#[test]
fn the_limit_per_client_follows_max_pending() {
    let limits = |line: &[&str]| {
        let line = [&["-m", "a.gguf"], line].concat();
        let (_, config) = llm(&line);
        let (ffi, _arrays) = config.ffi();
        let given = |value: gufo_program_model::GufoCliUnsigned| value.set.then_some(value.value);
        (given(ffi.max_pending_requests), given(ffi.max_pending_requests_per_client))
    };
    assert_eq!(limits(&[]), (None, None));
    assert_eq!(limits(&["--max-pending", "3"]), (Some(3), Some(3)));
    assert_eq!(limits(&["--max-pending-per-client", "2"]), (None, Some(2)));
    assert_eq!(
        limits(&["--max-pending", "9", "--max-pending-per-client", "2"]),
        (Some(9), Some(2))
    );
}

#[test]
fn text_tp_options_reach_the_config() {
    let (_, config) = llm(&[
        "-m",
        "a.gguf",
        "--tp-world-size",
        "2",
        "--tp-rank",
        "1",
        "--tp-peer",
        "10.0.0.1:29600",
        "--tp-token-file",
        "/run/tp.token",
        "--tp-transport",
        "rdma",
        "--tp-rdma-device",
        "rdma0",
        "--tp-rdma-port",
        "2",
        "--tp-gid-index",
        "3",
    ]);
    let bytes = |text: &str| Some(text.as_bytes().to_vec());
    let expected = text::Tp {
        tp_world_size: Some(2),
        tp_rank: Some(1),
        tp_bind: None,
        tp_peer: bytes("10.0.0.1:29600"),
        tp_token_file: bytes("/run/tp.token"),
        tp_transport: bytes("rdma"),
        tp_rdma_device: bytes("rdma0"),
        tp_rdma_port: Some(2),
        tp_gid_index: Some(3),
    };
    assert_eq!(config.tp, expected);
    let (request, _arrays) = config.ffi();
    assert_eq!((request.tp_rdma_port.value, request.tp_gid_index.value), (2, 3));
    assert!(config.tp.given());
    let (_, plain) = llm(&["-m", "a.gguf"]);
    assert_eq!(plain.tp, text::Tp::default());
    assert!(!plain.tp.given());
    // An option given with its default value is still given; the world size
    // alone is not a TP option.
    for given in [&["--tp-rank", "0"][..], &["--tp-transport", "tcp"], &["--tp-rdma-port", "1"]] {
        assert!(llm(given).1.tp.given(), "{given:?}");
    }
    assert!(!llm(&["-m", "a.gguf", "--tp-world-size", "1"]).1.tp.given());
}

#[test]
fn cache_events_is_an_off_by_default_flag() {
    let parse = |argv: &[&str]| llm(argv).1;
    assert!(!parse(&["-m", "a.gguf"]).cache_events);
    assert!(parse(&["-m", "a.gguf", "--cache-events"]).cache_events);
}

#[test]
fn cache_min_tokens_is_unset_by_default() {
    let min = |argv: &[&str]| llm(argv).1.cache_min_tokens;
    assert_eq!(min(&["-m", "a.gguf"]), None);
    assert_eq!(min(&["-m", "a.gguf", "--cache-min-tokens", "0"]), Some(0));
    assert_eq!(min(&["-m", "a.gguf", "--cache-min-tokens", "4096"]), Some(4096));
}

#[test]
fn cache_disk_max_age_takes_a_unit() {
    let max_age = |value: &str| {
        llm(&["-m", "a.gguf", "--cache-disk-max-age", value]).1.cache_disk_max_age_seconds
    };
    assert_eq!(max_age("45s"), Some(45));
    assert_eq!(max_age("90m"), Some(5400));
    assert_eq!(max_age("24h"), Some(86400));
    assert_eq!(max_age("7d"), Some(604800));
    let (_, plain) = llm(&["-m", "a.gguf"]);
    assert_eq!(plain.cache_disk_max_age_seconds, None);
    for invalid in ["", "24", "h", "0h", "-1h", "+1h", "1.5h", "1H", "1 h", "1w", "1hm"] {
        assert_eq!(text::duration_seconds(invalid.as_bytes()), None, "{invalid:?}");
        let line = format!("--cache-disk-max-age={invalid}");
        let message = "must be a positive whole number followed by s, m, h or d, such as 24h";
        let error = error("llm", &[&line]);
        // clap has its own words for an empty value.
        assert!(error.ends_with(message) || invalid.is_empty(), "{error}");
    }
    // Seconds that fit a signed 64-bit count, and no more.
    assert_eq!(text::duration_seconds(b"9223372036854775807s"), Some(i64::MAX as u64));
    assert_eq!(text::duration_seconds(b"9223372036854775808s"), None);
    assert_eq!(text::duration_seconds(b"106751991167301d"), None);
}

/// The first line of clap's message, after `error: `.
fn error(modality: &str, args: &[&str]) -> String {
    let text = parsed(modality, args).unwrap_err();
    text.lines().next().unwrap().strip_prefix("error: ").unwrap().to_owned()
}

#[test]
fn values_report_their_errors() {
    for (modality, line, message) in [
        (
            "llm",
            &["--served-model-name=a", "--served-model-name", "a"][..],
            "duplicate --served-model-name",
        ),
        (
            "llm",
            &["--cache-ram-bytes=-1"],
            "invalid value '-1' for '--cache-ram-bytes <N|off>': must be off or a byte count (0 = \
             auto)",
        ),
        ("rerank", &["--log-level=loud"], "invalid value 'loud' for '--log-level <LEVEL>'"),
        ("tts", &["--voice-lang", "a=en", "--voice-lang=a=it"], "duplicate --voice-lang name"),
        (
            "tts",
            &["--voice", "ab"],
            "invalid value 'ab' for '--voice <NAME=PATH>': must be NAME=VALUE",
        ),
        (
            "tts",
            &["--voice", "a="],
            "invalid value 'a=' for '--voice <NAME=PATH>': must be NAME=VALUE",
        ),
        (
            "tts",
            &["--voice", "=x"],
            "invalid value '=x' for '--voice <NAME=PATH>': must be NAME=VALUE",
        ),
        (
            "image",
            &["--lora-default", "a:"],
            "invalid value 'a:' for '--lora-default <NAME:SCALE>': must be NAME:SCALE",
        ),
        (
            "image",
            &["--lora-sigmas", "a:1,"],
            "invalid value 'a:1,' for '--lora-sigmas <NAME:SIGMAS>': \
             must be NAME:[shift:]S,S,...",
        ),
        ("rerank", &["-j", "1"], "unexpected argument '-j' found"),
        ("asr", &["--voice", "a=b"], "unexpected argument '--voice' found"),
        (
            "llm",
            &["-c", "4294967296"],
            "invalid value '4294967296' for '--context <N>': 4294967296 is not in 0..=4294967295",
        ),
        ("llm", &["--mmproj="], "a value is required for '--mmproj <PATH>' but none was supplied"),
        (
            "llm",
            &["-c", "1", "-c", "2"],
            "the argument '--context <N>' cannot be used multiple times",
        ),
    ] {
        assert_eq!(error(modality, line), message, "{line:?}");
    }
}

#[test]
fn names_and_values_keep_their_order_and_bytes() {
    let tts = speech("tts", &["--voice", "b=x=y", "--voice=a=z", "--served-model-name="]);
    let pair = |name: &str, value: &str| (name.as_bytes().to_vec(), value.as_bytes().to_vec());
    assert_eq!(tts.voices, [pair("b", "x=y"), pair("a", "z")]);
    assert!(tts.served_model_names.is_empty());
    assert_eq!(tts.ffi().0.context, 4096);
    assert_eq!(speech("asr", &[]).ffi().0.context, 1024);
}

#[test]
fn negative_numbers_are_values() {
    let (_, config) = llm(&[
        "--seed",
        "-1",
        "--frequency-penalty",
        "-0.5",
        "--presence-penalty=-2",
        "-n",
        "-1",
        "--reasoning-budget",
        "-1",
    ]);
    assert_eq!((config.sampling.seed, config.max_tokens), (Some(-1), Some(-1)));
    assert_eq!(config.sampling.frequency_penalty, Some(-0.5));
    assert_eq!(config.sampling.presence_penalty, Some(-2.0));
    assert_eq!(config.reasoning_budget, Some(-1));
}

#[test]
fn modality_defaults_set_by_the_command_line() {
    let request = parsed("image", &["--lora-default=a:b:0.5"]).unwrap();
    assert_eq!(request.server.max_request_bytes, None);
    let config = image(&["--lora-default=a:b:0.5"]);
    assert_eq!(config.lora_defaults, [(b"a:b".to_vec(), 0.5)]);
    assert_eq!(config.steps_default, None);
    let config = image(&["--lora-sigmas=a:shift:1,0.75", "--lora-sigmas", "b:1.0,0.5"]);
    let schedule = |sigmas: [f32; 2], shift| Schedule { sigmas: sigmas.to_vec(), shift };
    assert_eq!(
        config.lora_sigmas,
        [
            (b"a".to_vec(), schedule([1.0, 0.75], true)),
            (b"b".to_vec(), schedule([1.0, 0.5], false))
        ]
    );
    for (value, steps) in [("2", 2), ("20", 20), ("100", 100)] {
        assert_eq!(image(&["--steps-default", value]).steps_default, Some(steps));
    }
    for value in ["1", "101", "0", "x", "8.0", "", "18446744073709551617"] {
        let error = error("image", &[&format!("--steps-default={value}")]);
        assert!(error.contains("'--steps-default <N>'"), "{value}: {error}");
    }
    assert!(parsed("video", &["--help"]).unwrap_err().starts_with("Start the MiniMax H3"));
    assert_eq!(provider_command(b"video"), b"");
    assert_eq!(provider_command(b"llm"), b"serve");
}

#[test]
#[allow(unsafe_code)]
fn video_loras_keep_the_order_of_the_command_line() {
    let loras = |line: &[&str]| match parsed("video", line).unwrap().modality {
        Modality::Video(config) => {
            let read = |lora: &GufoCliLoraFile| {
                assert_eq!(lora.kind, 0);
                // SAFETY: `config`, which owns the path, outlives this call.
                let path = unsafe { lora.path.get() }.unwrap();
                (String::from_utf8(path.to_vec()).unwrap(), lora.scale)
            };
            config.loras.ffi().iter().map(read).collect::<Vec<_>>()
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(loras(&[]), []);
    let line = ["--lora-scaled", "c:/a:0.5,b:-1", "--lora", "c,d", "--lora-scaled=e:2"];
    let expected = [("c:/a", 0.5), ("b", -1.0), ("c", 1.0), ("d", 1.0), ("e", 2.0)];
    assert_eq!(loras(&line), expected.map(|(path, scale)| (path.to_string(), scale)));
    let error = parsed("video", &["--lora-scaled", "a"]).unwrap_err();
    assert!(error.contains("expected PATH:SCALE"), "{error}");
}

/// The IDs `asr` and the modalities without sessions leave out exist.
#[test]
fn each_modality_describes_its_own_options() {
    let help = |modality: &[u8]| {
        String::from_utf8(command::help((reader(modality).command)(modality, &[]))).unwrap()
    };
    let (tts, asr, llm) = (help(b"tts"), help(b"asr"), help(b"llm"));
    assert!(tts.contains("--voice-text") && !asr.contains("--voice"), "{asr}");
    assert!(asr.contains("Speech recognition model") && asr.contains("(default: 1024)"), "{asr}");
    assert!(llm.contains("--sessions <N>") && !tts.contains("--sessions"), "{llm}");
    assert!(llm.contains("\nSampling Defaults:\n") && !llm.contains("\nSampling:\n"), "{llm}");
    for (modality, _, about) in MODALITIES {
        let help = help(modality.as_bytes());
        assert!(help.starts_with(about), "{help}");
        assert!(help.contains(&format!("Usage: gufo serve {modality} [OPTIONS]\n")), "{help}");
    }
}

#[test]
fn the_identity_has_no_path() {
    let model = ["--model", "/home/me/models/voice/"];
    let named = speech("tts", &[&model[..], &["--served-model-name", "x"]].concat());
    assert_eq!(Modality::Speech(named).identity(), ("tts", "x".to_owned()));
    assert_eq!(Modality::Speech(speech("asr", &model)).identity(), ("asr", "voice".to_owned()));
}

#[test]
fn overview_lists_every_modality() {
    let text = String::from_utf8(overview()).unwrap();
    assert!(text.contains("Usage: gufo serve [OPTIONS] [COMMAND]\n"), "{text}");
    assert!(text.contains("--log-level <LEVEL>"), "{text}");
    assert!(text.contains("\n  embedding          Serve EmbeddingGemma 2"), "{text}");
    assert!(text.contains("\n  frame-postprocess  Serve upscaling"), "{text}");
    assert!(text.contains("-h, --help"), "{text}");
}

#[test]
fn the_environment_gives_the_host_and_port_the_command_line_leaves_out() {
    let resolved = |server: &Server, host: Option<&str>, port: Option<&str>| {
        let server = server.resolved(|name| {
            let value = if name == "HOST" { host } else { port };
            value.map(|value| value.as_bytes().to_vec())
        });
        (server.host, server.port)
    };
    let unset = Server::default();
    assert_eq!(resolved(&unset, None, None), (None, None));
    assert_eq!(resolved(&unset, Some(""), Some("")), (None, None));
    assert_eq!(resolved(&unset, Some("::1"), Some("81")), (Some(b"::1".to_vec()), Some(81)));
    let given = Server { host: Some(b"h".to_vec()), port: Some(7), ..Server::default() };
    assert_eq!(resolved(&given, Some("::1"), Some("81")), (Some(b"h".to_vec()), Some(7)));
    for (text, port) in [
        ("0", Some(0)),
        ("-5", Some(-5)),
        ("0080", Some(80)),
        ("2147483648", Some(i32::MAX)),
        ("99999999999999999999", Some(i32::MAX)),
        ("-3000000000", Some(i32::MIN)),
        ("8080abc", None),
        ("+80", None),
        (" 80", None),
        ("-", None),
        ("--5", None),
    ] {
        assert_eq!(resolved(&unset, None, Some(text)).1, port, "{text}");
    }
}
