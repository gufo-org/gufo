use super::*;
use crate::provider::Declared;

fn args<'a>(args: &[&'a str]) -> Vec<&'a [u8]> {
    args.iter().map(|arg| arg.as_bytes()).collect()
}

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn declared() -> Vec<Declared> {
    vec![Declared {
        name: b"--fast".to_vec(),
        boolean: true,
        hint: b"VALUE".to_vec(),
        description: b"(p)".to_vec(),
    }]
}

#[test]
fn text_options_keep_defaults_unless_given() {
    let parsed = text::parse(
        &args(&["-m", "a.gguf", "-t", "0.5", "--served-model-name", "x", "--fast", "-j", "2"]),
        &declared(),
        &float,
    )
    .unwrap()
    .unwrap();
    let (server, tokens, config) = parsed;
    assert_eq!(server.session_count, Some(2));
    assert_eq!(tokens, [b"--fast".to_vec()]);
    assert_eq!(config.model, b"a.gguf");
    assert_eq!(config.sampling.temperature, Some(0.5));
    assert_eq!(config.sampling.top_p, None);
    assert_eq!(config.served_model_names, [b"x".to_vec()]);
    assert_eq!(config.max_pending_requests_per_client, None);
}

#[test]
fn text_tp_options_reach_the_config() {
    let (_, _, config) = text::parse(
        &args(&[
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
            "--tp-gid-index",
            "3",
        ]),
        &[],
        &float,
    )
    .unwrap()
    .unwrap();
    assert_eq!(config.tp_world_size, Some(2));
    assert_eq!(config.tp_rank, Some(1));
    assert_eq!(config.tp_peer, b"10.0.0.1:29600");
    assert!(config.tp_bind.is_empty());
    assert_eq!(config.tp_token_file, b"/run/tp.token");
    assert_eq!(config.tp_transport, b"rdma");
    assert_eq!(config.tp_rdma_device, b"rdma0");
    assert_eq!(config.tp_rdma_port, None);
    assert_eq!(config.tp_gid_index, Some(3));
    assert!(config.tp_options_given);
    let (_, _, plain) = text::parse(&args(&["-m", "a.gguf"]), &[], &float).unwrap().unwrap();
    assert_eq!((plain.tp_world_size, plain.tp_rank), (None, None));
    assert!(!plain.tp_options_given);
    // An option given with its default value is still given; the world size
    // alone is not a TP option.
    for given in [&["--tp-rank", "0"][..], &["--tp-transport", "tcp"], &["--tp-rdma-port", "1"]] {
        let argv: Vec<&str> = ["-m", "a.gguf"].into_iter().chain(given.iter().copied()).collect();
        let (_, _, config) = text::parse(&args(&argv), &[], &float).unwrap().unwrap();
        assert!(config.tp_options_given, "{given:?}");
    }
    let (_, _, world) = text::parse(&args(&["-m", "a.gguf", "--tp-world-size", "1"]), &[], &float)
        .unwrap()
        .unwrap();
    assert!(!world.tp_options_given);
}

#[test]
fn cache_disk_max_age_takes_a_unit() {
    let max_age = |value: &str| {
        let (_, _, config) =
            text::parse(&args(&["-m", "a.gguf", "--cache-disk-max-age", value]), &[], &float)
                .unwrap()
                .unwrap();
        config.cache_disk_max_age_seconds
    };
    assert_eq!(max_age("45s"), Some(45));
    assert_eq!(max_age("90m"), Some(5400));
    assert_eq!(max_age("24h"), Some(86400));
    assert_eq!(max_age("7d"), Some(604800));
    let (_, _, plain) = text::parse(&args(&["-m", "a.gguf"]), &[], &float).unwrap().unwrap();
    assert_eq!(plain.cache_disk_max_age_seconds, None);
    for invalid in ["", "24", "h", "0h", "-1h", "+1h", "1.5h", "1H", "1 h", "1w", "1hm"] {
        assert_eq!(text::duration_seconds(invalid.as_bytes()), None, "{invalid:?}");
        assert_eq!(
            error(text::parse(&args(&["--cache-disk-max-age", invalid]), &[], &float)),
            format!(
                "--cache-disk-max-age must be a positive whole number followed by s, m, h or \
d, such as 24h, not '{invalid}'"
            )
        );
    }
    // Seconds that fit a signed 64-bit count, and no more.
    assert_eq!(text::duration_seconds(b"9223372036854775807s"), Some(i64::MAX as u64));
    assert_eq!(text::duration_seconds(b"9223372036854775808s"), None);
    assert_eq!(text::duration_seconds(b"106751991167301d"), None);
}

/// The first line of clap's message, after `error: `.
fn error<T>(result: Result<T, Vec<u8>>) -> String {
    let text = String::from_utf8(result.err().unwrap()).unwrap();
    text.lines().next().unwrap().strip_prefix("error: ").unwrap().to_owned()
}

#[test]
fn custom_options_report_their_errors() {
    assert_eq!(
        error(text::parse(
            &args(&["--served-model-name=a", "--served-model-name", "a"]),
            &[],
            &float
        )),
        "duplicate --served-model-name"
    );
    assert_eq!(
        error(text::parse(&args(&["--cache-ram-bytes", "-1"]), &[], &float)),
        "--cache-ram-bytes must be off or a byte count (0 = auto), not '-1'"
    );
    assert_eq!(
        error(rerank::parse(&args(&["--log-level=loud"]), &[], &float)),
        "--log-level must be error, warn, info or debug"
    );
    assert_eq!(
        error(speech::parse(
            b"tts",
            &args(&["--voice-lang", "a=en", "--voice-lang=a=it"]),
            &[],
            &float
        )),
        "duplicate --voice-lang name"
    );
    assert_eq!(
        error(speech::parse(b"tts", &args(&["--voice", "=x"]), &[], &float)),
        "--voice expects NAME=VALUE"
    );
    assert_eq!(
        error(image::parse(&args(&["--lora-default", "a:"]), &[], &float, &float)),
        "--lora-default expects NAME:SCALE"
    );
    assert_eq!(
        error(rerank::parse(&args(&["-j", "1"]), &[], &float)),
        "unexpected argument '-j' found"
    );
    assert_eq!(
        error(text::parse(&args(&["-c", "4294967296"]), &[], &float)),
        "invalid value '4294967296' for '--context <N>': not an unsigned 32-bit integer"
    );
}

#[test]
fn modality_defaults_set_by_the_command_line() {
    let (server, _, config) =
        image::parse(&args(&["--lora-default=a:b:0.5"]), &[], &float, &float).unwrap().unwrap();
    assert_eq!(server.max_request_bytes, None);
    assert_eq!(config.lora_defaults, [(b"a:b".to_vec(), 0.5)]);
    assert_eq!(config.steps_default, None);
    for (value, steps) in [("2", 2), ("20", 20), ("100", 100)] {
        let (_, _, config) =
            image::parse(&args(&["--steps-default", value]), &[], &float, &float).unwrap().unwrap();
        assert_eq!(config.steps_default, Some(steps));
    }
    for value in ["1", "101", "0", "x", "8.0", "", "18446744073709551617"] {
        assert_eq!(
            error(image::parse(&args(&[&format!("--steps-default={value}")]), &[], &float, &float)),
            "--steps-default must be an integer from 2 to 100",
            "{value}"
        );
    }
    let (_, _, config) = speech::parse(b"asr", &args(&[]), &[], &float).unwrap().unwrap();
    assert_eq!(config.context, 1024);
    assert!(speech::parse(b"asr", &args(&["--voice", "a=b"]), &[], &float).is_err());
    assert!(video::parse(&args(&["--help"]), &float).unwrap().is_none());
}

#[test]
fn overview_lists_every_modality() {
    let text = String::from_utf8(overview()).unwrap();
    assert!(text.contains("Usage: gufo serve [OPTIONS] [COMMAND]\n"), "{text}");
    assert!(text.contains("--cors-origin <ORIGIN>"), "{text}");
    assert!(text.contains("--log-level <LEVEL>"), "{text}");
    assert!(text.contains("\n  embedding          Serve EmbeddingGemma 2"), "{text}");
    assert!(text.contains("\n  frame-postprocess  Serve upscaling"), "{text}");
    assert!(text.contains("-h, --help"), "{text}");
}

#[test]
fn cors_origin_validates_and_reaches_server_config() {
    let (plain, _, _) = text::parse(&args(&["-m", "a.gguf"]), &[], &float).unwrap().unwrap();
    assert_eq!(plain.cors_origin, None);
    assert!(!plain.ffi().cors_origin.set);

    let exact_max = format!("https://{}.test", "a".repeat(243));
    assert_eq!(exact_max.len(), 256);
    for valid in [
        "*",
        "none",
        "http://localhost:3000",
        "https://app.example.com",
        "http://[::1]:8080",
        "https://[::1]",
        "http://[::ffff:127.0.0.1]:8080",
        "onlyoffice://plugin",
        "chrome-extension://abcdefghijklmnop",
        exact_max.as_str(),
    ] {
        let (server, _, _) =
            text::parse(&args(&["--cors-origin", valid, "-m", "a.gguf"]), &[], &float)
                .unwrap()
                .unwrap();
        assert_eq!(server.cors_origin.as_deref(), Some(valid.as_bytes()), "{valid}");
        assert!(server.ffi().cors_origin.set, "{valid}");
    }
    let (embed_server, _, _) =
        embedding::parse(&args(&["--cors-origin=none", "-m", "/dir"]), &[], &float)
            .unwrap()
            .unwrap();
    assert_eq!(embed_server.cors_origin.as_deref(), Some(&b"none"[..]));

    let too_long = format!("https://{}.test", "a".repeat(244));
    assert_eq!(too_long.len(), 257);
    for invalid in [
        "",
        "NONE",
        "null",
        "HTTPS://app.example.com",
        "https://App.Example.com",
        "http://example.com:80",
        "https://example.com:443",
        "http://[::1]:80",
        "https://[::1]:443",
        "http://:8080",
        "http://host:",
        "http://host:0",
        "http://host:08080",
        "http://host:65536",
        "http://host:abc",
        "http://[]",
        "http://[:]",
        "http://[:::]",
        "http://[::1",
        "http://[::1]extra",
        "http://[1234]",
        "http://[1:2:3:4:5:6:7:8:9]",
        "http://[...:]/",
        "http://[not-ipv6]",
        "http://-",
        "http://-a.test",
        "http://a-.test",
        "http://a.test.",
        "http://host;evil=1",
        "http://<script>",
        "http://.example.com",
        "http://example..com",
        "http://localhost:3000/",
        "https://app.example.com/path",
        "https://app.example.com?q=1",
        "https://app.example.com#frag",
        "https://user@app.example.com",
        "https://*.example.com",
        "https://a.example.com,https://b.example.com",
        "https://a.example.com\r\nX-Test: 1",
        "https://a.example.com ",
        "1http://a.example.com",
        "https://",
        too_long.as_str(),
    ] {
        assert_eq!(
            error(text::parse(&args(&["--cors-origin", invalid, "-m", "a.gguf"]), &[], &float)),
            "--cors-origin must be *, none, or an origin (scheme://host[:port])",
            "{invalid:?}"
        );
    }
}
