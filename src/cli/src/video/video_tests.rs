use super::*;

fn parse(args: &[&str]) -> Result<Request, String> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    let parsed = command::parse::<Request>(command::command::<Request>(&[]), &args);
    parsed.map(|(request, _)| request).map_err(|error| error.to_string())
}

#[test]
fn an_option_is_not_read_as_a_value() {
    let request = parse(&[
        "--model=--preset",
        "--steps=7",
        "--preset=dev",
        "--frames-dir=frames",
        "--profile",
        "A fox",
        "",
        "runs",
    ])
    .unwrap();
    assert_eq!(request.model.as_deref(), Some(&b"--preset"[..]));
    assert_eq!((request.steps, request.seed), (Some(7), 42));
    assert_eq!((&request.preset[..], &request.kernel[..]), (&b"dev"[..], &b"row-parallel"[..]));
    assert!(request.profile);
    assert_eq!(request.prompt(), b"A fox  runs");
    let error = parse(&["--model", "--preset", "dev"]).unwrap_err();
    assert!(error.starts_with("error: a value is required for '--model <DIR>'"), "{error}");
    let help = parse(&["--help"]).unwrap_err();
    assert!(help.starts_with("Generate MiniMax H3 text-to-video on an AMD RDNA 3.5 GPU.\nSupply"));
}

#[test]
fn overrides_reject_partial_integers() {
    let error = |args: &[&str]| parse(args).unwrap_err();
    assert!(error(&["--steps=7junk"]).starts_with("error: invalid value '7junk' for '--steps"));
    assert!(error(&["--width", ""]).contains("for '--width <N>': cannot parse integer from empty"));
    assert!(error(&["--seed", ""]).contains("cannot parse integer from empty"));
    assert!(error(&["--seed=x"]).starts_with("error: invalid value 'x' for '--seed"));
}

/// A provider with one preset, `dev`, that refuses frames above 100, and
/// without a reason below 0.
fn preset(name: &[u8]) -> Result<Parameters, Vec<u8>> {
    if name != b"dev" {
        return Err(b"unknown preset".to_vec());
    }
    Ok(Parameters {
        preset: "development-256".into(),
        internal_width: 256,
        internal_height: 256,
        frames: 22,
        evaluations: 3,
        active_blocks: 48,
        reuse_interval: 1,
        decode_audio: false,
        mux: false,
        selected_frames: vec![0, 11, 21],
        ..Parameters::default()
    })
}

fn describe(p: &Parameters, seed: u64, sha256: &str) -> Result<Vec<u8>, Vec<u8>> {
    match p.frames {
        ..0 => Err(Vec::new()),
        0..=100 => Ok(format!("{seed} {sha256}").into_bytes()),
        _ => Err(b"too many frames".to_vec()),
    }
}

/// No reference gives a length.
fn no_length(_: &[Bytes]) -> Result<Option<i32>, Vec<u8>> {
    Ok(None)
}

/// `gufo video -m m --preset dev --frames-dir f "A fox"`, before `edit`.
fn resolved(edit: impl FnOnce(&mut Request)) -> Result<Resolved, String> {
    let mut request = parse(&["-m", "m", "--preset", "dev", "--frames-dir", "f", "A fox"]).unwrap();
    edit(&mut request);
    resolve(preset, no_length, describe, request).map_err(|error| String::from_utf8(error).unwrap())
}

fn refused(edit: impl FnOnce(&mut Request)) -> String {
    resolved(edit).unwrap_err()
}

#[test]
fn a_preset_without_overrides_is_kept() {
    let resolved = resolved(|_| {}).unwrap();
    assert_eq!(resolved.generation.parameters, preset(b"dev").unwrap());
    assert_eq!(
        String::from_utf8(resolved.description).unwrap(),
        // sha256sum of "A fox".
        "42 db5a6b08fd24c02110f00bbe881b938600150007feeb191b5657deaae9100074"
    );
    assert_eq!(resolved.parameters_path, b"f.parameters.json");
    assert_eq!(resolved.telemetry_path, b"f.telemetry.json");
}

#[test]
fn each_override_replaces_its_own_value() {
    let p = resolved(|request| {
        request.width = Some(1);
        request.height = Some(2);
        request.output_width = Some(3);
        request.output_height = Some(4);
        request.frames = Some(5);
        request.steps = Some(6);
        request.blocks = Some(7);
        request.reuse = Some(8);
        request.kernel = b"scalar".to_vec();
        request.selected_frames = Some(b"last,first,middle,3,first".to_vec());
        request.aspect_ratio = Some(b"16:9".to_vec());
    })
    .unwrap()
    .generation
    .parameters;
    let expected = Parameters {
        preset: "development-256".into(),
        internal_width: 1,
        internal_height: 2,
        output_width: 3,
        output_height: 4,
        frames: 5,
        evaluations: 6,
        active_blocks: 7,
        reuse_interval: 8,
        row_parallel_attention: false,
        decode_audio: false,
        mux: false,
        selected_frames: vec![0, 2, 3, 4],
        aspect_ratio: b"16:9".to_vec(),
    };
    assert_eq!(p, expected);
}

#[test]
fn the_other_values_reach_the_generation() {
    let generation = resolved(|request| {
        request.output = Some(b"o".to_vec());
        request.first_frame = Some(b"a.png".to_vec());
        request.last_frame = Some(b"b.png".to_vec());
        request.latents_dir = Some(b"l".to_vec());
        request.manifest = Some(Vec::new());
        request.profile = true;
    })
    .unwrap()
    .generation;
    assert_eq!(
        generation,
        Generation {
            model: b"m".to_vec(),
            output: b"o".to_vec(),
            first_frame: b"a.png".to_vec(),
            last_frame: b"b.png".to_vec(),
            references: Vec::new(),
            frames_dir: b"f".to_vec(),
            latents_dir: b"l".to_vec(),
            manifest: Some(Vec::new()),
            prompt: b"A fox".to_vec(),
            seed: 42,
            profile: true,
            parameters: preset(b"dev").unwrap(),
            loras: VideoLoras::default(),
        }
    );
}

#[test]
fn references_keep_their_order() {
    let request =
        parse(&["-m", "m", "--frames-dir", "f", "--reference", "b.mp4", "--reference", "a", "p"]);
    let generation = resolve(
        preset,
        no_length,
        describe,
        Request { preset: b"dev".to_vec(), ..request.unwrap() },
    );
    assert_eq!(generation.unwrap().generation.references, [&b"b.mp4"[..], b"a"]);
}

#[test]
fn a_video_is_as_long_as_the_sound_it_follows() {
    let frames = |mux: bool, args: &[&str]| {
        let preset = |_: &[u8]| Ok(Parameters { frames: 22, mux, ..Parameters::default() });
        let length = |references: &[Bytes]| match &references[0][..] {
            b"voice" => Ok(Some(56)),
            b"woman" => Ok(None),
            _ => Err(b"too short".to_vec()),
        };
        let mut all = vec!["-m", "m", "-o", "o", "--frames-dir", "f", "p"];
        all.extend(args);
        let resolved = resolve(preset, length, describe, parse(&all).unwrap());
        resolved.map(|resolved| resolved.generation.parameters.frames)
    };
    assert_eq!(frames(true, &["--reference", "voice"]), Ok(56));
    assert_eq!(frames(true, &["--reference", "woman"]), Ok(22));
    assert_eq!(frames(true, &["--reference", "hum"]), Err(b"too short".to_vec()));
    assert_eq!(frames(true, &["--reference", "hum", "--frames", "39"]), Ok(39));
    assert_eq!(frames(false, &["--reference", "hum"]), Ok(22), "only frames are written");
    assert_eq!(frames(true, &[]), Ok(22));
}

#[test]
fn reports_go_beside_the_muxed_output_or_where_asked() {
    let muxed = |request: Request| {
        let mux = |_: &[u8]| Ok(Parameters { frames: 22, ..Parameters::default() });
        resolve(mux, no_length, describe, request)
    };
    let request = parse(&["-m", "m", "-o", "out.mp4", "--frames-dir", "f", "p"]).unwrap();
    let resolved = muxed(request.clone()).unwrap();
    assert_eq!(resolved.parameters_path, b"out.mp4.parameters.json");
    assert_eq!(resolved.telemetry_path, b"out.mp4.telemetry.json");
    let asked = Request {
        parameters: Some(b"p.json".to_vec()),
        report: Some(b"t.json".to_vec()),
        ..request.clone()
    };
    let resolved = muxed(asked).unwrap();
    assert_eq!(resolved.parameters_path, b"p.json");
    assert_eq!(resolved.telemetry_path, b"t.json");

    let error = |request| String::from_utf8(muxed(request).unwrap_err()).unwrap();
    let no_output = Request { output: None, ..request.clone() };
    assert_eq!(error(no_output), "the selected H3 preset requires --output");
    let no_audio = Request { no_audio: true, ..request.clone() };
    assert_eq!(error(no_audio), "--no-audio requires --no-mux");
    let silent = Request { no_audio: true, no_mux: true, ..request };
    let p = muxed(silent).unwrap().generation.parameters;
    assert!(!p.decode_audio && !p.mux);
}

#[test]
fn refusals_come_in_order() {
    let kernel = "--attention-kernel must be row-parallel or scalar";
    let needs_model = "MiniMax H3 video requires --model and a prompt";
    assert_eq!(refused(|request| request.preset = b"x".to_vec()), "unknown preset");
    assert_eq!(refused(|request| request.kernel = b"fast".to_vec()), kernel);
    assert_eq!(refused(|request| request.words.clear()), needs_model);
    assert_eq!(refused(|request| request.model = None), needs_model);
    assert_eq!(
        refused(|request| {
            request.last_frame = Some(b"a.png".to_vec());
            request.reference = vec![b"b.png".to_vec()];
        }),
        "--reference can't be combined with --first-frame or --last-frame"
    );
    assert_eq!(
        refused(|request| {
            request.first_frame = Some(b"a.png".to_vec());
            request.aspect_ratio = Some(b"1:1".to_vec());
        }),
        "the keyframes set the aspect ratio; leave --aspect-ratio out"
    );
    assert_eq!(refused(|request| request.frames_dir = None), "--no-mux requires --frames-dir");
    assert_eq!(refused(|request| request.frames = Some(101)), "too many frames");
    assert_eq!(refused(|request| request.frames = Some(-1)), "");
    // The kernel comes before the frame list, the list before the model.
    let both = |request: &mut Request| {
        request.model = None;
        request.selected_frames = Some(b"x".to_vec());
    };
    assert_eq!(refused(both), "invalid MiniMax H3 selected frame: x");
    for item in ["", "+1", " 1", "1x", "2147483648", "First"] {
        assert_eq!(
            refused(|request| request.selected_frames = Some(format!("0,{item}").into_bytes())),
            format!("invalid MiniMax H3 selected frame: {item}")
        );
    }
    let negative = resolved(|request| request.selected_frames = Some(b"-1".to_vec())).unwrap();
    assert_eq!(negative.generation.parameters.selected_frames, [-1]);
}

#[test]
fn the_telemetry_report_is_written_and_shown_with_profile() {
    let file = std::env::temp_dir().join(format!("gufo-telemetry-{}.json", std::process::id()));
    let command = |path: &std::path::Path, profile| {
        resolved(|request| {
            request.report = Some(path.to_string_lossy().into_owned().into_bytes());
            request.profile = profile;
        })
        .unwrap()
    };
    let telemetry = || Ok(b"{}\n".to_vec());
    assert_eq!(command(&file, false).finish(telemetry()), (0, Vec::new()));
    assert_eq!(std::fs::read(&file).unwrap(), b"{}\n");
    assert_eq!(command(&file, true).finish(telemetry()), (0, b"{}\n".to_vec()));
    let cancelled = Err((130, b"cancelled".to_vec()));
    let failed = (130, b"Error: cancelled\n".to_vec());
    assert_eq!(command(&file, true).finish(cancelled), failed);
    std::fs::remove_file(&file).unwrap();
    // A directory in the report's place.
    std::fs::create_dir(&file).unwrap();
    let (code, text) = command(&file, true).finish(telemetry());
    std::fs::remove_dir(&file).unwrap();
    assert_eq!((code, text.starts_with(b"Error: cannot publish H3 report: ")), (1, true));
}
