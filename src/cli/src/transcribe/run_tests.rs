use super::*;
use std::cell::Cell;
use std::path::PathBuf;

/// A model that fails or changes its text at the run a test names.
#[derive(Default)]
struct Fake {
    calls: Vec<String>,
    runs: usize,
    fail_at: usize,
    change_at: usize,
    interrupted: bool,
    catching: Cell<bool>,
    supports_live: bool,
    refuse_live: bool,
    claimed: Option<Provider>,
    fallback: Option<Provider>,
}

const PROVIDER: Provider = Provider { opens: true, takes_mmproj: true };

/// A model that a provider claims.
fn claiming() -> Fake {
    Fake { claimed: Some(PROVIDER), ..Fake::default() }
}

impl Engine for Fake {
    fn create(&mut self, provider_options: &[Vec<u8>]) -> Result<(), Vec<u8>> {
        self.calls.push("create".into());
        if provider_options.is_empty() { Ok(()) } else { Err(b"bad option".to_vec()) }
    }
    fn probe(&mut self, model: &[u8]) -> Option<Provider> {
        self.calls.push(format!("probe {}", String::from_utf8_lossy(model)));
        self.claimed
    }
    fn find(&mut self, id: &[u8]) -> Option<Provider> {
        self.calls.push(format!("find {}", String::from_utf8_lossy(id)));
        self.fallback
    }
    fn load(&mut self, model: &[u8], mmproj: &[u8], capacity: u64) -> Result<Loaded, Vec<u8>> {
        let [model, mmproj] = [model, mmproj].map(String::from_utf8_lossy);
        self.calls.push(format!("load {model} {mmproj} {capacity}"));
        if model == "bad" {
            return Err(b"no weights".to_vec());
        }
        Ok(Loaded { default_new_tokens: 300, supports_live: self.supports_live })
    }
    fn run(&mut self, file: &[u8], options: &Options) -> Result<Transcript, Vec<u8>> {
        assert!(self.catching.get());
        self.runs += 1;
        self.calls.push(format!("run {} {}", file.len(), options.maximum_new_tokens));
        if self.runs == self.fail_at {
            return Err(b"no".to_vec());
        }
        let text = if self.runs == self.change_at { b"other".to_vec() } else { b"text".to_vec() };
        #[allow(clippy::cast_precision_loss)]
        let timings = Timings { total_ms: self.runs as f64, ..Timings::default() };
        Ok(Transcript { text, timings, ..Transcript::default() })
    }
    fn facts(&mut self) -> Result<Vec<u8>, Vec<u8>> {
        self.calls.push("facts".into());
        Ok(b"{}".to_vec())
    }
    fn live_audio(&mut self, _: &[u8]) -> Result<(usize, u32), Vec<u8>> {
        // The audio is decoded before Ctrl-C is caught.
        assert!(!self.catching.get());
        Ok((250, 1000))
    }
    fn live_open(&mut self, _: &Options) -> Result<(), Vec<u8>> {
        assert!(self.catching.get());
        self.calls.push("open".into());
        if self.refuse_live { Err(b"no stream".to_vec()) } else { Ok(()) }
    }
    fn live_push(
        &mut self,
        begin: usize,
        count: usize,
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<(), Vec<u8>> {
        self.runs += 1;
        self.calls.push(format!("push {begin} {count}"));
        on_text(b"");
        if self.runs == self.fail_at { Err(b"no".to_vec()) } else { Ok(()) }
    }
    fn live_finish(&mut self, _: &mut dyn FnMut(&[u8])) -> Result<(), Vec<u8>> {
        self.calls.push("finish".into());
        Ok(())
    }
    fn live_text(&mut self) -> Vec<u8> {
        self.calls.push("text".into());
        b"live".to_vec()
    }
    fn catch_interrupt(&self, on: bool) {
        assert_ne!(self.catching.replace(on), on);
    }
    fn interrupted(&self) -> bool {
        self.interrupted
    }
    fn native(&self, path: &[u8]) -> Vec<u8> {
        path.to_vec()
    }
}

/// A file of `bytes`, removed at the end of the test.
struct Audio(PathBuf);

impl Audio {
    fn new(test: &str, bytes: &[u8]) -> Self {
        let name = format!("gufo-transcribe-{test}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, bytes).unwrap();
        Self(path)
    }
    fn request(&self) -> Request {
        Request { positionals: vec![self.0.to_string_lossy().into_owned().into_bytes()], ..valid() }
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn valid() -> Request {
    Request {
        model: b"m".to_vec(),
        mmproj: Vec::new(),
        audio: Vec::new(),
        language: Vec::new(),
        prompt: Vec::new(),
        format: b"text".to_vec(),
        max_tokens: None,
        context: 1024,
        repeat: 1,
        warmup: 0,
        live: false,
        positionals: vec![b"a.wav".to_vec()],
        provider_options: Vec::new(),
    }
}

#[test]
fn checks_the_command_line_in_order() {
    let checked = |edit: &dyn Fn(&mut Request)| {
        let mut request = valid();
        edit(&mut request);
        check(&request).map_err(|message| String::from_utf8_lossy(message).into_owned())
    };
    let invalid = Err("invalid audio, token capacity, or output format".to_owned());
    let one = Err("supply exactly one audio path".to_owned());
    assert_eq!(checked(&|_| {}), Ok(b"a.wav".to_vec()));
    let named = |r: &mut Request| (r.audio, r.positionals) = (b"b.wav".to_vec(), Vec::new());
    assert_eq!(checked(&named), Ok(b"b.wav".to_vec()));
    assert_eq!(checked(&|r| r.audio = b"b.wav".to_vec()), one);
    assert_eq!(checked(&|r| r.positionals.push(b"b.wav".to_vec())), one);
    let no_model = |r: &mut Request| (r.model, r.positionals) = (Vec::new(), vec![Vec::new(); 2]);
    assert_eq!(checked(&no_model), Err("--model <DIR> is required".to_owned()));
    assert_eq!(checked(&|r| r.positionals.clear()), invalid);
    assert_eq!(checked(&|r| r.context = 31), invalid);
    assert!(checked(&|r| r.context = 32).is_ok());
    for (tokens, ok) in [(0, false), (1, true), (1023, true), (1024, false)] {
        assert_eq!(checked(&|r| r.max_tokens = Some(tokens)).is_ok(), ok, "{tokens}");
    }
    for (repeat, ok) in [(0, false), (1, true), (100, true), (101, false)] {
        assert_eq!(checked(&|r| r.repeat = repeat).is_ok(), ok, "{repeat}");
    }
    assert!(checked(&|r| r.warmup = 100).is_ok());
    assert_eq!(checked(&|r| r.warmup = 101), invalid);
    assert_eq!(checked(&|r| r.format = b"srt".to_vec()), invalid);
}

#[test]
fn provider_options_come_first_and_the_model_after_the_audio() {
    let mut fake = Fake::default();
    let request = Request { provider_options: vec![b"--x".to_vec()], model: Vec::new(), ..valid() };
    assert_eq!(transcribe(&mut fake, request), Err((2, b"Error: bad option".to_vec())));
    let missing = Request { positionals: vec![b"/no/such/audio".to_vec()], ..valid() };
    let (code, message) = transcribe(&mut fake, missing).unwrap_err();
    assert_eq!(code, 1);
    assert_eq!(message, b"Error: audio file must be between 1 byte and 256 MiB");
    assert_eq!(fake.calls, ["create", "create"]);
    let audio = Audio::new("order", b"12345");
    let request = Request { model: b"bad".to_vec(), mmproj: b"p".to_vec(), ..audio.request() };
    fake.claimed = Some(PROVIDER);
    let refused = Err((1, b"Error loading ASR model: no weights".to_vec()));
    assert_eq!(transcribe(&mut fake, request), refused);
    assert_eq!(fake.calls[2..], ["create", "probe bad", "load bad p 1024"]);
}

#[test]
fn the_provider_is_chosen_before_the_model_opens() {
    let load = |claimed, fallback, mmproj: &[u8]| {
        let mut fake = Fake { claimed, fallback, ..Fake::default() };
        let request = Request { mmproj: mmproj.to_vec(), ..valid() };
        let result = load(&mut fake, &request).map(|(loaded, _)| loaded.default_new_tokens);
        (result.map_err(|(code, text)| (code, String::from_utf8(text).unwrap())), fake.calls)
    };
    let closed = Provider { opens: false, ..PROVIDER };
    let plain = Provider { takes_mmproj: false, ..PROVIDER };
    let unavailable = || Err((1, "Error loading ASR: provider not available".to_owned()));
    let no_mmproj = || Err((2, "Error: this model does not take --mmproj".to_owned()));
    // A provider that claims the model is not replaced by the default one.
    assert_eq!(load(Some(closed), Some(PROVIDER), b""), (unavailable(), vec!["probe m".into()]));
    let both = ["probe m".to_owned(), "find qwen3-asr".to_owned()];
    assert_eq!(load(None, None, b""), (unavailable(), both.to_vec()));
    assert_eq!(load(None, Some(closed), b"p"), (unavailable(), both.to_vec()));
    assert_eq!(load(None, Some(plain), b"p"), (no_mmproj(), both.to_vec()));
    let opened = [&both[..], &["load m  1024".to_owned()]].concat();
    assert_eq!(load(None, Some(plain), b""), (Ok(300), opened));
    assert_eq!(load(Some(PROVIDER), None, b"p").0, Ok(300));
}

#[test]
fn an_empty_file_or_a_directory_is_not_audio() {
    let empty = Audio::new("empty", b"");
    let directory = std::env::temp_dir().to_string_lossy().into_owned().into_bytes();
    for path in [&empty.request().positionals[0], &directory] {
        assert!(read_audio(&Fake::default(), path).is_err());
    }
}

#[test]
fn repeats_measure_every_run_after_the_warmup() {
    let mut fake = Fake::default();
    fake.catch_interrupt(true);
    let (last, runs) = measure(&mut fake, b"123", &Options::default(), 2, 3).unwrap();
    let times: Vec<f64> = runs.iter().map(|run| run.total_ms).collect();
    assert_eq!(times, [3.0, 4.0, 5.0]);
    assert_eq!(last.timings, runs[2]);
    // A warmup may give another text.
    let mut fake = Fake { change_at: 1, catching: Cell::new(true), ..Fake::default() };
    assert!(measure(&mut fake, b"123", &Options::default(), 1, 2).is_ok());
    let mut fake = Fake { change_at: 3, catching: Cell::new(true), ..Fake::default() };
    let changed = measure(&mut fake, b"123", &Options::default(), 1, 3).unwrap_err();
    assert_eq!(changed, b"repeated ASR transcription changed its transcript");
    assert_eq!(fake.runs, 3);
}

#[test]
fn a_failed_run_ends_with_1_and_after_ctrl_c_with_130() {
    let audio = Audio::new("failed", b"12345");
    for (interrupted, code) in [(false, 1), (true, 130)] {
        let mut fake = Fake { fail_at: 1, interrupted, ..claiming() };
        let failed = transcribe(&mut fake, audio.request());
        assert_eq!(failed, Err((code, b"Error transcribing audio: no".to_vec())));
        assert_eq!(fake.calls, ["create", "probe m", "load m  1024", "run 5 300"]);
        assert!(!fake.catching.get());
    }
    let mut fake = claiming();
    let request = Request { max_tokens: Some(7), format: b"json".to_vec(), ..audio.request() };
    assert_eq!(transcribe(&mut fake, request), Ok(()));
    assert_eq!(fake.calls[3..], ["run 5 7", "facts"]);
}

#[test]
fn live_audio_comes_in_pieces_of_100_ms() {
    let audio = Audio::new("live", b"12345");
    let request = || Request { live: true, format: b"json".to_vec(), ..audio.request() };
    let refused = transcribe(&mut claiming(), request());
    assert_eq!(refused, Err((2, b"Error: --live is not supported by this model".to_vec())));
    let mut fake = Fake { supports_live: true, refuse_live: true, ..claiming() };
    assert_eq!(transcribe(&mut fake, request()), Err((1, b"Error: no stream".to_vec())));
    assert!(!fake.catching.get());
    let mut fake = Fake { supports_live: true, ..claiming() };
    assert_eq!(transcribe(&mut fake, request()), Ok(()));
    let pieces = ["open", "push 0 100", "push 100 100", "push 200 50", "finish", "text"];
    assert_eq!(fake.calls[3..], pieces);
    let mut fake = Fake { supports_live: true, fail_at: 2, ..claiming() };
    let failed = transcribe(&mut fake, request());
    assert_eq!(failed, Err((1, b"Error transcribing audio: no".to_vec())));
    assert_eq!(fake.calls[3..], pieces[..3]);
    assert!(!fake.catching.get());
}

#[test]
fn a_rate_below_10_hz_still_advances() {
    let mut fake = Fake::default();
    listen(&mut fake, 2, 5, &mut |_| {}).unwrap();
    assert_eq!(fake.calls, ["push 0 1", "push 1 1", "finish"]);
}

#[test]
fn reports_keep_their_members_and_bytes() {
    let run = |total_ms| Timings { decode_audio_ms: 0.1, total_ms, ..Timings::default() };
    let transcript = Transcript {
        backend: b"b".to_vec(),
        language: b"English".to_vec(),
        text: b"a \"q\"\n\xff".to_vec(),
        audio_samples: 160_000,
        sample_rate: 16000,
        mel_frames: 1,
        audio_tokens: 2,
        prompt_tokens: 3,
        generated_tokens: 4,
        chunks: 5,
        timings: run(2.0),
    };
    let text = report(&transcript, &[run(1.0), run(2.0)], 7.5, 1, 2, b"{\"segments\":[]}");
    let expected = concat!(
        r#"{"schema":"gufo.transcription.v1","backend":"b","language":"English","#,
        r#""text":"a \"q\"\n\xff","audio_samples":160000,"sample_rate":16000,"mel_frames":1,"#,
        r#""audio_tokens":2,"prompt_tokens":3,"generated_tokens":4,"chunks":5,"#,
        r#""timings":{"load_ms":7.5,"decode_audio_ms":0.1,"feature_extraction_ms":0,"#,
        r#""audio_encoder_ms":0,"text_decoder_ms":0,"total_ms":2},"#,
        r#""runs":[{"load_ms":0,"decode_audio_ms":0.1,"feature_extraction_ms":0,"#,
        r#""audio_encoder_ms":0,"text_decoder_ms":0,"total_ms":1},"#,
        r#"{"load_ms":0,"decode_audio_ms":0.1,"feature_extraction_ms":0,"#,
        r#""audio_encoder_ms":0,"text_decoder_ms":0,"total_ms":2}],"#,
        r#""benchmark":{"warmup":1,"repeat":2,"mean_total_ms":1.5},"segments":[]}"#,
    );
    let shown = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|&b| if b == 0xff { "\\xff".into() } else { char::from(b).to_string() })
            .collect::<String>()
    };
    assert_eq!(shown(&text), format!("{expected}\n"));

    let times = LiveTimes { slowest_piece_ms: 1.0, finish_ms: 2.0, total_ms: 3.5 };
    assert_eq!(
        String::from_utf8(live_report(b"t", 8, 16, &times)).unwrap(),
        concat!(
            r#"{"schema":"gufo.live-transcription.v1","text":"t","audio_seconds":0.5,"#,
            r#""timings":{"slowest_piece_ms":1,"finish_ms":2,"total_ms":3.5}}"#,
            "\n"
        )
    );
    let silent = String::from_utf8(live_report(b"", 8, 0, &times)).unwrap();
    assert!(silent.contains(r#""audio_seconds":0,"#), "{silent}");
}
