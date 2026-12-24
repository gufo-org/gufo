use std::cell::RefCell;

use super::*;

/// A model that answers each prompt with `answers` in turn and logs calls.
#[derive(Default)]
pub(crate) struct Fake {
    pub provider: Provider,
    pub answers: Vec<Answer>,
    pub calls: RefCell<Vec<String>>,
    /// The call that fails.
    pub fail: &'static str,
}

impl Fake {
    fn log(&self, call: String) -> Result<(), Vec<u8>> {
        let failed = !self.fail.is_empty() && call.starts_with(self.fail);
        self.calls.borrow_mut().push(call);
        if failed { Err(b"broken".to_vec()) } else { Ok(()) }
    }
    fn next(&mut self) -> Answer {
        if self.answers.is_empty() { Answer::default() } else { self.answers.remove(0) }
    }
}

fn text(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(bytes)
}

impl Model for Fake {
    fn create_text(&mut self, _: TextCommand, _: &Request) -> Result<(), Vec<u8>> {
        self.log("create".into())
    }
    fn create_bench(&mut self, request: &bench::Request) -> Result<Workload, Vec<u8>> {
        self.log(format!("create {:?} {:?}", request.n_prompt, request.n_gen))?;
        Ok(Workload::default())
    }
    fn native(&self, text: &[u8]) -> Vec<u8> {
        text.to_vec()
    }
    fn open(&mut self) -> Result<Provider, Vec<u8>> {
        self.log("open".into())?;
        Ok(self.provider.clone())
    }
    fn prepare(&mut self, backend: &[u8], driver: bool, prompt: &[u8]) -> Result<(), Failure> {
        self.log(format!("prepare {} {driver} {}", text(backend), text(prompt)))
            .map_err(|message| (2, message))
    }
    fn drive(&mut self) -> i32 {
        42
    }
    fn has_engine(&self) -> bool {
        self.fail != "engine"
    }
    fn load(&mut self) -> Result<Vec<u8>, Loading> {
        self.log("load".into()).map_err(Loading::Refused)?;
        Ok(b"fake".to_vec())
    }
    fn message(
        &mut self,
        role: Role,
        content: &[u8],
        thought: &[u8],
        with_images: bool,
    ) -> Result<(), Vec<u8>> {
        self.log(format!("{role:?} {} ({}) {with_images}", text(content), text(thought)))
    }
    fn chat(&mut self, streamed: bool, _: &mut dyn FnMut(&[u8])) -> Result<Answer, Vec<u8>> {
        self.log(format!("chat {streamed}"))?;
        Ok(self.next())
    }
    fn complete(&mut self, prompt: &[u8], _: &mut dyn FnMut(&[u8])) -> Result<Answer, Vec<u8>> {
        self.log(format!("complete {}", text(prompt)))?;
        Ok(self.next())
    }
    fn measure(&mut self, prompt: &[u8], tokens: usize, cache: Cache) -> Result<Answer, Vec<u8>> {
        let reused = if cache.reuse { " reused" } else { "" };
        let captured = if cache.capture { " captured" } else { "" };
        self.log(format!("measure {} {tokens}{reused}{captured}", prompt.len()))?;
        Ok(self.next())
    }
    fn count_tokens(&self, text: &[u8]) -> Result<usize, Vec<u8>> {
        self.log("count".into())?;
        Ok(text.len())
    }
}

fn answered(text: &[u8]) -> Answer {
    Answer {
        text: text.to_vec(),
        reasoning_open: b"<think>".to_vec(),
        reasoning_close: b"</think>".to_vec(),
        ..Answer::default()
    }
}

#[test]
fn reasoning_is_split_at_its_markers() {
    for (text, thought, content) in [
        (&b"plain"[..], &b""[..], &b"plain"[..]),
        (b"<think>why</think> \r\n\tso", b"why", b"so"),
        (b"why</think>so", b"why", b"so"),
        (b"<think>a</think>b<think>c</think>d", b"a</think>b<think>c", b"d"),
        (b"a</think>b<think>c", b"a", b"b<think>c"),
        (b"<think>open", b"", b"<think>open"),
        (b"<think>\xff</think>\xfe\0", b"\xff", b"\xfe\0"),
        (b"</think>", b"", b""),
    ] {
        assert_eq!(split_reasoning(&answered(text)), (thought, content));
    }
    let mut unmarked = answered(b"<think>a</think>b");
    unmarked.reasoning_close.clear();
    assert_eq!(split_reasoning(&unmarked), (&b""[..], &unmarked.text[..]));
    let mut unopened = answered(b"<think>a</think>b");
    unopened.reasoning_open.clear();
    assert_eq!(split_reasoning(&unopened), (&b"<think>a"[..], &b"b"[..]));
}

/// A terminal: an empty read ends the input once, and typing may go on.
struct Terminal(std::collections::VecDeque<&'static [u8]>);

impl Read for Terminal {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        unreachable!("the conversation reads lines")
    }
}

impl BufRead for Terminal {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        let typed = self.0.front().copied().unwrap_or_default();
        if typed.is_empty() {
            self.0.pop_front();
        }
        Ok(typed)
    }
    fn consume(&mut self, count: usize) {
        if count > 0 {
            self.0[0] = &self.0[0][count..];
            if self.0[0].is_empty() {
                self.0.pop_front();
            }
        }
    }
}

#[test]
fn ctrl_d_after_an_unfinished_line_ends_the_conversation() {
    let mut fake = Fake::default();
    let mut typed = Terminal([&b"last"[..], b"", b"never\n"].into());
    converse(&mut fake, &Request::default(), &mut typed).unwrap();
    let expected = ["User last () true", "chat true", "Assistant  () false"];
    assert_eq!(*fake.calls.borrow(), expected);
}

#[test]
fn a_conversation_keeps_its_history() {
    let mut fake = Fake {
        answers: vec![answered(b"<think>why</think>one"), answered(b"two")],
        ..Fake::default()
    };
    let request = Request { system: b"brief".to_vec(), ..Request::default() };
    let mut input = &b"\nfirst\n\nsecond"[..];
    converse(&mut fake, &request, &mut input).unwrap();
    let expected = [
        "System brief () false",
        "User first () true",
        "chat true",
        "Assistant one (why) false",
        "User second () false",
        "chat true",
        "Assistant two () false",
    ];
    assert_eq!(*fake.calls.borrow(), expected);

    for end in [&b"/exit\nnever\n"[..], b"/quit", b"", b"\n\n"] {
        let mut fake = Fake::default();
        converse(&mut fake, &Request::default(), &mut &end[..]).unwrap();
        assert!(fake.calls.borrow().is_empty());
    }
    let mut fake = Fake { fail: "chat", ..Fake::default() };
    let ended = converse(&mut fake, &Request::default(), &mut &b"a\nb\n"[..]);
    assert_eq!((ended, fake.calls.borrow().len()), (Err(b"broken".to_vec()), 2));
}

#[test]
fn the_provider_and_the_adapters_choose_who_runs() {
    let provider = |has_runner, has_driver| Provider {
        known: true,
        has_runner,
        has_driver,
        ..Provider::default()
    };
    let directory = Provider { directory: true, ..Provider::default() };
    let chat = Command::Text(TextCommand::Chat);
    let bench = Command::Bench { concurrent: false };
    let concurrent = Command::Bench { concurrent: true };
    let measuring = Provider { measures_concurrency: true, ..provider(true, true) };
    for (provider, command, adapted, expected) in [
        (provider(true, true), chat, false, Ok(Choice::Driver)),
        (provider(true, true), chat, true, Ok(Choice::Runner)),
        (provider(true, false), chat, false, Ok(Choice::Runner)),
        (provider(false, true), chat, true, Err(1)),
        (provider(false, false), chat, false, Err(1)),
        (Provider::default(), chat, false, Err(1)),
        (directory.clone(), chat, false, Err(1)),
        (Provider { known: true, ..directory }, chat, false, Ok(Choice::Runner)),
        (provider(true, true), concurrent, false, Err(2)),
        (measuring.clone(), concurrent, false, Ok(Choice::Driver)),
        (measuring, concurrent, true, Err(2)),
        (provider(true, false), concurrent, false, Err(2)),
        (provider(true, false), bench, false, Ok(Choice::Runner)),
    ] {
        let mut fake = Fake { provider, ..Fake::default() };
        let chosen = choose(&mut fake, command, b"m", adapted, b"mtp", b"hi", Instant::now());
        assert_eq!(chosen, expected);
        if let Ok(choice) = expected {
            let prepared = format!("prepare mtp {} hi", choice == Choice::Driver);
            assert_eq!(fake.calls.borrow().last(), Some(&prepared));
        }
    }
    for (fail, code) in [("open", 1), ("prepare", 2)] {
        let mut fake = Fake { provider: provider(true, true), fail, ..Fake::default() };
        let chosen = choose(&mut fake, chat, b"m", false, b"", b"", Instant::now());
        assert_eq!(chosen, Err(code));
    }
}

#[test]
fn a_command_ends_with_its_exit_code() {
    let runner = Provider { known: true, has_runner: true, ..Provider::default() };
    let request =
        Request { model: b"m".to_vec(), prompt: b"hi".to_vec(), raw: true, ..Request::default() };
    for (fail, code) in [("", 0), ("engine", 1), ("load", 1), ("complete", 1)] {
        let fake = Fake { provider: runner.clone(), fail, ..Fake::default() };
        assert_eq!(run(fake, TextCommand::Prompt, &request), (code, false));
    }
    let fake = Fake { fail: "create", ..Fake::default() };
    assert_eq!(run(fake, TextCommand::Prompt, &request), (2, true));
    assert_eq!(run(Fake::default(), TextCommand::Prompt, &Request::default()), (0, true));
    assert_eq!(run(Fake::default(), TextCommand::Chat, &Request::default()), (0, false));
}

#[test]
fn a_prompt_file_comes_before_the_text() {
    let directory = std::env::temp_dir().join(format!("gufo-prompt-file-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let file = directory.join("prompt.txt");
    std::fs::write(&file, b"a\nb\xff").unwrap();
    let request = |path: &std::path::Path, prompt: &[u8]| Request {
        file: path.to_string_lossy().as_bytes().to_vec(),
        prompt: prompt.to_vec(),
        ..Request::default()
    };
    let read = |request: &Request| prompt_text(&Fake::default(), request);
    assert_eq!(read(&request(&file, b"")), Ok(b"a\nb\xff".to_vec()));
    assert_eq!(read(&request(&file, b"c")), Ok(b"a\nb\xff\nc".to_vec()));
    let missing = read(&request(&directory.join("none"), b"c")).unwrap_err();
    assert!(missing.starts_with(b"could not open prompt file '"));
    // Windows does not open a directory as a file.
    #[cfg(unix)]
    assert!(read(&request(&directory, b"c")).unwrap_err().starts_with(b"could not read prompt"));
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&directory).unwrap();
}
