//! `--voice`, `--voice-text` and `--voice-lang`: voices a server speaks with
//! from a recording it holds.

use std::borrow::Cow;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// A `NAME=VALUE` option.
#[derive(Debug, Clone, Copy)]
pub struct Named<'a> {
    pub name: &'a [u8],
    pub value: &'a [u8],
}

#[derive(Debug, Clone, Default)]
pub struct VoiceSpecs<'a> {
    /// The recording of each voice, as the command line names it.
    pub voices: Vec<Named<'a>>,
    /// What a recording says, or a file with it.
    pub texts: Vec<Named<'a>>,
    pub languages: Vec<Named<'a>>,
}

/// One voice, its recording still encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Voice<'a> {
    pub name: &'a [u8],
    pub wav: Vec<u8>,
    /// What the recording says. Without it the voice is cloned from the
    /// speaker embedding alone.
    pub text: Vec<u8>,
    /// Empty for the server's default.
    pub language: &'a [u8],
}

impl VoiceSpecs<'_> {
    /// Hands every voice to `add`, which decodes its recording or says why it
    /// cannot. Options may come in any order, so they are matched here.
    pub fn load(
        &self,
        mut add: impl FnMut(&Voice<'_>) -> Result<(), Vec<u8>>,
    ) -> Result<(), Vec<u8>> {
        let find = |options: &[Named<'_>], name: &[u8]| {
            options.iter().position(|option| option.name == name)
        };
        for (index, &Named { name, value: path }) in self.voices.iter().enumerate() {
            if find(&self.voices, name) != Some(index) {
                return Err([b"duplicate --voice name '", name, b"'"].concat());
            }
            let wav_path = native(path);
            let wav =
                read(&wav_path).ok_or_else(|| [b"cannot open voice reference ", path].concat())?;
            let text = match find(&self.texts, name) {
                Some(index) => spoken(self.texts[index].value),
                None => read_text(&wav_path.with_extension("txt")).unwrap_or_default(),
            };
            let language =
                find(&self.languages, name).map_or(&b""[..], |index| self.languages[index].value);
            add(&Voice { name, wav, text, language })
                .map_err(|reason| [path, b": ", &reason].concat())?;
        }
        for (option, named) in [("--voice-text", &self.texts), ("--voice-lang", &self.languages)] {
            if let Some(unknown) =
                named.iter().find(|option| find(&self.voices, option.name).is_none())
            {
                let option = option.as_bytes();
                return Err([option, b" names unknown voice '", unknown.name, b"'"].concat());
            }
        }
        Ok(())
    }
}

/// The text of a `--voice-text` value: a file's, or the value itself.
fn spoken(value: &[u8]) -> Vec<u8> {
    let path = native(value);
    let file = path.is_file().then(|| read_text(&path)).flatten();
    file.unwrap_or_else(|| value.to_vec())
}

/// A file without its trailing line ends, or `None` when it does not open.
fn read_text(path: &Path) -> Option<Vec<u8>> {
    let mut text = read(path)?;
    if cfg!(windows) {
        // Line ends as other systems write them.
        let mut rest = text.iter().copied().peekable();
        let mut lines = Vec::with_capacity(text.len());
        while let Some(byte) = rest.next() {
            if byte != b'\r' || rest.peek() != Some(&b'\n') {
                lines.push(byte);
            }
        }
        text = lines;
    }
    while matches!(text.last(), Some(b'\n' | b'\r')) {
        text.pop();
    }
    Some(text)
}

/// A file's bytes, or `None` when it does not open. One that opens but does
/// not read, such as a directory, gives what it has, and its content is then
/// refused.
fn read(path: &Path) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    let _ = File::open(path).ok()?.read_to_end(&mut bytes);
    Some(bytes)
}

/// The path C++ names with `bytes`.
#[cfg(unix)]
fn native(bytes: &[u8]) -> Cow<'_, Path> {
    use std::os::unix::ffi::OsStrExt;
    Cow::Borrowed(Path::new(std::ffi::OsStr::from_bytes(bytes)))
}

/// The path C++ names with `bytes`.
#[cfg(not(unix))]
fn native(bytes: &[u8]) -> Cow<'_, Path> {
    Cow::Owned(String::from_utf8_lossy(bytes).into_owned().into())
}
