//! `--voice`, `--voice-text` and `--voice-lang`: voices a server speaks with
//! from a recording it holds.

use crate::audio_file::{Audio, Unread, decode_wav};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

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

/// A voice the server speaks with from its own recording.
#[derive(Debug)]
pub struct Preset {
    pub audio: Audio,
    /// What the recording says.
    pub text: Vec<u8>,
    /// Empty for the server's default.
    pub language: Vec<u8>,
    /// The text is not known, so the voice is cloned from the speaker
    /// embedding alone.
    pub speaker_embedding_only: bool,
}

/// The presets by the name of their voice.
pub type Presets = BTreeMap<Vec<u8>, Arc<Preset>>;

impl VoiceSpecs<'_> {
    /// Loads and decodes every voice, or says why one cannot be.
    pub fn presets(&self) -> Result<Presets, Vec<u8>> {
        let mut presets = Presets::new();
        self.load(|voice| {
            let audio = decode_wav(&voice.wav).map_err(|unread| match unread {
                Unread::Invalid(reason) => reason.into_bytes(),
                Unread::NoMemory => b"std::bad_alloc".to_vec(),
            })?;
            let preset = Preset {
                audio,
                text: voice.text.clone(),
                language: voice.language.to_vec(),
                speaker_embedding_only: voice.text.is_empty(),
            };
            presets.insert(voice.name.to_vec(), Arc::new(preset));
            Ok(())
        })?;
        Ok(presets)
    }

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
                read(&wav_path)?.ok_or_else(|| [b"cannot open voice reference ", path].concat())?;
            let text = match find(&self.texts, name) {
                Some(index) => spoken(self.texts[index].value)?,
                None => read_text(&wav_path.with_extension("txt"))?.unwrap_or_default(),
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
fn spoken(value: &[u8]) -> Result<Vec<u8>, Vec<u8>> {
    let path = native(value);
    let file = if path.is_file() { read_text(&path)? } else { None };
    Ok(file.unwrap_or_else(|| value.to_vec()))
}

/// A file without its trailing line ends, or `None` when it does not open.
fn read_text(path: &Path) -> Result<Option<Vec<u8>>, Vec<u8>> {
    let Some(mut text) = read(path)? else {
        return Ok(None);
    };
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
    Ok(Some(text))
}

/// A file's bytes, or `None` when it does not open. One that opens but does
/// not read to its end, such as a directory, is an error: a part of a
/// recording or of its text would give another voice.
fn read(path: &Path) -> Result<Option<Vec<u8>>, Vec<u8>> {
    let Ok(mut file) = File::open(path) else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    match file.read_to_end(&mut bytes) {
        Ok(_) => Ok(Some(bytes)),
        Err(error) => Err(format!("cannot read {}: {error}", path.display()).into_bytes()),
    }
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
