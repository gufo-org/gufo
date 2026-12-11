//! Request-scoped text adapters. File order across both flags defines adapter IDs.
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parsed, Parser};

#[repr(C)]
pub struct GufoCliLoraFile {
    pub path: GufoCliBytes,
    pub scale: f32,
}

#[repr(C)]
pub struct GufoCliLora {
    pub files: *const GufoCliLoraFile,
    pub count: usize,
    pub init_without_apply: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Lora {
    files: Vec<(Vec<u8>, f32)>,
    init_without_apply: bool,
}

impl Lora {
    pub(crate) fn ffi(&self) -> (GufoCliLora, Vec<GufoCliLoraFile>) {
        let files: Vec<_> = self
            .files
            .iter()
            .map(|(path, scale)| GufoCliLoraFile { path: GufoCliBytes::new(path), scale: *scale })
            .collect();
        (
            GufoCliLora {
                files: files.as_ptr(),
                count: files.len(),
                init_without_apply: self.init_without_apply,
            },
            files,
        )
    }

    /// `--lora-init-without-apply` alone registers no adapter.
    pub(crate) fn requested(&self) -> bool {
        !self.files.is_empty()
    }

    pub(crate) fn reject(
        &self,
        parser: &Parser,
        parsed: &Parsed,
        flags: &[&[u8]],
        reason: &[u8],
    ) -> Result<(), Vec<u8>> {
        if self.requested() {
            for &flag in flags {
                if parser.find(flag).is_some_and(|i| parsed.last(i).is_some()) {
                    return Err([flag, reason].concat());
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct LoraOptions {
    plain: usize,
    scaled: usize,
    init: usize,
}

impl LoraOptions {
    pub(crate) fn register(
        add: &mut impl FnMut(&[u8], &[u8], &[u8], &[u8], &[u8], Kind) -> usize,
    ) -> Self {
        Self {
            plain: add(
                b"",
                b"--lora",
                b"PATH",
                b"Register text GGUF adapters at scale 1, in CSV order",
                b"Text adapters",
                Kind::Custom,
            ),
            scaled: add(
                b"",
                b"--lora-scaled",
                b"PATH:SCALE",
                b"Register text GGUF adapters at their scales, in CSV order",
                b"Text adapters",
                Kind::Custom,
            ),
            init: add(
                b"",
                b"--lora-init-without-apply",
                b"",
                b"Register adapters with all default scales zero",
                b"Text adapters",
                Kind::Flag,
            ),
        }
    }

    pub(crate) fn finish(&self, parsed: &Parsed, mut lora: Lora) -> Lora {
        lora.init_without_apply = parsed.flag(self.init);
        lora
    }

    pub(crate) fn read(
        &self,
        lora: &mut Lora,
        index: usize,
        name: &[u8],
        row: &[u8],
    ) -> Result<(), Vec<u8>> {
        if index == self.plain || index == self.scaled {
            read_row(&mut lora.files, row, index == self.scaled)
                .map_err(|why| [name, b": ", why.as_bytes()].concat())?;
        }
        Ok(())
    }
}

fn read_row(
    files: &mut Vec<(Vec<u8>, f32)>,
    mut row: &[u8],
    scaled: bool,
) -> Result<(), &'static str> {
    loop {
        let mut path = Vec::new();
        if let Some(after_quote) = row.strip_prefix(b"\"") {
            row = after_quote;
            loop {
                let end = row.iter().position(|&b| b == b'"').ok_or("unclosed CSV quote")?;
                path.extend_from_slice(&row[..end]);
                row = &row[end + 1..];
                if let Some(after_escape) = row.strip_prefix(b"\"") {
                    path.push(b'"');
                    row = after_escape;
                } else {
                    break;
                }
            }
        } else {
            let end = row.iter().position(|&b| b == b',').unwrap_or(row.len());
            if row[..end].contains(&b'"') {
                return Err("unexpected CSV quote");
            }
            path.extend_from_slice(&row[..end]);
            row = &row[end..];
        }
        let mut scale = 1.0;
        if scaled {
            let colon = path.iter().rposition(|&b| b == b':').ok_or("expected PATH:SCALE")?;
            let value = std::str::from_utf8(&path[colon + 1..]).unwrap_or("");
            scale = value
                .parse::<f32>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or("scale must be a representable finite float32")?;
            if scale == 0.0 {
                // A nonzero significand rounded to zero is outside the f32 range.
                if value
                    .split(['e', 'E'])
                    .next()
                    .unwrap_or("")
                    .bytes()
                    .any(|b| matches!(b, b'1'..=b'9'))
                {
                    return Err("scale must be a representable finite float32");
                }
                scale = 0.0;
            }
            path.truncate(colon);
        }
        if path.is_empty() {
            return Err("empty adapter path");
        }
        files.push((path, scale));
        if row.is_empty() {
            return Ok(());
        }
        row = row.strip_prefix(b",").ok_or("expected comma after quoted field")?;
    }
}
