//! Request-scoped text adapters and steering vectors. File order across all
//! four flags defines adapter IDs.
use clap::ArgMatches;
use clap::builder::{OsStringValueParser, TypedValueParser};
use gufo_program_model::{GufoCliBytes, GufoCliLora, GufoCliLoraFile};

use crate::args::into_bytes;
use crate::options::command::{Bytes, given};

/// The adapters of one option: each path, its scale and its kind.
type Files = Vec<(Bytes, f32, u8)>;

/// Reads a CSV row of paths, with their scales if `scaled`.
fn row(scaled: bool, kind: u8) -> impl TypedValueParser<Value = Files> {
    OsStringValueParser::new().try_map(move |row| {
        let mut files = Files::new();
        read_row(&mut files, &into_bytes(row), scaled, kind).map(|()| files)
    })
}

#[derive(Clone, Debug, Default, PartialEq, clap::Args)]
#[command(next_help_heading = "Text adapters")]
pub(crate) struct Lora {
    /// Register text GGUF adapters at scale 1, in CSV order
    #[arg(long, value_name = "PATH", value_parser = row(false, 0))]
    lora: Vec<Files>,
    /// Register text GGUF adapters at their scales, in CSV order
    #[arg(long, value_name = "PATH:SCALE", value_parser = row(true, 0))]
    lora_scaled: Vec<Files>,
    /// Register control-vector GGUFs that remove each layer's direction from its residual
    /// writes, in CSV order
    #[arg(long, value_name = "PATH:SCALE", value_parser = row(true, 1))]
    steering_ablation: Vec<Files>,
    /// Register control-vector GGUFs added to each layer's output write, in CSV order
    #[arg(long, value_name = "PATH:SCALE", value_parser = row(true, 2))]
    steering_addition: Vec<Files>,
    /// Register adapters with all default scales zero
    #[arg(long = "lora-init-without-apply")]
    init_without_apply: bool,
    /// The adapters of the four options in the order of the command line.
    #[arg(skip)]
    files: Files,
}

impl Lora {
    pub(crate) fn ffi(&self) -> (GufoCliLora, Vec<GufoCliLoraFile>) {
        let files: Vec<_> = self
            .files
            .iter()
            .map(|(path, scale, kind)| GufoCliLoraFile {
                path: GufoCliBytes::new(path),
                scale: *scale,
                kind: *kind,
            })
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

    /// Puts the adapters in the order `matches` read them.
    pub(crate) fn order(&mut self, matches: &ArgMatches) {
        let mut rows = Vec::new();
        for (id, files) in [
            ("lora", &mut self.lora),
            ("lora_scaled", &mut self.lora_scaled),
            ("steering_ablation", &mut self.steering_ablation),
            ("steering_addition", &mut self.steering_addition),
        ] {
            rows.extend(matches.indices_of(id).into_iter().flatten().zip(files.drain(..)));
        }
        rows.sort_by_key(|(index, _)| *index);
        self.files = rows.into_iter().flat_map(|(_, files)| files).collect();
    }

    /// `--lora-init-without-apply` alone registers no adapter.
    pub(crate) fn requested(&self) -> bool {
        !self.files.is_empty()
    }

    /// Refuses the first of `flags` the command line gave beside an adapter.
    pub(crate) fn reject(
        &self,
        matches: &ArgMatches,
        flags: &[&str],
        reason: &str,
    ) -> Result<(), Bytes> {
        let refused = |flag: &&&str| given(matches, &flag[2..].replace('-', "_"));
        match flags.iter().find(refused).filter(|_| self.requested()) {
            Some(flag) => Err([flag, reason].concat().into_bytes()),
            None => Ok(()),
        }
    }
}

fn read_row(files: &mut Files, mut row: &[u8], scaled: bool, kind: u8) -> Result<(), &'static str> {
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
        files.push((path, scale, kind));
        if row.is_empty() {
            return Ok(());
        }
        row = row.strip_prefix(b",").ok_or("expected comma after quoted field")?;
    }
}
