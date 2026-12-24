//! `gufo video`: the command line, its overrides on the preset, and the
//! parameter and telemetry reports. The host (src/cli/video) asks the video
//! provider for the preset, its rules and the generation.

use gufo_video_parameters::Parameters;

use crate::diagnose::text_output_bytes;
use crate::dispatch::{Host, error, print};
use crate::parser::{Kind, Parser};
use crate::report_file;
use crate::video_host::{Generation, Reply};

/// The parsed command line. `None` keeps the
/// preset's value or the default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Request {
    pub model: Vec<u8>,
    pub output: Vec<u8>,
    pub preset: Vec<u8>,
    pub first_frame: Vec<u8>,
    pub last_frame: Vec<u8>,
    pub seed: u64,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub output_width: Option<i32>,
    pub output_height: Option<i32>,
    pub frames: Option<i32>,
    pub steps: Option<i32>,
    pub blocks: Option<i32>,
    pub reuse: Option<i32>,
    pub kernel: Vec<u8>,
    pub selected_frames: Option<Vec<u8>>,
    pub frames_dir: Vec<u8>,
    pub latents_dir: Vec<u8>,
    pub no_audio: bool,
    pub no_mux: bool,
    pub manifest: Option<Vec<u8>>,
    pub parameters: Vec<u8>,
    pub report: Vec<u8>,
    pub profile: bool,
    pub prompt: Vec<u8>,
}

fn parser() -> (Parser, [usize; 24]) {
    let mut parser = Parser::new(
        b"gufo video",
        b"Generate MiniMax H3 text-to-video on an AMD RDNA 3.5 GPU.\n\
          Supply a model directory and a positional text prompt. Canvas, frame,\n\
          and denoising defaults come from the selected preset.",
    );
    let output_group: &[u8] = b"Model & Output";
    let mut add = |short: &[u8], long: &[u8], hint: &[u8], text: &[u8], group: &[u8], kind| {
        parser.add(short, long, hint, text, group, kind)
    };
    let indices = [
        add(b"-m", b"--model", b"DIR", b"MiniMax H3 model directory", output_group, Kind::Bytes),
        add(b"-o", b"--output", b"MP4", b"Destination MP4 path", output_group, Kind::Bytes),
        add(
            b"",
            b"--preset",
            b"NAME",
            b"exact, exact-1344x768, fast, aggressive, or dev (default: exact)",
            output_group,
            Kind::Bytes,
        ),
        add(
            b"",
            b"--first-frame",
            b"FILE",
            b"FL2VA first-frame anchor (PNG/JPEG/WebP, display orientation)",
            output_group,
            Kind::Bytes,
        ),
        add(
            b"",
            b"--last-frame",
            b"FILE",
            b"FL2VA last-frame anchor; with --first-frame the first stretches to the canvas and \
              the last is cover-cropped",
            output_group,
            Kind::Bytes,
        ),
        add(b"", b"--seed", b"N", b"Noise RNG seed (default: 42)", b"Denoising", Kind::Unsigned),
        add(
            b"",
            b"--width",
            b"N",
            b"Override preset internal canvas width",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--height",
            b"N",
            b"Override preset internal canvas height",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--output-width",
            b"N",
            b"Override preset encoded width",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--output-height",
            b"N",
            b"Override preset encoded height",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--frames",
            b"N",
            b"Override preset frame count (22+17n)",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--steps",
            b"N",
            b"Override preset denoising evaluations",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--blocks",
            b"N",
            b"Override preset active DiT prefix blocks",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--reuse",
            b"N",
            b"Override preset denoiser reuse interval (1 = off)",
            b"Denoising",
            Kind::CustomInt,
        ),
        add(
            b"",
            b"--attention-kernel",
            b"NAME",
            b"row-parallel or scalar (default: row-parallel)",
            b"Diagnostics",
            Kind::Bytes,
        ),
        add(
            b"",
            b"--selected-frames",
            b"LIST",
            b"Frames to extract (first,middle,last or frame indices)",
            b"Diagnostics",
            Kind::Bytes,
        ),
        add(b"", b"--frames-dir", b"DIR", b"PPM frame dump directory", b"Diagnostics", Kind::Bytes),
        add(
            b"",
            b"--latents-dir",
            b"DIR",
            b"Final F32 latent dump directory",
            b"Diagnostics",
            Kind::Bytes,
        ),
        add(
            b"",
            b"--no-audio",
            b"",
            b"Skip AudioVAE (requires --no-mux)",
            b"Diagnostics",
            Kind::Flag,
        ),
        add(
            b"",
            b"--no-mux",
            b"",
            b"Skip MP4 composition (requires --frames-dir)",
            b"Diagnostics",
            Kind::Flag,
        ),
        add(
            b"",
            b"--manifest",
            b"PATH",
            b"Pinned source manifest override",
            b"Diagnostics",
            Kind::Bytes,
        ),
        add(
            b"",
            b"--parameters",
            b"PATH",
            b"Parameter report JSON path",
            b"Diagnostics",
            Kind::Bytes,
        ),
        add(
            b"",
            b"--report",
            b"PATH",
            b"Timing and memory report JSON path",
            b"Diagnostics",
            Kind::Bytes,
        ),
        add(
            b"",
            b"--profile",
            b"",
            b"Print phase progress and hardware metrics",
            b"General",
            Kind::Flag,
        ),
    ];
    parser.positionals(b"PROMPT", b"Prompt words, joined with spaces");
    (parser, indices)
}

/// Runs `gufo video` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    // The preset and its validation come from the providers the built-in
    // extensions register, before the command line is read.
    let registry = host.open_registry();
    host.close_registry(registry);
    let (parser, indices) = parser();
    let [
        model,
        output,
        preset,
        first_frame,
        last_frame,
        seed,
        width,
        height,
        output_width,
        output_height,
        frames,
        steps,
        blocks,
        reuse,
        kernel,
        selected_frames,
        frames_dir,
        latents_dir,
        no_audio,
        no_mux,
        manifest,
        parameters,
        report,
        profile,
    ] = indices;
    let parsed = match parser.parse(args, &|text| host.parse_float(text)) {
        Err(message) => {
            error(&[&message]);
            return 2;
        }
        Ok(parsed) if parsed.help => {
            print(&parser.help());
            return 0;
        }
        Ok(parsed) => parsed,
    };
    let request = Request {
        model: parsed.bytes(model).unwrap_or_default(),
        output: parsed.bytes(output).unwrap_or_default(),
        preset: parsed.bytes(preset).unwrap_or_else(|| b"exact".to_vec()),
        first_frame: parsed.bytes(first_frame).unwrap_or_default(),
        last_frame: parsed.bytes(last_frame).unwrap_or_default(),
        seed: parsed.unsigned(seed).unwrap_or(42),
        width: parsed.int(width),
        height: parsed.int(height),
        output_width: parsed.int(output_width),
        output_height: parsed.int(output_height),
        frames: parsed.int(frames),
        steps: parsed.int(steps),
        blocks: parsed.int(blocks),
        reuse: parsed.int(reuse),
        kernel: parsed.bytes(kernel).unwrap_or_else(|| b"row-parallel".to_vec()),
        selected_frames: parsed.bytes(selected_frames),
        frames_dir: parsed.bytes(frames_dir).unwrap_or_default(),
        latents_dir: parsed.bytes(latents_dir).unwrap_or_default(),
        no_audio: parsed.flag(no_audio),
        no_mux: parsed.flag(no_mux),
        manifest: parsed.bytes(manifest),
        parameters: parsed.bytes(parameters).unwrap_or_default(),
        report: parsed.bytes(report).unwrap_or_default(),
        profile: parsed.flag(profile),
        prompt: parsed.joined_positionals(),
    };
    let resolved = resolve(
        |name| host.video_preset(name),
        |parameters, seed, sha256| host.video_describe(parameters, seed, sha256),
        request,
    );
    let resolved = match resolved {
        Ok(resolved) => resolved,
        Err(message) => {
            // A provider may refuse without a reason.
            if !message.is_empty() {
                fail(&message);
            }
            print(&parser.help());
            return if message.is_empty() { 0 } else { 2 };
        }
    };
    if let Err(message) = report_file::write(&resolved.parameters_path, &resolved.description) {
        fail(message.as_bytes());
        return 1;
    }
    host.video_generate(&resolved.generation, &mut |reply| {
        let (code, text) = resolved.finish(reply);
        error(&[&text_output_bytes(&text)]);
        code
    })
}

fn fail(message: &[u8]) {
    error(&[&text_output_bytes(&[b"Error: ", message, b"\n"].concat())]);
}

#[derive(Debug)]
struct Resolved {
    generation: Generation,
    /// The parameter report.
    description: Vec<u8>,
    parameters_path: Vec<u8>,
    telemetry_path: Vec<u8>,
}

impl Resolved {
    /// Writes the telemetry report of the generation: the exit code and what
    /// to print, the report itself with `--profile`.
    fn finish(&self, reply: Reply) -> (i32, Vec<u8>) {
        let failure = |message: &[u8]| [b"Error: ", message, b"\n"].concat();
        let telemetry = match reply {
            Ok(telemetry) => telemetry,
            Err((code, message)) => return (code, failure(&message)),
        };
        match report_file::write(&self.telemetry_path, &telemetry) {
            Err(message) => (1, failure(message.as_bytes())),
            Ok(()) if self.generation.profile => (0, telemetry),
            Ok(()) => (0, Vec::new()),
        }
    }
}

/// Applies the preset and the overrides and checks the result.
fn resolve(
    preset: impl Fn(&[u8]) -> Result<Parameters, Vec<u8>>,
    describe: impl Fn(&Parameters, u64, &str) -> Result<Vec<u8>, Vec<u8>>,
    request: Request,
) -> Result<Resolved, Vec<u8>> {
    let mut p = preset(&request.preset)?;
    for (value, target) in [
        (request.width, &mut p.internal_width),
        (request.height, &mut p.internal_height),
        (request.output_width, &mut p.output_width),
        (request.output_height, &mut p.output_height),
        (request.frames, &mut p.frames),
        (request.steps, &mut p.evaluations),
        (request.blocks, &mut p.active_blocks),
        (request.reuse, &mut p.reuse_interval),
    ] {
        *target = value.unwrap_or(*target);
    }
    p.row_parallel_attention = match request.kernel.as_slice() {
        b"row-parallel" => true,
        b"scalar" => false,
        _ => return Err(b"--attention-kernel must be row-parallel or scalar".to_vec()),
    };
    p.decode_audio &= !request.no_audio;
    p.mux &= !request.no_mux;
    if let Some(list) = &request.selected_frames {
        p.selected_frames = selected_frames(list, p.frames)?;
    }
    check_outputs(&request, &p)?;
    let sha256 = sha256_hex(&request.prompt);
    let description = describe(&p, request.seed, &sha256)?;

    let base = if p.mux { &request.output } else { &request.frames_dir };
    let beside = |path: Vec<u8>, suffix: &[u8]| {
        if path.is_empty() { [base.as_slice(), suffix].concat() } else { path }
    };
    Ok(Resolved {
        description,
        parameters_path: beside(request.parameters, b".parameters.json"),
        telemetry_path: beside(request.report, b".telemetry.json"),
        generation: Generation {
            model: request.model,
            output: request.output,
            first_frame: request.first_frame,
            last_frame: request.last_frame,
            frames_dir: request.frames_dir,
            latents_dir: request.latents_dir,
            manifest: request.manifest,
            prompt: request.prompt,
            seed: request.seed,
            profile: request.profile,
            parameters: p,
        },
    })
}

/// Whether the command line names what the parameters read and write.
fn check_outputs(request: &Request, p: &Parameters) -> Result<(), &'static [u8]> {
    if request.model.is_empty() || request.prompt.is_empty() {
        return Err(b"MiniMax H3 video requires --model and a prompt");
    }
    if !p.mux && request.frames_dir.is_empty() {
        return Err(b"--no-mux requires --frames-dir");
    }
    if !p.decode_audio && p.mux {
        return Err(b"--no-audio requires --no-mux");
    }
    if p.mux && request.output.is_empty() {
        return Err(b"the selected H3 preset requires --output");
    }
    Ok(())
}

/// The frames `list` names, in order and once each: `first`, `middle`,
/// `last` or an index, separated by commas.
fn selected_frames(list: &[u8], frames: i32) -> Result<Vec<i32>, Vec<u8>> {
    let mut selected = Vec::new();
    for item in list.split(|&byte| byte == b',') {
        selected.push(match item {
            b"first" => 0,
            b"middle" => frames / 2,
            // --frames takes any int; the provider refuses this one later.
            b"last" => frames.wrapping_sub(1),
            _ => index(item)
                .ok_or_else(|| [b"invalid MiniMax H3 selected frame: ", item].concat())?,
        });
    }
    selected.sort_unstable();
    selected.dedup();
    Ok(selected)
}

/// A decimal `int`, with `-` but without `+`.
fn index(text: &[u8]) -> Option<i32> {
    if text.starts_with(b"+") {
        return None;
    }
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = gufo_crypto::sha256::Sha256::new();
    // A fresh hash is not finished, the only error.
    let digest = hash.update(bytes).and_then(|()| hash.finish()).unwrap_or_default();
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
#[path = "video_tests.rs"]
mod tests;
