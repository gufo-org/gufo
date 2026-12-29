//! `gufo video`: the command line, its overrides on the preset, and the
//! parameter and telemetry reports. The host (`host`) asks the video
//! provider for the preset, its rules and the generation.

pub(crate) mod host;
pub(crate) mod report_file;

use gufo_video_parameters::Parameters;

use crate::dispatch::{Host, print};
use crate::host::crt::error_text;
use crate::options::command::{self, Bytes, path, text};
use crate::options::lora::VideoLoras;
use crate::video::host::{Generation, Reply};

/// The parsed command line. `None` keeps the
/// preset's value or the default.
#[derive(Debug, Clone, PartialEq, clap::Parser)]
#[command(
    name = "gufo video",
    about = "Generate MiniMax H3 text-to-video on an AMD RDNA 3.5 GPU.\n\
             Supply a model directory and a positional text prompt. Canvas, frame,\n\
             and denoising defaults come from the selected preset."
)]
pub(crate) struct Request {
    /// MiniMax H3 model directory
    #[arg(short, long, value_name = "DIR", value_parser = path(), help_heading = "Model & Output")]
    pub model: Option<Bytes>,
    /// Destination MP4 path
    #[arg(short, long, value_name = "MP4", value_parser = path(), help_heading = "Model & Output")]
    pub output: Option<Bytes>,
    /// exact, exact-1344x768, fast, aggressive or dev (default: exact); with a --lora trained for
    /// few steps, turbo, turbo-960x544 or turbo-1344x768
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "exact")]
    #[arg(help_heading = "Model & Output")]
    pub preset: Bytes,
    /// FL2VA first-frame anchor (PNG/JPEG/WebP, display orientation)
    #[arg(long, value_name = "FILE", value_parser = path(), help_heading = "Model & Output")]
    pub first_frame: Option<Bytes>,
    /// FL2VA last-frame anchor; with --first-frame the first stretches to the canvas and the last
    /// is cover-cropped
    #[arg(long, value_name = "FILE", value_parser = path(), help_heading = "Model & Output")]
    pub last_frame: Option<Bytes>,
    /// Ref2VA image, video or audio file to follow; repeat it for more, in the order the prompt
    /// numbers them (<Picture 1>, <Video 1>, <Audio 1>)
    #[arg(long, value_name = "FILE", value_parser = path(), help_heading = "Model & Output")]
    pub reference: Vec<Bytes>,
    #[command(flatten)]
    pub loras: VideoLoras,
    /// Noise RNG seed (default: 42)
    #[arg(long, value_name = "N", default_value_t = 42, help_heading = "Denoising")]
    pub seed: u64,
    /// Override preset internal canvas width
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub width: Option<i32>,
    /// Override preset internal canvas height
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub height: Option<i32>,
    /// Override preset encoded width
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub output_width: Option<i32>,
    /// Override preset encoded height
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub output_height: Option<i32>,
    /// Canvas shape within the preset's size, from 1:4 to 4:1 (such as 16:9, 1:1 or 9:16)
    #[arg(long, value_name = "W:H", value_parser = text(), help_heading = "Denoising")]
    pub aspect_ratio: Option<Bytes>,
    /// Override preset frame count (22+17n), or the length of the only reference with sound
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub frames: Option<i32>,
    /// Override preset denoising evaluations
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub steps: Option<i32>,
    /// Override preset active DiT prefix blocks
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub blocks: Option<i32>,
    /// Override preset denoiser reuse interval (1 = off)
    #[arg(long, value_name = "N", help_heading = "Denoising")]
    pub reuse: Option<i32>,
    /// row-parallel or scalar (default: row-parallel)
    #[arg(long = "attention-kernel", value_name = "NAME", value_parser = text(), default_value = "row-parallel")]
    #[arg(help_heading = "Diagnostics")]
    pub kernel: Bytes,
    /// Frames to extract (first,middle,last or frame indices)
    #[arg(long, value_name = "LIST", value_parser = text(), help_heading = "Diagnostics")]
    pub selected_frames: Option<Bytes>,
    /// PPM frame dump directory
    #[arg(long, value_name = "DIR", value_parser = path(), help_heading = "Diagnostics")]
    pub frames_dir: Option<Bytes>,
    /// Final F32 latent dump directory
    #[arg(long, value_name = "DIR", value_parser = path(), help_heading = "Diagnostics")]
    pub latents_dir: Option<Bytes>,
    /// Skip AudioVAE (requires --no-mux)
    #[arg(long, help_heading = "Diagnostics")]
    pub no_audio: bool,
    /// Skip MP4 composition (requires --frames-dir)
    #[arg(long, help_heading = "Diagnostics")]
    pub no_mux: bool,
    /// Pinned source manifest override
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Diagnostics")]
    pub manifest: Option<Bytes>,
    /// Parameter report JSON path
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Diagnostics")]
    pub parameters: Option<Bytes>,
    /// Timing and memory report JSON path
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Diagnostics")]
    pub report: Option<Bytes>,
    /// Print phase progress and hardware metrics
    #[arg(long, help_heading = "General")]
    pub profile: bool,
    /// Prompt words, joined with spaces
    #[arg(value_name = "PROMPT", value_parser = text())]
    pub words: Vec<Bytes>,
}

impl Request {
    fn prompt(&self) -> Bytes {
        let mut prompt = Bytes::new();
        self.words.iter().for_each(|word| command::join(&mut prompt, word));
        prompt
    }
}

/// Runs `gufo video` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    // The preset and its validation come from the providers the built-in
    // extensions register, before the command line is read.
    let registry = host.open_registry();
    host.close_registry(registry);
    let command = command::command::<Request>(&[]);
    let request = match command::parse::<Request>(command.clone(), args) {
        Err(refused) => return command::refuse(&refused),
        Ok((mut request, matches)) => {
            request.loras.order(&matches);
            request
        }
    };
    let resolved = resolve(
        |name| host.video_preset(name),
        |references| host.video_reference_frames(references),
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
            print(&command::help(command));
            return if message.is_empty() { 0 } else { 2 };
        }
    };
    if let Err(message) = report_file::write(&resolved.parameters_path, &resolved.description) {
        fail(message.as_bytes());
        return 1;
    }
    host.video_generate(&resolved.generation, &mut |reply| {
        let (code, text) = resolved.finish(reply);
        error_text(&[&text]);
        code
    })
}

fn fail(message: &[u8]) {
    error_text(&[b"Error: ", message, b"\n"]);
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
    reference_frames: impl Fn(&[Bytes]) -> Result<Option<i32>, Vec<u8>>,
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
    p.aspect_ratio = request.aspect_ratio.clone().unwrap_or_default();
    if let Some(list) = &request.selected_frames {
        p.selected_frames = selected_frames(list, p.frames)?;
    }
    let prompt = request.prompt();
    check_outputs(&request, &prompt, &p)?;
    // Not for a preset that only writes frames.
    if p.mux && request.frames.is_none() && !request.reference.is_empty() {
        p.frames = reference_frames(&request.reference)?.unwrap_or(p.frames);
    }
    let sha256 = sha256_hex(&prompt);
    let description = describe(&p, request.seed, &sha256)?;

    let base = if p.mux { &request.output } else { &request.frames_dir };
    let base = base.as_deref().unwrap_or_default();
    let beside =
        |path: Option<Bytes>, suffix: &[u8]| path.unwrap_or_else(|| [base, suffix].concat());
    Ok(Resolved {
        description,
        parameters_path: beside(request.parameters, b".parameters.json"),
        telemetry_path: beside(request.report, b".telemetry.json"),
        generation: Generation {
            model: request.model.unwrap_or_default(),
            output: request.output.unwrap_or_default(),
            first_frame: request.first_frame.unwrap_or_default(),
            last_frame: request.last_frame.unwrap_or_default(),
            references: request.reference,
            frames_dir: request.frames_dir.unwrap_or_default(),
            latents_dir: request.latents_dir.unwrap_or_default(),
            manifest: request.manifest,
            prompt,
            seed: request.seed,
            profile: request.profile,
            parameters: p,
            loras: request.loras,
        },
    })
}

/// Whether the command line names what the parameters read and write.
fn check_outputs(request: &Request, prompt: &[u8], p: &Parameters) -> Result<(), &'static [u8]> {
    if request.model.is_none() || prompt.is_empty() {
        return Err(b"MiniMax H3 video requires --model and a prompt");
    }
    let keyframes = request.first_frame.is_some() || request.last_frame.is_some();
    if keyframes && !request.reference.is_empty() {
        return Err(b"--reference can't be combined with --first-frame or --last-frame");
    }
    if keyframes && request.aspect_ratio.is_some() {
        return Err(b"the keyframes set the aspect ratio; leave --aspect-ratio out");
    }
    if !p.mux && request.frames_dir.is_none() {
        return Err(b"--no-mux requires --frames-dir");
    }
    if !p.decode_audio && p.mux {
        return Err(b"--no-audio requires --no-mux");
    }
    if p.mux && request.output.is_none() {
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
