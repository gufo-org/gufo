//! `gufo video`: the command line; src/cli/video resolves the preset and
//! runs the generation.

use crate::dispatch::{Host, error, print};
use crate::parser::{Kind, Parser};

/// The parsed command line (`GufoCliVideoRequest`). `None` keeps the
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
    pub loras: Vec<Vec<u8>>,
}

fn parser() -> (Parser, [usize; 25]) {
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
            b"exact, exact-1344x768, fast, aggressive, turbo, turbo-544, turbo-fullres, or dev (default: exact)",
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
        add(
            b"",
            b"--lora",
            b"PATH[:SCALE]",
            b"Fold a MiniMax H3 LoRA safetensors adapter into transformer weights (repeatable)",
            output_group,
            Kind::Custom,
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
        lora,
    ] = indices;
    let mut loras: Vec<Vec<u8>> = Vec::new();
    let parsed = match parser.parse_with(
        args,
        &|text| host.parse_float(text),
        &mut |index, _, value| {
            if index == lora {
                loras.push(value.to_vec());
            }
            Ok(())
        },
    ) {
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
        loras,
    };
    let (code, print_usage) = host.video(&request);
    if print_usage {
        print(&parser.help());
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<crate::parser::Parsed, Vec<u8>> {
        let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
        parser().0.parse(&args, &|_| None)
    }

    #[test]
    fn option_values_are_not_read_as_options() {
        let (_, indices) = parser();
        let parsed = parse(&[
            "--model",
            "--preset",
            "--steps=7",
            "--preset=dev",
            "--frames-dir=frames",
            "--profile",
            "A fox",
        ])
        .unwrap();
        assert_eq!(parsed.bytes(indices[0]), Some(b"--preset".to_vec()));
        assert_eq!(parsed.int(indices[11]), Some(7));
        assert_eq!(parsed.bytes(indices[2]), Some(b"dev".to_vec()));
        assert!(parsed.flag(indices[23]));
        assert_eq!(parsed.joined_positionals(), b"A fox".to_vec());
        let help_value = parse(&["--model", "--help", "A fox"]).unwrap();
        assert!(!help_value.help);
        assert_eq!(help_value.bytes(indices[0]), Some(b"--help".to_vec()));
        assert!(parse(&["--help"]).unwrap().help);
    }

    #[test]
    fn overrides_reject_partial_integers_without_the_value() {
        let error = |args: &[&str]| String::from_utf8(parse(args).unwrap_err()).unwrap();
        assert!(error(&["--steps=7junk"]).starts_with("error: invalid value '7junk' for '--steps"));
        assert!(error(&["--width", ""]).contains("for '--width <N>': empty value"));
        assert!(error(&["--seed", ""]).contains("empty value"));
        assert!(error(&["--seed=x"]).starts_with("error: invalid value 'x' for '--seed"));
    }
}
