//! What a MiniMax H3 job may ask for: the model names and the preset each
//! selects, the outputs a size and format allow, job IDs, and the progress
//! each generation phase stands for.

/// The model every alias stands for.
pub const ROOT_MODEL: &str = "minimax-h3";

/// `video_` and 24 lowercase hex digits.
pub const ID_LEN: usize = 30;
const ID_PREFIX: &[u8] = b"video_";

/// A MiniMax H3 model name: the root model or one fixed to a preset.
pub fn is_h3_model(model: &str) -> bool {
    matches!(
        model,
        "minimax-h3"
            | "minimax-h3-exact"
            | "minimax-h3-fast"
            | "minimax-h3-aggressive"
            | "minimax-h3-dev"
            | "minimax-h3-fullres"
            | "minimax-h3-turbo"
            | "minimax-h3-turbo-544"
            | "minimax-h3-turbo-fullres"
    )
}

/// Whether `model` allows `preset`: the root model allows all of them.
fn model_matches_preset(model: &str, preset: &str) -> bool {
    model == ROOT_MODEL
        || matches!(
            (model, preset),
            ("minimax-h3-exact", "exact-512")
                | ("minimax-h3-fast", "fast-384")
                | ("minimax-h3-aggressive", "aggressive-320")
                | ("minimax-h3-dev", "development-256")
                | ("minimax-h3-fullres", "exact-1344x768")
                | ("minimax-h3-turbo", "turbo-512")
                | ("minimax-h3-turbo-544", "turbo-960x544")
                | ("minimax-h3-turbo-fullres", "turbo-1344x768")
        )
}

/// The generation parameters admission checks, as the host read them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Parameters {
    pub preset: String,
    pub frames: i32,
    pub evaluations: i32,
    pub internal_width: i32,
    pub internal_height: i32,
    pub output_width: i32,
    pub output_height: i32,
    pub mux: bool,
    pub decode_audio: bool,
    pub selected_frames: usize,
    /// The first selected frame, when there is one.
    pub first_selected_frame: i32,
}

/// What a job asks for besides its prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Output {
    pub model: String,
    pub size: String,
    pub seconds: String,
    pub output_format: String,
    pub parameters: Parameters,
    pub seed: u64,
}

/// Whether the parameters produce what the request names: the frames of its
/// duration (`frames`, from the provider), a preset its model allows, and
/// one of the released outputs: a muxed MP4 with audio at 512x512 or
/// 1344x768, or one development frame as a 256x256 PPM.
pub fn matches_output_contract(output: &Output, frames: Option<i32>) -> bool {
    let p = &output.parameters;
    if frames != Some(p.frames) || !model_matches_preset(&output.model, &p.preset) {
        return false;
    }
    let size = output.size.as_str();
    match output.output_format.as_str() {
        "mp4" => {
            let square = size == "512x512"
                && p.output_width == 512
                && p.output_height == 512
                && matches!(
                    p.preset.as_str(),
                    "exact-512" | "fast-384" | "aggressive-320" | "turbo-512"
                );
            let fast_wide = size == "960x544"
                && p.preset == "turbo-960x544"
                && (p.internal_width, p.internal_height) == (960, 544)
                && (p.output_width, p.output_height) == (960, 544);
            let released_full_resolution = size == "1344x768"
                && matches!(p.preset.as_str(), "exact-1344x768" | "turbo-1344x768")
                && (p.internal_width, p.internal_height) == (1344, 768)
                && (p.output_width, p.output_height) == (1344, 768);
            (square || fast_wide || released_full_resolution)
                && p.mux
                && p.decode_audio
                && p.selected_frames == 0
        }
        "ppm" => {
            size == "256x256"
                && p.preset == "development-256"
                && (p.internal_width, p.internal_height) == (256, 256)
                && (p.output_width, p.output_height) == (256, 256)
                && !p.mux
                && !p.decode_audio
                && p.selected_frames == 1
        }
        _ => false,
    }
}

/// Whether the sizes and format are a released output, as a recovered job
/// must name one.
pub fn is_released_output(output_format: &str, size: &str) -> bool {
    matches!(
        (output_format, size),
        ("mp4", "512x512" | "960x544" | "1344x768") | ("ppm", "256x256")
    )
}

/// A job ID: `video_` and 24 lowercase hex digits.
pub fn is_video_id(id: &[u8]) -> bool {
    id.len() == ID_LEN
        && id.starts_with(ID_PREFIX)
        && id[ID_PREFIX.len()..].iter().all(|&byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// The progress a generation phase reports, in percent: each phase covers a
/// range, scaled by `completed` of `total`; an unknown phase reads as 1.
pub fn progress_percent(phase: &str, completed: i32, total: i32) -> i32 {
    let (begin, end) = match phase {
        "inventory" => (1, 3),
        "prompt" => (3, 10),
        "denoiser" => (10, 80),
        "video_vae" => (80, 90),
        "audio_vae" => (90, 97),
        "media" => (97, 99),
        _ => return 1,
    };
    if total <= 0 {
        return begin;
    }
    // In 64 bits: the C++ product overflowed for totals above 2^31 / 70.
    let bounded = i64::from(completed.clamp(0, total));
    let scaled = (i64::from(end - begin) * bounded) / i64::from(total);
    begin + scaled as i32
}

/// The file a development job's selected frame is written to: its number
/// right-aligned in four characters, filled with zeros, as C++ `std::setw(4)`
/// with `std::setfill('0')` writes it (the fill goes before a sign: -1 is
/// `00-1`).
pub fn frame_file_name(frame: i32) -> String {
    format!("frame-{:0>4}.ppm", frame.to_string())
}
