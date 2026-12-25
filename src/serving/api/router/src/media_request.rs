//! The requests that create media jobs or upscale an image: which fields each
//! route takes, and the order in which they are checked.

use crate::app::Call;
use crate::form::{Checked, Form, Refusal, concat, reject, reject_field};
use crate::json::Json;
use crate::media::{Family, job_suffix};
use crate::reply::Answer;
use gufo_media_service::{
    Audio, AudioRequest, Created, Facts, GufoMediaService, Image, ObjectRequest, OptionValue,
    Prepared, Support, Upscaled, Video,
};
use std::time::{SystemTime, UNIX_EPOCH};

const MUSIC_FIELDS: [&str; 21] = [
    "model",
    "prompt",
    "negative_prompt",
    "lyrics",
    "language",
    "bpm",
    "key",
    "beats_per_bar",
    "duration",
    "seed",
    "steps",
    "guidance",
    "score",
    "score_format",
    "plan_only",
    "reference_audio",
    "video",
    "video_id",
    "image",
    "response_format",
    "gufo",
];
const SOUND_EFFECT_FIELDS: [&str; 13] = [
    "model",
    "prompt",
    "negative_prompt",
    "duration",
    "seed",
    "steps",
    "guidance",
    "reference_audio",
    "video",
    "video_id",
    "image",
    "response_format",
    "gufo",
];
const IMAGE_UPSCALE_FIELDS: [&str; 5] = ["model", "image", "scale", "response_format", "gufo"];
const VIDEO_UPSCALE_FIELDS: [&str; 5] = ["model", "video", "video_id", "scale", "gufo"];
const VIDEO_INTERPOLATE_FIELDS: [&str; 6] =
    ["model", "video", "video_id", "fps", "multiplier", "gufo"];
const OBJECT_FIELDS: [&str; 8] =
    ["model", "prompt", "image", "seed", "steps", "guidance", "response_format", "gufo"];

/// `core::kMaxImagePixels`.
const MAX_PIXELS: u64 = 32 << 20;

/// What a request asks, and what the model accepts.
pub struct Request<'a> {
    pub media: &'a GufoMediaService,
    pub facts: &'a Facts,
    pub call: &'a Call<'a>,
}

/// Refuses a field the model does not take, or lacks.
fn check(support: Support, present: bool, name: &str) -> Checked<()> {
    let (problem, code) = match (support, present) {
        (Support::Unsupported, true) => ("does not accept", "unsupported_parameter"),
        (Support::Required, false) => ("requires", "missing_parameter"),
        _ => return Ok(()),
    };
    let name = name.as_bytes();
    reject(name, &[b"this model ", problem.as_bytes(), b" '", name, b"'"], code)
}

/// What a decoder said of `name`.
fn undecodable<T>(name: &str, reason: &[u8], code: &'static str) -> Checked<T> {
    reject(name.as_bytes(), &[name.as_bytes(), b": ", reason], code)
}

#[allow(clippy::cast_possible_truncation)] // As `static_cast<float>`.
fn single(value: f64) -> f32 {
    value as f32
}

impl Request<'_> {
    fn read(&self, fields: &[&str]) -> Checked<Form<'_>> {
        let form = Form::read(self.call.content_type(), self.call.body)?;
        form.check_known(fields)?;
        if let Some(model) = form.string("model")?
            && !self.media.names().serves(model)
        {
            return Err(Refusal::Request {
                status: 404,
                param: b"model".to_vec(),
                message: concat(&[b"model '", model, b"' is not served here"])?,
                code: "model_not_found".into(),
            });
        }
        Ok(form)
    }

    fn options<'f>(&self, form: &'f Form<'_>) -> Checked<Vec<(&'f str, OptionValue<'f>)>> {
        let known = &self.facts.options;
        form.options(|name| {
            known.iter().find(|(known, _)| known == name.as_bytes()).map(|(_, kind)| *kind)
        })
    }

    fn video<'f>(&self, form: &'f Form<'_>) -> Checked<Video<'f>> {
        let bytes = form.media("video")?;
        let id = form.string("video_id")?;
        match (bytes, id) {
            (Some(_), Some(_)) => {
                reject(b"video_id", &[b"give video or video_id, not both"], "invalid_value")
            }
            (Some(bytes), None) => Ok(Video::Bytes(bytes)),
            (None, None) => Ok(Video::None),
            (None, Some(id)) => match self.media.file(id, "content") {
                Ok((_, media_type)) if media_type == b"video/mp4" => Ok(Video::Job(id)),
                _ => reject_field("video_id", " must name a completed video job", "invalid_value"),
            },
        }
    }

    fn required_video<'f>(&self, form: &'f Form<'_>) -> Checked<Video<'f>> {
        let video = self.video(form)?;
        if !video.is_present() {
            return reject(b"video", &[b"video or video_id is required"], "missing_parameter");
        }
        Ok(video)
    }

    /// Refuses the request because the model lacks what the route needs.
    fn model_lacks<T>(&self, problem: &[u8]) -> Checked<T> {
        reject(
            b"model",
            &[b"model ", &self.media.names().primary, problem],
            "unsupported_parameter",
        )
    }

    fn factor(&self, form: &Form<'_>) -> Checked<i32> {
        let factors = &self.facts.factors;
        let Some(first) = factors.first() else { return self.model_lacks(b" does not upscale") };
        let Some(scale) = form.integer("scale")? else { return Ok(*first) };
        if let Some(factor) = factors.iter().find(|factor| i64::from(**factor) == scale) {
            return Ok(*factor);
        }
        let list = factors.iter().map(i32::to_string).collect::<Vec<_>>().join(", ");
        let message = [b"this model upscales by ", list.as_bytes()];
        reject(b"scale", &message, "unsupported_parameter")
    }

    /// Queues the job. The model checked the request before the header is.
    fn create(&self, job: Prepared<'_>) -> Checked<Created> {
        let suffix = job_suffix(self.call.header("x-gufo-job-id"))?;
        Ok(self.media.create(job, suffix)?)
    }

    fn image(&self, name: &str, data: &[u8]) -> Checked<Image> {
        self.media.decode_image(data).or_else(|reason| undecodable(name, &reason, "invalid_image"))
    }

    fn audio(&self, name: &str, data: &[u8]) -> Checked<Audio> {
        self.media.decode_audio(data).or_else(|reason| undecodable(name, &reason, "invalid_audio"))
    }

    pub fn create_job(&self, family: &Family) -> Checked<Created> {
        match family.kind {
            "music" => self.create_audio(true),
            "sound_effects" => self.create_audio(false),
            "video_upscale" => self.create_upscale(),
            "video_interpolate" => self.create_interpolate(),
            _ => self.create_object(),
        }
    }

    fn create_audio(&self, music: bool) -> Checked<Created> {
        let fields: &[&str] = if music { &MUSIC_FIELDS } else { &SOUND_EFFECT_FIELDS };
        let (form, facts) = (self.read(fields)?, self.facts);
        let text = |name| form.string(name).map(Option::unwrap_or_default);
        let prompt = text("prompt")?;
        let negative_prompt = text("negative_prompt")?;
        let lyrics = text("lyrics")?;
        let language = form.string("language")?;
        let bpm = form.number("bpm")?;
        let key = form.string("key")?;
        let beats = match form.integer("beats_per_bar")?.map(i32::try_from) {
            None => None,
            Some(Ok(beats @ 1..=64)) => Some(beats),
            Some(_) => {
                return reject_field("beats_per_bar", " must be in [1, 64]", "invalid_value");
            }
        };
        let duration = form.number("duration")?;
        let score = text("score")?;
        let mut score_format = text("score_format")?;
        if !score_format.is_empty() && score.is_empty() {
            return reject_field("score_format", " needs a score", "invalid_value");
        }
        // A score without a format is in the model's first declared format.
        if !score.is_empty() && score_format.is_empty() {
            score_format = facts.formats.first().map_or(b"", |format| format);
        }
        let plan_only = form.boolean("plan_only")?.unwrap_or(false);
        let guidance = form.number("guidance")?.map(single);
        let steps = form.steps()?;
        let seed = form.seed()?;
        let format = form.string("response_format")?.unwrap_or(b"wav");
        if !matches!(format, b"wav" | b"wav_float" | b"mp4") {
            return reject_field(
                "response_format",
                " must be wav, wav_float or mp4",
                "invalid_value",
            );
        }
        let video = self.video(&form)?;
        if format == b"mp4" && (!video.is_present() || plan_only) {
            let message = " mp4 adds the audio to a video: give video or video_id";
            return reject_field("response_format", message, "invalid_value");
        }
        if video.is_present() {
            // Report the field the client used.
            check(facts.video, true, if form.has("video") { "video" } else { "video_id" })?;
        }
        let image = match form.media("image")? {
            None => None,
            Some(data) => {
                check(facts.image, true, "image")?;
                Some(self.image("image", &data)?)
            }
        };
        let audio = match form.media("reference_audio")? {
            None => None,
            Some(data) => {
                check(facts.reference_audio, true, "reference_audio")?;
                Some(self.audio("reference_audio", &data)?)
            }
        };
        let options = self.options(&form)?;
        let request = AudioRequest {
            music,
            prompt,
            negative_prompt,
            lyrics,
            language,
            bpm,
            key,
            beats_per_bar: beats,
            duration,
            score,
            score_format,
            plan_only,
            guidance,
            steps,
            seed,
            image,
            reference_audio: audio,
            options: &options,
        };
        self.create(self.media.audio(&request, format, video)?)
    }

    fn create_upscale(&self) -> Checked<Created> {
        let form = self.read(&VIDEO_UPSCALE_FIELDS)?;
        let factor = self.factor(&form)?;
        let options = self.options(&form)?;
        let video = self.required_video(&form)?;
        self.create(self.media.upscale(factor, &options, video)?)
    }

    fn create_interpolate(&self) -> Checked<Created> {
        let form = self.read(&VIDEO_INTERPOLATE_FIELDS)?;
        if !self.facts.interpolate {
            return self.model_lacks(b" does not interpolate frames");
        }
        let fps = form.number("fps")?;
        let multiplier = form.number("multiplier")?;
        if fps.is_some() && multiplier.is_some() {
            let message = b"give fps or multiplier, not both";
            return reject(b"multiplier", &[message], "invalid_value");
        }
        if fps.is_none() && multiplier.is_none() {
            return reject(b"fps", &[b"fps or multiplier is required"], "missing_parameter");
        }
        if fps.is_some_and(|fps| !(fps > 0.0 && fps <= 240.0)) {
            return reject_field("fps", " must be in (0, 240]", "invalid_value");
        }
        if multiplier.is_some_and(|times| !(times > 1.0 && times <= 16.0)) {
            return reject_field("multiplier", " must be in (1, 16]", "invalid_value");
        }
        let options = self.options(&form)?;
        let video = self.required_video(&form)?;
        self.create(self.media.interpolate(fps, multiplier, &options, video)?)
    }

    fn create_object(&self) -> Checked<Created> {
        let (form, facts) = (self.read(&OBJECT_FIELDS)?, self.facts);
        let prompt = form.string("prompt")?.unwrap_or_default();
        check(facts.prompt, !prompt.is_empty(), "prompt")?;
        let data = form.media("image")?;
        check(facts.image, data.is_some(), "image")?;
        let takes = |accepted: bool, present: bool, name: &str| {
            if accepted { Ok(()) } else { check(Support::Unsupported, present, name) }
        };
        let seed = form.seed()?;
        takes(facts.seed, seed.is_some(), "seed")?;
        let steps = form.steps()?;
        takes(facts.steps, steps.is_some(), "steps")?;
        let guidance = form.number("guidance")?.map(single);
        takes(facts.guidance, guidance.is_some(), "guidance")?;
        let default = facts.formats.first().map_or(&b""[..], |format| format);
        let format = form.string("response_format")?.unwrap_or(default);
        if !facts.formats.iter().any(|known| known == format) {
            let message = [b"this model does not write '", format, b"'"];
            return reject(b"response_format", &message, "unsupported_parameter");
        }
        let options = self.options(&form)?;
        let image = match &data {
            None => None,
            Some(data) => Some(self.image("image", data)?),
        };
        let request =
            ObjectRequest { prompt, image, seed, steps, guidance, format, options: &options };
        self.create(self.media.object(&request)?)
    }

    /// `POST /v1/images/upscale`, which answers with the image.
    pub fn upscale_image(&self) -> Checked<Answer> {
        let (form, facts) = (self.read(&IMAGE_UPSCALE_FIELDS)?, self.facts);
        let factor = self.factor(&form)?;
        if form.string("response_format")?.is_some_and(|format| format != b"b64_json") {
            return reject_field("response_format", " must be b64_json", "invalid_value");
        }
        let Some(data) = form.media("image")? else {
            return reject_field("image", " is required", "missing_parameter");
        };
        let options = self.options(&form)?;
        let image = self.image("image", &data)?;
        if (facts.max_width > 0 && image.width > facts.max_width)
            || (facts.max_height > 0 && image.height > facts.max_height)
        {
            let problem = format!(" is larger than {}x{}", facts.max_width, facts.max_height);
            return reject_field("image", &problem, "invalid_value");
        }
        let side = |side: i32| u64::from(side.unsigned_abs()) * u64::from(factor.unsigned_abs());
        if side(image.width).saturating_mul(side(image.height)) > MAX_PIXELS {
            return reject(b"image", &[b"the upscaled image would be too large"], "invalid_value");
        }
        let cancel = self.call.cancel;
        let cancelled = || cancel.is_cancelled();
        let Upscaled { width, height, png } =
            self.media.upscale_image(&image, factor, &options, &cancelled)?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let mut body = Json::default();
        body.reserve(png.len().div_ceil(3).saturating_mul(4).saturating_add(160));
        body.object(|o| {
            o.key("created").raw(now.as_secs().to_string().as_bytes());
            o.key("data").array(|data| {
                data.object(|item| {
                    item.key("b64_json").base64_bytes(&png);
                });
            });
            o.key("gufo").object(|gufo| {
                gufo.key("size").string(format!("{width}x{height}").as_bytes());
                gufo.key("scale").raw(factor.to_string().as_bytes());
            });
        });
        let body = body.into_bytes()?;
        let headers = vec![("Content-Type", b"application/json".to_vec())];
        Ok(Answer { headers, ..Answer::ok(body) })
    }
}
