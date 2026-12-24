//! `/v1/embeddings` and llama.cpp's `/embeddings` and `/embedding`.

use crate::app::Call;
use crate::ffi::{
    GUFO_API_PART_AUDIO, GUFO_API_PART_IMAGE, GUFO_API_PART_TEXT, GUFO_API_PART_VIDEO,
};
use crate::host::{Host, Raised};
use crate::json::Json;
use crate::memory::no_memory;
use crate::reply::Answer;
use crate::service::{Inputs, Model, Refusal, Refused};
use gufo_embedding_request::{Failure, GufoEmbeddingPart, Outcome, decode};

const SCHEMA: &[u8] = b"gufo.embeddings-api.v1";
/// Longest accepted input in tokens, as `gufo::ext::kMaxInputTokens`.
const MAX_INPUT_TOKENS: usize = crate::ffi::GUFO_API_MAX_INPUT_TOKENS;

/// What the decoder asks and reports, kept with the first callback failure.
struct Decoder<'a> {
    model: Model<'a>,
    inputs: Inputs<'a>,
    raised: Option<Raised>,
}

impl Decoder<'_> {
    fn keep<T>(&mut self, result: Result<T, Raised>) -> Outcome<T> {
        result.map_err(|raised| {
            self.raised = Some(raised);
            Failure::Stopped
        })
    }
}

impl gufo_embedding_request::Host for Decoder<'_> {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok(self.model.service.names().serves(name.as_bytes()))
    }

    fn prompt(&mut self, name: &[u8]) -> Outcome<Option<Vec<u8>>> {
        Ok(self.model.service.prompts().by_name.get(name).cloned())
    }

    fn input(&mut self) -> Outcome<()> {
        let added = self.inputs.add_input();
        self.keep(added)
    }

    fn part(&mut self, kind: GufoEmbeddingPart, value: &[u8]) -> Outcome<()> {
        let (kind, prefix) = match kind {
            GufoEmbeddingPart::Text => (GUFO_API_PART_TEXT, ""),
            GufoEmbeddingPart::Image => (GUFO_API_PART_IMAGE, ""),
            GufoEmbeddingPart::Audio => (GUFO_API_PART_AUDIO, ""),
            GufoEmbeddingPart::Video => (GUFO_API_PART_VIDEO, ""),
            GufoEmbeddingPart::JpegBase64 => (GUFO_API_PART_IMAGE, "data:image/jpeg;base64,"),
        };
        let added = self.inputs.add_part(kind, prefix, value);
        self.keep(added)
    }
}

/// The factor that renormalizes a vector's leading components, which
/// Matryoshka truncation keeps. The service has already checked that they have
/// a usable norm.
fn renormalize(kept: &[f32]) -> f64 {
    let sum: f64 = kept.iter().fold(0.0, |sum, &x| sum + f64::from(x) * f64::from(x));
    1.0 / sum.sqrt()
}

struct Shape {
    native: bool,
    base64: bool,
    /// 0 means the model's full width.
    dimensions: usize,
}

fn item(list: &mut Json, index: usize, full: &[f32], shape: &Shape) {
    if shape.dimensions == 0 || shape.dimensions >= full.len() {
        return entry(list, index, full.iter().copied(), shape);
    }
    let kept = &full[..shape.dimensions];
    let scale = renormalize(kept);
    #[allow(clippy::cast_possible_truncation)]
    let values = kept.iter().map(|&x| (f64::from(x) * scale) as f32);
    entry(list, index, values, shape);
}

/// One item. llama.cpp's native form nests the pooled vector in a one-element
/// list.
fn entry(list: &mut Json, index: usize, values: impl ExactSizeIterator<Item = f32>, shape: &Shape) {
    list.object(|o| {
        if shape.native {
            o.key("index").count(index).key("embedding").array(|nested| {
                nested.floats(values);
            });
            return;
        }
        o.key("object").string(b"embedding").key("index").count(index).key("embedding");
        if shape.base64 {
            o.base64(values);
        } else {
            o.floats(values);
        }
    });
}

/// The error of a status other than success.
fn refusal(refused: &Refused) -> Result<Answer, Raised> {
    let or = |fallback: &'static [u8]| match refused.message.as_slice() {
        [] => fallback,
        message => message,
    };
    match refused.why {
        Refusal::Cancelled => {
            Ok(Answer::service_error(499, b"embedding request cancelled", "cancelled"))
        }
        Refusal::TooLong => {
            let index = refused.failed_index;
            let text = format!(
                "input at index {index} exceeds the {MAX_INPUT_TOKENS}-token context window"
            );
            Ok(Answer::service_error(400, text.as_bytes(), "context_length_exceeded"))
        }
        Refusal::Invalid | Refusal::Unsupported => {
            Answer::service_error_from(400, or(b"invalid embedding input"), "invalid_image_input")
        }
        Refusal::InvalidAudio => {
            Answer::service_error_from(400, &refused.message, "invalid_audio_input")
        }
        Refusal::InvalidVideo => {
            Answer::service_error_from(400, &refused.message, "invalid_video_input")
        }
        Refusal::DeviceLost => {
            Ok(Answer::service_error(503, b"GPU device lost; restart the server", "device_lost"))
        }
        Refusal::Failed => {
            Answer::service_error_from(500, or(b"embedding failed"), "embedding_failed")
        }
    }
}

fn embed(host: &Host, model: Model<'_>, call: &Call<'_>) -> Result<Answer, Raised> {
    let mut options = host.embedding_defaults();
    options.native = u8::from(call.path != "/v1/embeddings");
    let prompt = &model.service.prompts().default_name;
    let mut decoder = Decoder { model, inputs: model.inputs(0)?, raised: None };
    let decoded = decode(call.body, prompt, options, &mut decoder);
    if let Some(raised) = decoder.raised {
        return Err(raised);
    }
    let options = match decoded {
        Ok(options) => options,
        Err(Failure::Rejected(rejection)) => {
            let status = u16::try_from(rejection.status).unwrap_or(500);
            return Answer::service_error_from(
                status,
                rejection.message.as_bytes(),
                rejection.code,
            );
        }
        Err(Failure::NoMemory) => return Err(no_memory()),
        Err(_) => return Err(Raised(b"embedding decoder failed".to_vec())),
    };
    let shape = Shape {
        native: options.native != 0,
        base64: options.base64 != 0,
        dimensions: usize::try_from(options.dimensions).unwrap_or(usize::MAX),
    };
    let inputs = decoder.inputs.count;
    let results = match model.embed(&mut decoder.inputs, &options, call.cancel)? {
        Ok(results) => results,
        Err(refused) => return refusal(&refused),
    };
    let tokens: usize = results.token_counts.iter().sum();
    let width = results.values().next().map_or(0, <[f32]>::len);
    let mut body = Json::default();
    if !shape.native {
        body.open().key("object").string(b"list").key("data");
    }
    body.array(|list| {
        for (index, full) in results.values().enumerate() {
            item(list, index, full, &shape);
        }
    });
    if !shape.native {
        body.key("model").string(model.id()).key("usage").object(|usage| {
            usage.key("prompt_tokens").count(tokens).key("total_tokens").count(tokens);
        });
        body.close();
    }
    let mut answer = Answer::ok(body.into_bytes()?);
    answer.headers = vec![
        ("Content-Type", b"application/json".to_vec()),
        ("X-Gufo-Schema", SCHEMA.to_vec()),
        ("X-Gufo-Embedding-Backend", model.backend().to_vec()),
    ];
    answer.details = [b"model=", model.id()].concat();
    answer.details.extend_from_slice(
        format!(
            " inputs={} prompt_tokens={tokens} dimensions={} encoding_format={}{}",
            inputs,
            if shape.dimensions == 0 { width } else { shape.dimensions },
            if shape.base64 { "base64" } else { "float" },
            if shape.native { " shape=llama.cpp" } else { "" },
        )
        .as_bytes(),
    );
    Ok(answer)
}

pub fn embeddings(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    host.with_model(
        host.embeddings(),
        ("EmbeddingGemma 2 service is not ready", "embedding_service_unavailable"),
        |model| {
            if call.method != "POST" {
                return Ok(Answer::service_error(
                    405,
                    b"HTTP method is not supported for this embeddings endpoint",
                    "method_not_allowed",
                ));
            }
            embed(host, model, call)
        },
    )
}
