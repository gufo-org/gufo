//! `/v1/rerank` and its aliases.
//!
//! llama-server's four routes share one handler there; llama-swap forwards all
//! four. `/v2/rerank` is Cohere's v2 route, which vLLM also serves; Cohere's
//! SDK v2 and the clients built on it (`LangChain`, `LlamaIndex`, `LiteLLM`)
//! post there and read the Jina form's `results`.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json::Json;
use crate::memory::no_memory;
use crate::reply::Answer;
use crate::rerank_request::{Input, Request, Stop, parse, read, texts_of};
use crate::service::{Inputs, Model, Refusal, Refused};
use gufo_json::{Numbers, Value};

const SCHEMA: &[u8] = b"gufo.rerank-api.v1";

fn add(inputs: &mut Inputs<'_>, input: &Input<'_>) -> Result<(), Raised> {
    inputs.add_input()?;
    input
        .parts()
        .try_for_each(|part| inputs.add_part(part.kind, part.prefix, part.value.as_bytes()))
}

/// The error of a status other than success.
fn refusal(refused: &Refused, documents: usize) -> Result<Answer, Raised> {
    let or = |fallback: &'static [u8]| match refused.message.as_slice() {
        [] => fallback,
        message => message,
    };
    match refused.why {
        Refusal::Cancelled => {
            Ok(Answer::service_error(499, b"rerank request cancelled", "cancelled"))
        }
        Refusal::TooLong => {
            let which = if refused.failed_index < documents {
                format!("document at index {}", refused.failed_index)
            } else {
                "a document".to_string()
            };
            let text = format!("{which} exceeds the model's context window");
            Ok(Answer::service_error(400, text.as_bytes(), "context_length_exceeded"))
        }
        Refusal::Invalid | Refusal::InvalidAudio | Refusal::InvalidVideo => {
            Answer::service_error_from(400, or(b"invalid rerank input"), "invalid_input")
        }
        Refusal::Unsupported => {
            Answer::service_error_from(400, or(b"unsupported rerank input"), "unsupported_input")
        }
        Refusal::DeviceLost => {
            Ok(Answer::service_error(503, b"GPU device lost; restart the server", "device_lost"))
        }
        Refusal::Failed => Answer::service_error_from(500, or(b"rerank failed"), "rerank_failed"),
    }
}

/// The document as the Jina form returns it: a string comes back as
/// `{"text": ...}`, as vLLM and Jina return it; an object as sent.
fn sent_document(entry: &mut Json, sent: &Value) -> Result<(), Raised> {
    entry.key("document");
    if let Value::String(text) = sent {
        entry.object(|document| {
            document.key("text").string(text.as_bytes());
        });
        return Ok(());
    }
    let text = gufo_json::dump(sent, Numbers::Canonical).map_err(|_| no_memory())?;
    entry.raw(text.as_bytes());
    Ok(())
}

/// A number that is smaller the higher the finite `score` is, and among equal
/// scores the lower the document's `index`, its low half. Sorting these takes
/// neither a second block nor a look at the scores.
fn rank(score: f32, index: u32) -> u64 {
    // Adding 0 turns -0, which equals 0, into it.
    let bits = (score + 0.0).to_bits();
    let falling = if score < 0.0 { bits } else { !bits & (u32::MAX >> 1) };
    u64::from(falling) << 32 | u64::from(index)
}

fn results(
    json: &mut Json,
    request: &Request<'_>,
    scores: &[f32],
    order: &[u64],
) -> Result<(), Raised> {
    // `{"index":1234,"relevance_score":-0.12345678},` and a little more.
    json.reserve(order.len() * 48);
    let mut done = Ok(());
    json.array(|list| {
        for &rank in order {
            let index = (rank & u64::from(u32::MAX)) as usize;
            list.object(|entry| {
                entry.key("index").count(index);
                entry.key(if request.tei { "score" } else { "relevance_score" });
                entry.float(scores[index]);
                if request.return_text {
                    entry.key("text").strings(texts_of(&request.documents[index]));
                }
                if request.return_documents && done.is_ok() {
                    done = sent_document(entry, &request.sent[index]);
                }
            });
        }
    });
    done
}

fn score(model: Model<'_>, call: &Call<'_>) -> Result<Answer, Stop> {
    let root = parse(call.body)?;
    let request = read(&root, |name| model.service.names().serves(name.as_bytes()))?;
    let documents = request.documents.len();
    let mut inputs = model.inputs(documents + 1)?;
    add(&mut inputs, &request.query)?;
    for document in &request.documents {
        add(&mut inputs, document)?;
    }
    let ran = model.rerank(&mut inputs, request.instruction, request.truncate, call.cancel)?;
    let scored = match ran {
        Ok(scored) => scored,
        Err(refused) => return Ok(refusal(&refused, documents)?),
    };
    let scores = scored.values().next().unwrap_or_default();
    if scores.len() < documents {
        return Err(Raised(b"rerank service returned too few scores".to_vec()).into());
    }
    let tokens: usize = scored.token_counts.iter().sum();
    // Highest score first; equal scores keep their input order.
    let mut order = Vec::new();
    order.try_reserve_exact(documents).map_err(|_| no_memory())?;
    order.extend((0u32..).zip(&scores[..documents]).map(|(index, &score)| rank(score, index)));
    order.sort_unstable();
    order.truncate(request.top_n);

    let id = model.id();
    let mut body = Json::default();
    if request.tei {
        results(&mut body, &request, scores, &order)?;
    } else {
        body.open().key("model").string(id).key("object").string(b"list");
        body.key("usage").object(|usage| {
            usage.key("prompt_tokens").count(tokens).key("total_tokens").count(tokens);
        });
        body.key("results");
        results(&mut body, &request, scores, &order)?;
        body.close();
    }
    let mut answer = Answer::ok(body.into_bytes()?);
    answer.headers = vec![
        ("Content-Type", b"application/json".to_vec()),
        ("X-Gufo-Schema", SCHEMA.to_vec()),
        ("X-Gufo-Rerank-Backend", model.backend().to_vec()),
    ];
    answer.details = [b"model=", id].concat();
    answer.details.extend_from_slice(
        format!(
            " documents={documents} results={} prompt_tokens={tokens} shape={}",
            order.len(),
            if request.tei { "tei" } else { "jina" },
        )
        .as_bytes(),
    );
    Ok(answer)
}

pub fn rerank(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    host.with_model(
        host.rerank(),
        ("rerank service is not ready", "rerank_service_unavailable"),
        |model| {
            if call.method != "POST" {
                return Ok(Answer::service_error(
                    405,
                    b"HTTP method is not supported for this rerank endpoint",
                    "method_not_allowed",
                ));
            }
            match score(model, call) {
                Ok(answer) => Ok(answer),
                Err(Stop::Refused(answer)) => Ok(*answer),
                Err(Stop::Raised(raised)) => Err(raised),
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_order_as_scores_do() {
        let tiny = f32::from_bits(1);
        let mut scores =
            vec![0.0, -0.0, 1.0, -1.0, 0.5, 0.5, tiny, -tiny, f32::MAX, f32::MIN, 1e-20, -3.5, 0.0];
        let mut bits = 7u32;
        scores.extend((0..5000).filter_map(|_| {
            bits = bits.wrapping_mul(2_891_336_453).wrapping_add(12_345);
            Some(f32::from_bits(bits)).filter(|score| score.is_finite())
        }));
        let mut want: Vec<usize> = (0..scores.len()).collect();
        // Stable, so equal scores keep their order.
        want.sort_by(|&left, &right| scores[right].partial_cmp(&scores[left]).unwrap());
        let mut order: Vec<u64> =
            (0u32..).zip(&scores).map(|(index, &score)| rank(score, index)).collect();
        order.sort_unstable();
        let order: Vec<usize> =
            order.iter().map(|rank| (rank & u64::from(u32::MAX)) as usize).collect();
        assert_eq!(order, want);
    }
}
