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
use std::cmp::Ordering;

const SCHEMA: &[u8] = b"gufo.rerank-api.v1";

fn add(inputs: &mut Inputs<'_>, input: &Input<'_>) -> Result<(), Raised> {
    inputs.add_input()?;
    input.iter().try_for_each(|part| inputs.add_part(part.kind, part.prefix, part.value.as_bytes()))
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

fn results(
    json: &mut Json,
    request: &Request<'_>,
    scores: &[f32],
    order: &[usize],
) -> Result<(), Raised> {
    // `{"index":1234,"relevance_score":-0.12345678},` and a little more.
    json.reserve(order.len() * 48);
    let mut done = Ok(());
    json.array(|list| {
        for &index in order {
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
    let mut inputs = model.inputs()?;
    add(&mut inputs, &request.query)?;
    for document in &request.documents {
        add(&mut inputs, document)?;
    }
    let documents = request.documents.len();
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
    order.extend(0..documents);
    // Sorts in place; the service has refused scores that are not finite.
    order.sort_unstable_by(|&left, &right| {
        let by_score = scores[right].partial_cmp(&scores[left]).unwrap_or(Ordering::Equal);
        by_score.then(left.cmp(&right))
    });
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
