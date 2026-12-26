//! llama-server's `/props` and `/slots`, on servers with a text model.

use crate::app::Call;
use crate::ffi::{GufoApiProps, GufoApiSlot};
use crate::host::{Host, Raised, bytes};
use crate::json::{self, Json};
use crate::reply::Answer;
use crate::text::missing;
use gufo_http::request::{Lookup, query_param};
use gufo_model_record::ModelRecord;

fn props_body(
    served: &ModelRecord,
    props: &GufoApiProps,
    requested: &[u8],
) -> Result<Vec<u8>, Raised> {
    let own = &served.names.primary;
    let settings = &served.settings;
    json::object(|o| {
        o.key("model").string(if requested.is_empty() { own } else { requested });
        o.key("model_alias").string(own);
        o.key("template").string(b"");
        o.key("model_info").object(|_| {});
        for (key, value) in [("model_path", &served.path), ("build_info", &served.version)] {
            if !value.is_empty() {
                o.key(key).string(value);
            }
        }
        if props.slots > 0 {
            o.key("total_slots").count(props.slots);
        }
        // Sessions sharing their state (#715) hold prompts up to this length;
        // a longer one is refused with 507 insufficient_memory_permanent.
        if props.shared_state {
            o.key("max_prompt_tokens").count(props.max_prompt_tokens);
        }
        // What a request without sampling fields gets.
        o.key("default_generation_settings").object(|generation| {
            if settings.context > 0 {
                generation.key("n_ctx").count(settings.context);
            }
            generation.key("params").object(|params| {
                let sampling = served.default_sampling();
                for (key, value) in [
                    ("temperature", sampling.temperature.into()),
                    ("top_k", sampling.top_k.into()),
                    ("top_p", sampling.top_p.into()),
                    ("min_p", sampling.min_p.into()),
                    ("seed", sampling.seed as f64),
                    ("repeat_penalty", sampling.repeat_penalty.into()),
                    ("repeat_last_n", sampling.repeat_last_n as f64),
                    ("frequency_penalty", sampling.frequency_penalty.into()),
                    ("presence_penalty", sampling.presence_penalty.into()),
                ] {
                    params.key(key).number(value);
                }
                // -1 means no default limit, as in llama-server, which reports
                // both keys.
                for key in ["max_tokens", "n_predict"] {
                    limit(params.key(key), settings.max_tokens > 0, settings.max_tokens);
                }
            });
        });
        o.key("modalities").object(|modalities| {
            modalities.key("vision").bool(settings.images);
            modalities.key("video").bool(false);
            modalities.key("audio").bool(false);
        });
    })
}

/// `count`, or -1 without one.
fn limit(json: &mut Json, some: bool, count: usize) {
    if some {
        json.count(count);
    } else {
        json.number(-1.0);
    }
}

/// `model` is accepted and not required, as in llama-server outside router
/// mode. Fields the model does not report are left out rather than sent as
/// zero.
pub fn props(host: &Host, request: &Call<'_>) -> Result<Answer, Raised> {
    let requested = match query_param(request.query.as_bytes(), b"model") {
        Lookup::Found(model) => model,
        Lookup::Missing => Vec::new(),
        Lookup::NoMemory => return Err(Raised(b"std::bad_alloc".to_vec())),
    };
    let Some(model) = host.text() else { return Ok(missing()) };
    let served = model.served()?;
    let mut body = Ok(Vec::new());
    host.props(|props| body = props_body(&served, props, &requested))?;
    Ok(Answer::ok(body?))
}

/// `task_id`, `state` and an always-empty `prompt` remain for older clients;
/// prompt text is not exposed.
#[allow(clippy::cast_possible_truncation)]
fn slot_entry(list: &mut Json, id: usize, slot: &GufoApiSlot) {
    let task = |json: &mut Json| limit(json, slot.processing, slot.request as usize);
    list.object(|o| {
        o.key("id").count(id);
        o.key("n_ctx").count(slot.context);
        o.key("speculative").bool(slot.speculative);
        o.key("is_processing").bool(slot.processing);
        task(o.key("id_task"));
        task(o.key("task_id"));
        o.key("state").count(usize::from(slot.processing));
        o.key("n_prompt_tokens").count(slot.prompt_tokens);
        o.key("n_prompt_tokens_cache").count(slot.cached_prompt_tokens);
        o.key("n_prompt_tokens_processed").count(slot.processed_prompt_tokens);
        o.key("prompt_ms").number(slot.prefill_ms);
        o.key("predicted_ms").number(slot.decode_ms);
        o.key("draft_rounds").count(slot.draft_rounds);
        o.key("draft_proposed").count(slot.draft_tokens);
        o.key("draft_accepted").count(slot.draft_accepted_tokens);
        o.key("prompt").string(b"");
        o.key("next_token").array(|next| {
            next.object(|token| {
                token.key("has_next_token").bool(slot.processing);
                token.key("has_new_line").bool(false);
                limit(token.key("n_remain"), slot.processing, slot.remaining_tokens);
                token.key("n_decoded").count(slot.generated_tokens);
            });
        });
        o.key("model").string(bytes(&slot.model));
    });
}

/// One entry per execution session.
pub fn slots(host: &Host, _request: &Call<'_>) -> Result<Answer, Raised> {
    let mut outcome = Ok(true);
    let mut body = Json::default();
    body.array(|list| {
        let mut id = 0;
        outcome = host.slots(|slot| {
            slot_entry(list, id, slot);
            id += 1;
        });
    });
    outcome?;
    Ok(Answer::ok(body.into_bytes()?))
}
