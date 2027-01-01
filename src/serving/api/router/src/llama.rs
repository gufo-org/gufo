//! llama-server's `/props` and `/slots`, on servers with a text model.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json::{self, Json};
use crate::reply::Answer;
use crate::text::{missing, served};
use gufo_http::request::{Lookup, query_param};
use gufo_model_record::ModelRecord;
use gufo_text_backend::Backend;
use gufo_text_scheduler::{
    Gauges, GufoSchedulerSession, PromptStateGauges, SharedStateGauges, TextMetrics,
};

fn props_body(
    served: &ModelRecord,
    sessions: usize,
    max_prompt_tokens: Option<usize>,
    requested: &[u8],
) -> Result<Vec<u8>, Raised> {
    let own = &served.names.primary;
    let settings = &served.settings;
    json::object(|o| {
        o.key("model").string(if requested.is_empty() { own } else { requested });
        o.key("model_alias").string(own);
        o.key("template").string(b"");
        o.key("model_info").object(|_| {});
        for (key, value) in [
            ("model_path", &served.path),
            ("model_ftype", &served.ftype),
            ("build_info", &served.version),
        ] {
            if !value.is_empty() {
                o.key(key).string(value);
            }
        }
        if sessions > 0 {
            o.key("total_slots").count(sessions);
        }
        // Sessions sharing their state (#715) hold prompts up to this length;
        // a longer one is refused with 507 insufficient_memory_permanent.
        if let Some(most) = max_prompt_tokens {
            o.key("max_prompt_tokens").count(most);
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
    let Some(backend) = host.text() else { return Ok(missing()) };
    let served = served(backend)?;
    let sessions = backend.source().sessions().len();
    let most = backend.model.shared_state().map(|shared| shared.max_prompt_tokens);
    props_body(&served, sessions, most, &requested).map(Answer::ok)
}

/// `task_id`, `state` and an always-empty `prompt` remain for older clients;
/// prompt text is not exposed.
#[allow(clippy::cast_possible_truncation)]
fn slot_entry(
    list: &mut Json,
    (id, slot): (usize, &GufoSchedulerSession),
    served: &ModelRecord,
    speculative: bool,
) {
    let task = |json: &mut Json| limit(json, slot.processing, slot.request_id as usize);
    list.object(|o| {
        o.key("id").count(id);
        o.key("n_ctx").count(served.settings.context);
        o.key("speculative").bool(speculative);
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
        o.key("model").string(&served.names.primary);
    });
}

/// One entry per execution session.
pub fn slots(host: &Host, _request: &Call<'_>) -> Result<Answer, Raised> {
    let Some(backend) = host.text() else { return Ok(missing()) };
    let served = served(backend)?;
    let mut sessions = backend.source().sessions();
    let speculative = !sessions.is_empty() && backend.source().speculative();
    if sessions.is_empty() {
        sessions.push(GufoSchedulerSession::default());
    }
    let mut body = Json::default();
    body.array(|list| {
        for entry in sessions.iter().enumerate() {
            slot_entry(list, entry, &served, speculative);
        }
    });
    Ok(Answer::ok(body.into_bytes()?))
}

/// The Prometheus text of the text model.
pub fn metrics_text(backend: &Backend) -> Result<String, Raised> {
    let sessions = backend.source().sessions();
    let context = served(backend)?.settings.context;
    let stats = backend.source().stats();
    let used = sessions.iter().map(|session| session.prompt_tokens + session.generated_tokens);
    Ok(TextMetrics::get().render(&Gauges {
        used_tokens: used.sum(),
        capacity_tokens: sessions.len().saturating_mul(context),
        shared: backend.model.shared_state().map(|shared| SharedStateGauges {
            shared_bytes: shared.shared_bytes as u64,
            charged_bytes: shared.charged_bytes as u64,
            reclaimable_bytes: shared.reclaimable_bytes as u64,
            max_prompt_tokens: shared.max_prompt_tokens as u64,
            waits: stats.state_waits,
            pauses: stats.state_pauses,
            preemptions: stats.state_preemptions,
        }),
        budget: backend.source().prompt_budget().map(|budget| PromptStateGauges {
            budget_bytes: budget.budget_bytes as u64,
            used_bytes: budget.used_bytes as u64,
            available_bytes: budget.available_bytes() as u64,
        }),
    }))
}
