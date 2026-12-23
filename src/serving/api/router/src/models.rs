//! `/v1/models` and `/models`.

use crate::ffi::{GUFO_API_AUDIO, GUFO_API_IMAGE, GUFO_API_TEXT, GufoApiModel};
use crate::host::{Host, Raised, bytes};
use crate::json::Json;
use crate::reply::Answer;
use gufo_http_server::HandlerRequest;
use std::time::{SystemTime, UNIX_EPOCH};

fn entry(list: &mut Json, model: &GufoApiModel, created: f64) {
    list.object(|o| {
        o.key("id").string(bytes(&model.id));
        o.key("object").string(b"model");
        o.key("created").number(created);
        o.key("owned_by").string(bytes(&model.owned_by));
        if model.context_length > 0 {
            o.key("context_length").count(model.context_length);
        }
        for (key, value) in [("root", &model.root), ("capability", &model.capability)] {
            if value.len > 0 {
                o.key(key).string(bytes(value));
            }
        }
        if model.gufo.len > 0 {
            o.key("gufo").raw(bytes(&model.gufo));
        }
        if model.modalities != 0 {
            o.key("architecture").object(|architecture| {
                architecture.key("input_modalities").array(|modalities| {
                    for (bit, name) in [
                        (GUFO_API_TEXT, "text"),
                        (GUFO_API_IMAGE, "image"),
                        (GUFO_API_AUDIO, "audio"),
                    ] {
                        if model.modalities & bit != 0 {
                            modalities.string(name.as_bytes());
                        }
                    }
                });
            });
        }
    });
}

pub fn models(host: &Host, _request: &HandlerRequest) -> Result<Answer, Raised> {
    #[allow(clippy::cast_precision_loss)]
    let created =
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |now| now.as_secs() as f64);
    let mut outcome = Ok(true);
    let mut body = Json::default();
    body.object(|o| {
        o.key("object").string(b"list");
        o.key("data").array(|list| {
            outcome = host.models(|model| entry(list, model, created));
        });
    });
    outcome.map(|_| Answer::ok(body.into_bytes()))
}
