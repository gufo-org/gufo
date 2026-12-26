//! One request of the text model, as the routes that reply to it see it.

use crate::host::Raised;
use crate::json::Json;
use crate::memory::copy;
use gufo_chat_request::GufoChatSampling;
use gufo_chat_request::completion::Completion;
use gufo_model_record::ModelRecord;
use gufo_text_backend::{
    Backend, Caller, Chat, ChatApi, Generated, GufoTextModelCancel, Listener, Parser, Run,
    Sampling, Start, Stop,
};
use gufo_text_scheduler::Progress;
use std::sync::Arc;

pub fn write_progress(progress: Progress, json: &mut Json) {
    json.key("total").count(progress.total);
    json.key("cache").count(progress.cached);
    json.key("processed").count(progress.processed);
    json.key("time_ms").number(progress.time_ms as f64);
}

impl From<Raised> for Stop {
    fn from(raised: Raised) -> Self {
        Self::Threw(raised.0)
    }
}

/// What the client asked of its reply.
#[derive(Clone, Copy)]
pub struct Wanted {
    pub stream: bool,
    pub include_usage: bool,
    pub return_progress: bool,
    pub cache_persist: bool,
    pub parallel_tool_calls: bool,
    /// `GUFO_GENERATION_TOOL_CHOICE_*`.
    pub tool_choice: u32,
    /// How many alternatives of each token, `None` for no probabilities.
    pub logprobs: Option<u32>,
}

/// Lends `request` to `call` as the text model takes it.
pub fn lend<T>(
    request: &Completion,
    call: impl FnOnce(&gufo_text_backend::Completion<'_>) -> T,
) -> T {
    // At most four, so not sized by the request.
    let stops: Vec<_> = request.stops.iter().map(|stop| stop.as_bytes()).collect();
    let sampling: &GufoChatSampling = &request.sampling;
    call(&gufo_text_backend::Completion {
        prompt: request.prompt.as_bytes(),
        sampling: Sampling::Request(sampling),
        stops: &stops,
        lora: &request.lora,
        cache_prompt: request.cache_prompt,
        cache_persist: request.cache_persist,
        cache_capture: request.cache_capture,
        ignore_eos: request.streaming.ignore_eos,
        logprobs: request.streaming.logprobs,
    })
}

/// The request's own limit, or else the server's.
pub fn token_limit(limit: Option<u32>, served: &ModelRecord) -> usize {
    match limit {
        None | Some(0) => served.settings.max_tokens,
        Some(limit) => limit as usize,
    }
}

/// Anthropic's wording, which Claude Code answers by compacting the
/// conversation instead of failing the turn.
fn messages_wording(stop: Stop) -> Stop {
    match stop {
        Stop::TooLong { sizes: Some((tokens, most)), .. } => Stop::TooLong {
            message: format!("prompt is too long: {tokens} tokens > {most} maximum").into_bytes(),
            sizes: None,
        },
        stop => stop,
    }
}

/// A request that the model has admitted.
pub struct Generation {
    run: Box<dyn Run>,
    api: ChatApi,
    /// `None` for a completion.
    chat: Option<Arc<Chat>>,
    model: Vec<u8>,
    pub wanted: Wanted,
}

impl Generation {
    /// Reads a chat body of `api` and starts it.
    pub fn start_chat(
        backend: &Backend,
        caller: Caller<'_>,
        (api, body): (ChatApi, &[u8]),
        image_budget_bytes: usize,
        cancel: GufoTextModelCancel,
    ) -> Result<Self, Stop> {
        let chat = backend.model.decode_chat(caller, api, body, image_budget_bytes)?;
        let facts = chat.facts();
        let wanted = Wanted {
            stream: facts.stream,
            include_usage: facts.include_usage,
            return_progress: facts.return_progress,
            cache_persist: facts.cache_persist,
            parallel_tool_calls: facts.parallel_tool_calls,
            tool_choice: facts.tool_choice,
            logprobs: chat.logprobs(),
        };
        let mut model = copy(chat.model().unwrap_or_default())?;
        let mut max_tokens = chat.max_tokens();
        if api == ChatApi::Chat {
            if max_tokens.is_none() {
                max_tokens = Some(backend.model.served()?.settings.max_tokens);
            }
        } else if model.is_empty() {
            model = copy(&backend.model.served()?.names.primary)?;
        }
        let chat = Arc::new(chat);
        let start = Start {
            max_tokens: max_tokens.unwrap_or(0),
            observe: wanted.stream || places_logprobs(api, wanted.logprobs),
            return_progress: wanted.return_progress,
            cancel,
        };
        let run = backend
            .source()
            .start_chat(caller, &chat, start)
            .map_err(|stop| if api == ChatApi::Messages { messages_wording(stop) } else { stop })?;
        Ok(Self { run, api, chat: Some(chat), model, wanted })
    }

    pub fn start_completion(
        backend: &Backend,
        caller: Caller<'_>,
        request: &Completion,
        served: &ModelRecord,
        cancel: GufoTextModelCancel,
    ) -> Result<Self, Stop> {
        let streaming = &request.streaming;
        let start = Start {
            max_tokens: token_limit(request.max_tokens, served),
            observe: streaming.stream,
            return_progress: streaming.return_progress,
            cancel,
        };
        let run =
            lend(request, |request| backend.source().start_completion(caller, request, start))?;
        let wanted = Wanted {
            stream: streaming.stream,
            include_usage: streaming.include_usage,
            return_progress: streaming.return_progress,
            cache_persist: request.cache_persist,
            parallel_tool_calls: false,
            tool_choice: 0,
            logprobs: streaming.logprobs,
        };
        let model = copy(&served.names.primary)?;
        Ok(Self { run, api: ChatApi::Chat, chat: None, model, wanted })
    }

    pub fn model(&self) -> &[u8] {
        &self.model
    }

    /// The conversation it answers. A completion has none.
    pub fn chat(&self) -> Result<&Chat, Stop> {
        self.chat.as_deref().ok_or_else(|| Stop::threw("the request has no conversation"))
    }

    /// Runs the request to its end, once.
    pub fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        let whole = listener.is_none();
        self.run.run(listener).map_err(|stop| {
            if whole && self.api == ChatApi::Messages { messages_wording(stop) } else { stop }
        })
    }

    /// Ends the request early, also while it runs.
    pub fn cancel(&self) {
        self.run.cancel();
    }

    pub fn parser(&self) -> Result<Parser<'_>, Stop> {
        self.chat()?.parser()
    }
}

/// Only Responses places probabilities by the pieces of a whole reply.
fn places_logprobs(api: ChatApi, logprobs: Option<u32>) -> bool {
    api == ChatApi::Responses && logprobs.is_some()
}
