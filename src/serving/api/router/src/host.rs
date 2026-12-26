//! The callbacks of `GufoApiHost` as safe calls.

use crate::cache_events::Log;
use crate::decision::Decider;
use crate::ffi::{
    GUFO_API_AUDIO, GUFO_API_IMAGE, GUFO_API_TEXT, GufoApiHost, GufoApiModel, GufoApiProps,
    GufoApiRequestLog, GufoApiSlot, GufoApiTranscriptionRunner,
};
use crate::memory::copy;
use crate::painter::Painter;
use crate::reply::Answer;
use crate::service::Model;
use crate::socket::Realtime;
use crate::text_model::TextModel;
use gufo_audio::clip::Transcriber;
use gufo_audio::speech::Speaker;
use gufo_embedding_request::GufoEmbeddingOptions;
use gufo_ffi::guard;
use gufo_http_server::{GufoHttpBytesSink, GufoHttpSliceView};
use gufo_image_service::GufoImageService;
use gufo_media_service::GufoMediaService;
use gufo_serve_host::ServedNames;
use gufo_video_jobs::GufoVideoJobs;
use std::ffi::c_void;

/// Jobs waiting in the queue and the one running, if any.
pub struct Jobs {
    pub queued: u64,
    pub running: u64,
}

/// The message of an exception a callback caught.
#[derive(Debug)]
pub struct Raised(pub Vec<u8>);

impl From<gufo_video_jobs::Raised> for Raised {
    fn from(raised: gufo_video_jobs::Raised) -> Self {
        Self(raised.0)
    }
}

pub fn view(bytes: &[u8]) -> GufoHttpSliceView {
    GufoHttpSliceView { data: bytes.as_ptr(), len: bytes.len() }
}

/// The bytes of a view that a callback passed.
#[allow(unsafe_code)]
pub fn bytes(view: &GufoHttpSliceView) -> &[u8] {
    // SAFETY: views reach this crate only inside callbacks, whose contract in
    // api.h keeps the bytes valid for the call that this borrow is within.
    unsafe { gufo_ffi::input(view.data, view.len) }.unwrap_or_default()
}

/// What a data callback writes to: the visitor of its values, and its error.
struct Out<'a, T: ?Sized> {
    visit: &'a mut T,
    error: Vec<u8>,
}

/// # Safety
/// `out` must be the `Out<F>` of the callback being run.
#[allow(unsafe_code)]
unsafe fn visit<T, F: FnMut(&T)>(out: *mut c_void, value: *const T) {
    guard((), || {
        // SAFETY: the caller passes back the pointer `ask` gave it, and
        // a value valid for this call.
        let (out, value) = unsafe { (&mut *out.cast::<Out<'_, F>>(), value.as_ref()) };
        if let Some(value) = value {
            (out.visit)(value);
        }
    });
}

#[allow(unsafe_code)]
extern "C" fn value_visitor<T, F: FnMut(&T)>(out: *mut c_void, value: *const T) {
    // SAFETY: `ask` pairs this function with an `Out<F>`.
    unsafe { visit::<T, F>(out, value) }
}

#[allow(unsafe_code)]
extern "C" fn bytes_visitor<F: FnMut(&GufoHttpSliceView)>(
    out: *mut c_void,
    data: *const u8,
    len: usize,
) {
    // SAFETY: as for `value_visitor`; the view is a local.
    unsafe { visit::<GufoHttpSliceView, F>(out, &GufoHttpSliceView { data, len }) }
}

#[allow(unsafe_code)]
extern "C" fn keep_error<F>(out: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `ask` pairs this function with an `Out<F>`, and the
        // message is valid for this call.
        let (out, message) =
            unsafe { (&mut *out.cast::<Out<'_, F>>(), gufo_ffi::input(data, len)) };
        out.error = copy(message.unwrap_or_default()).unwrap_or_else(|Raised(text)| text);
    });
}

/// The callback that passes bytes to a visitor of `_visitor`'s type.
pub fn visit_bytes<F: FnMut(&GufoHttpSliceView)>(_visitor: &F) -> GufoHttpBytesSink {
    Some(bytes_visitor::<F>)
}

/// The callback that passes values to a visitor of `_visitor`'s type.
#[allow(unsafe_code)]
pub fn visit_value<T, F: FnMut(&T)>(
    _visitor: &F,
) -> Option<unsafe extern "C" fn(*mut c_void, *const T)> {
    Some(value_visitor::<T, F>)
}

/// Runs a data callback with `visitor` behind its `out`; false when there was
/// no data. The callback `call` passes on must be the sink
/// for this visitor.
pub fn ask<F>(
    visitor: &mut F,
    call: impl FnOnce(GufoHttpBytesSink, *mut c_void) -> i32,
) -> Result<bool, Raised> {
    let mut out = Out { visit: visitor, error: Vec::new() };
    match call(Some(keep_error::<F>), (&raw mut out).cast()) {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(Raised(out.error)),
    }
}

pub struct Host {
    table: GufoApiHost,
    device_lost_message: Vec<u8>,
}

// SAFETY: `Host::new` requires callbacks and a context usable from any thread.
#[allow(unsafe_code)]
unsafe impl Send for Host {}
// SAFETY: as above; the callbacks may run concurrently.
#[allow(unsafe_code)]
unsafe impl Sync for Host {}

/// The Rust services behind the table's pointers, which every request shares.
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<gufo_embed::GufoEmbedService>();
    shared::<gufo_decision::GufoDecisionService>();
    shared::<gufo_media_service::GufoMediaService>();
    shared::<GufoVideoJobs>();
    shared::<gufo_image_service::GufoImageService>();
};

#[allow(unsafe_code)]
impl Host {
    /// `None` when a callback every server needs is missing.
    ///
    /// # Safety
    /// The callbacks and their context must stay valid for the host's
    /// lifetime, for concurrent calls from any thread.
    pub unsafe fn new(table: &GufoApiHost) -> Option<Self> {
        table.device_lost?;
        table.ready?;
        table.models?;
        table.log_enabled?;
        table.log?;
        table.log_request?;
        // SAFETY: the caller guarantees the table's bytes.
        let message = unsafe {
            gufo_ffi::input(table.device_lost_message.data, table.device_lost_message.len)
        }?;
        Some(Self { table: *table, device_lost_message: message.to_vec() })
    }

    pub fn device_lost_message(&self) -> &[u8] {
        &self.device_lost_message
    }

    pub fn has_text(&self) -> bool {
        self.table.props.is_some() && self.table.slots.is_some()
    }

    pub fn has_metrics(&self) -> bool {
        self.table.metrics.is_some() || self.embeddings().is_some() || self.rerank().is_some()
    }

    /// Whether a model beside the text model lost its device. Reports nothing.
    pub fn models_lost(&self) -> bool {
        let models = [self.embeddings(), self.rerank()];
        models.iter().flatten().any(|model| model.service.device_lost())
            || self.media().is_some_and(GufoMediaService::device_lost)
            || self.image_service().is_some_and(GufoImageService::device_lost)
            || self.video().is_some_and(GufoVideoJobs::device_lost)
    }

    /// Whether a model lost its device; the first time starts the shutdown.
    pub fn device_lost(&self) -> bool {
        let lost = self.models_lost();
        // SAFETY: `new` requires valid callbacks; so for every call below.
        self.table.device_lost.is_some_and(|call| unsafe { call(self.table.context, lost) } != 0)
    }

    /// The jobs of a server that has a queue of them, for `/health`.
    pub fn jobs(&self) -> Option<Jobs> {
        if let Some((queued, running)) = self.video().map(GufoVideoJobs::counts) {
            return Some(Jobs { queued: queued as u64, running: running as u64 });
        }
        let (queued, running) = self.media()?.counts();
        Some(Jobs { queued, running })
    }

    fn ask_bytes<F: FnMut(&GufoHttpSliceView)>(
        &self,
        callback: Option<
            unsafe extern "C" fn(
                *mut c_void,
                GufoHttpBytesSink,
                GufoHttpBytesSink,
                *mut c_void,
            ) -> i32,
        >,
        mut visitor: F,
    ) -> Result<bool, Raised> {
        let Some(callback) = callback else { return Ok(false) };
        ask(&mut visitor, |error, out| {
            // SAFETY: the sinks match `out`.
            unsafe { callback(self.table.context, Some(bytes_visitor::<F>), error, out) }
        })
    }

    /// The ID of the model that serves, when one is ready.
    pub fn ready(&self) -> Result<Option<Vec<u8>>, Raised> {
        let mut model = Vec::new();
        if self.ask_bytes(self.table.ready, |id| model = bytes(id).to_vec())? {
            return Ok(Some(model));
        }
        if self.video().is_some() {
            return Ok(Some(gufo_video_jobs::MODELS[0].into()));
        }
        let models = [self.embeddings(), self.rerank()];
        let ready = models.into_iter().flatten().find(|model| model.service.ready().is_ok());
        let names = || self.image_service().map(|images| images.service().names());
        let names = || names().or_else(|| Some(self.decisions()?.names()));
        let names = || names().or_else(|| self.media().map(GufoMediaService::names));
        let id = ready.map(Model::id).or_else(|| Some(&names()?.primary[..]));
        Ok(id.map(<[u8]>::to_vec))
    }

    /// The metrics of the text model, or else of another model that has some.
    pub fn metrics(&self) -> Result<Vec<u8>, Raised> {
        let other = self.table.metrics.is_none().then(|| self.rerank()).flatten();
        if let Some(model) = self.embeddings().filter(|_| !self.has_text()).or(other) {
            return Ok(model.service.render_metrics().into_bytes());
        }
        let mut text = Vec::new();
        self.ask_bytes(self.table.metrics, |part| text.extend_from_slice(bytes(part)))?;
        Ok(text)
    }

    /// Passes every served model to `visitor`, in listing order.
    pub fn models<F: FnMut(&GufoApiModel)>(&self, mut visitor: F) -> Result<(), Raised> {
        if let Some(text) = self.text() {
            let served = text.served()?;
            let settings = &served.settings;
            for id in std::iter::once(&served.names.primary).chain(&served.names.aliases) {
                visitor(&GufoApiModel {
                    id: view(id),
                    owned_by: view(b"gufo"),
                    context_length: settings.context,
                    root: view(b""),
                    capability: view(b""),
                    gufo: view(b""),
                    modalities: GUFO_API_TEXT | if settings.images { GUFO_API_IMAGE } else { 0 },
                });
            }
        }
        if let Some(call) = self.table.models {
            let context = self.table.context;
            ask(&mut visitor, |error, out| {
                // SAFETY: the sinks match `out`.
                unsafe { call(context, Some(value_visitor::<GufoApiModel, F>), error, out) }
            })?;
        }
        for (index, id) in self.video().iter().flat_map(|video| {
            let models = gufo_video_jobs::MODELS.iter().map(|model| model.as_bytes());
            models.chain(video.aliases().iter().map(Vec::as_slice)).enumerate()
        }) {
            let root = if index == 0 { "" } else { gufo_video_jobs::MODELS[0] };
            visitor(&GufoApiModel {
                id: view(id),
                owned_by: view(b"operator-supplied-minimax"),
                context_length: 0,
                root: view(root.as_bytes()),
                capability: view(b"video"),
                gufo: view(b""),
                modalities: 0,
            });
        }
        let mut list =
            |names: &ServedNames, owner: &str, capability: &str, gufo: &[u8], modalities| {
                for id in std::iter::once(&names.primary).chain(&names.aliases) {
                    visitor(&GufoApiModel {
                        id: view(id),
                        owned_by: view(owner.as_bytes()),
                        context_length: 0,
                        root: view(b""),
                        capability: view(capability.as_bytes()),
                        gufo: view(gufo),
                        modalities,
                    });
                }
            };
        let ready = |model: &Model<'_>| model.service.ready().is_ok();
        if let Some(images) = self.image_service() {
            list(images.service().names(), "operator-supplied-qwen", "image", b"", 0);
        }
        if let Some(model) = self.embeddings().filter(ready) {
            list(model.service.names(), "operator-supplied-gemma", "embedding", b"", 0);
        }
        if let Some(model) = self.rerank().filter(ready) {
            list(model.service.names(), "gufo", "rerank", b"", 0);
        }
        if let Some(decider) = self.decisions() {
            let media = if decider.multimodal() { GUFO_API_IMAGE | GUFO_API_AUDIO } else { 0 };
            list(decider.names(), "gufo", "decision", b"", GUFO_API_TEXT | media);
        }
        if let Some(media) = self.media() {
            let facts = media.facts();
            list(media.names(), "gufo", facts.capability.name(), &facts.description, 0);
        }
        Ok(())
    }

    pub fn props<F: FnMut(&GufoApiProps)>(&self, mut visitor: F) -> Result<bool, Raised> {
        let Some(call) = self.table.props else { return Ok(false) };
        ask(&mut visitor, |error, out| {
            // SAFETY: the sinks match `out`.
            unsafe { call(self.table.context, Some(value_visitor::<GufoApiProps, F>), error, out) }
        })
    }

    pub fn slots<F: FnMut(&GufoApiSlot)>(&self, mut visitor: F) -> Result<bool, Raised> {
        let Some(call) = self.table.slots else { return Ok(false) };
        ask(&mut visitor, |error, out| {
            // SAFETY: the sinks match `out`.
            unsafe { call(self.table.context, Some(value_visitor::<GufoApiSlot, F>), error, out) }
        })
    }

    pub fn embeddings(&self) -> Option<Model<'_>> {
        // SAFETY: `new` requires a valid table.
        unsafe { Model::new(&self.table.embeddings) }
    }

    pub fn rerank(&self) -> Option<Model<'_>> {
        // SAFETY: as above.
        unsafe { Model::new(&self.table.rerank) }
    }

    pub fn decisions(&self) -> Option<Decider<'_>> {
        // SAFETY: as above.
        unsafe { Decider::new(&self.table.decisions) }
    }

    fn image_service(&self) -> Option<&GufoImageService> {
        // SAFETY: as above.
        unsafe { self.table.images.as_ref() }
    }

    pub fn images(&self) -> Option<Painter<'_>> {
        self.image_service().map(Painter::new)
    }

    pub fn media(&self) -> Option<&GufoMediaService> {
        // SAFETY: as above.
        unsafe { self.table.media.as_ref() }
    }

    pub fn video(&self) -> Option<&GufoVideoJobs> {
        // SAFETY: as above.
        unsafe { self.table.video.as_ref() }
    }

    pub fn text(&self) -> Option<TextModel<'_>> {
        // SAFETY: as above.
        unsafe { TextModel::new(&self.table.text) }
    }

    pub fn transcriber(&self) -> Option<Transcriber<'_>> {
        let GufoApiTranscriptionRunner { service, runner } = &self.table.transcription;
        // SAFETY: as above.
        unsafe { Transcriber::new(service.as_ref()?, runner) }
    }

    pub fn speech(&self) -> Option<Speaker<'_>> {
        // SAFETY: as above.
        unsafe { Speaker::new(self.table.speech.service.as_ref()?, &self.table.speech.runner) }
    }

    /// The event log of the prompt cache, with `--cache-events`.
    pub fn cache_log(&self) -> Option<Log<'_>> {
        // SAFETY: as above.
        unsafe { Log::new(&self.table.cache_events) }
    }

    /// The service behind the realtime socket, with its models.
    pub fn realtime(&self) -> Option<Realtime<'_>> {
        let models = &self.table.sockets;
        (!models.context.is_null()).then_some(())?;
        // SAFETY: as above.
        let service = unsafe { self.table.transcription.service.as_ref()? };
        Some(Realtime { service, models })
    }

    /// Whether the speech model holds the conversations of the voice page.
    pub fn has_voice_page(&self) -> bool {
        self.table.voice_page
    }

    pub fn embedding_defaults(&self) -> GufoEmbeddingOptions {
        self.table.embedding_defaults
    }

    /// Runs `route` on a model that is ready, or answers why it does not.
    /// The request that finds the device lost runs the shutdown hook.
    pub fn with_model(
        &self,
        model: Option<Model<'_>>,
        (not_ready, code): (&str, &'static str),
        route: impl FnOnce(Model<'_>) -> Result<Answer, Raised>,
    ) -> Result<Answer, Raised> {
        if self.device_lost() {
            return Ok(Answer::device_lost(self.device_lost_message()));
        }
        let Some(model) = model.filter(|model| model.service.ready().is_ok()) else {
            return Ok(Answer::error(503, not_ready.as_bytes(), "server_error", code));
        };
        let answer = route(model)?;
        if self.device_lost() {
            return Ok(Answer::device_lost(self.device_lost_message()));
        }
        Ok(answer)
    }

    pub fn log_enabled(&self, level: u32) -> bool {
        // SAFETY: see `device_lost`.
        self.table.log_enabled.is_some_and(|call| unsafe { call(self.table.context, level) } != 0)
    }

    pub fn log(&self, level: u32, component: &str, message: &[u8]) {
        if let Some(call) = self.table.log {
            // SAFETY: both views are valid for the call.
            unsafe { call(self.table.context, level, view(component.as_bytes()), view(message)) };
        }
    }

    pub fn trace_enabled(&self) -> bool {
        // SAFETY: `new` requires the context valid.
        self.table.trace_enabled.is_some_and(|call| unsafe { call(self.table.context) } != 0)
    }

    pub fn trace_request(&self, id: &str, method: &str, path: &str, body: &[u8]) {
        if let Some(call) = self.table.trace_request {
            let [id, method, path] = [id, method, path].map(|text| view(text.as_bytes()));
            // SAFETY: every view is valid for the call.
            unsafe { call(self.table.context, id, method, path, view(body)) };
        }
    }

    pub fn trace_response(&self, id: &str, status: u16, outcome: &str, stream: bool, body: &[u8]) {
        if let Some(call) = self.table.trace_response {
            let (id, outcome) = (view(id.as_bytes()), view(outcome.as_bytes()));
            // SAFETY: as for `trace_request`.
            unsafe { call(self.table.context, id, i32::from(status), outcome, stream, view(body)) };
        }
    }

    pub fn log_request(&self, request: &GufoApiRequestLog) {
        if let Some(call) = self.table.log_request {
            // SAFETY: `request` and its views are valid for the call.
            unsafe { call(self.table.context, request) };
        }
    }
}
