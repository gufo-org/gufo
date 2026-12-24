//! The speech recognition model of `gufo transcribe`, over the host's
//! callbacks (`GufoCliTranscribeHost`).

use std::ffi::c_void;

use crate::abi::{GufoCliBytes, flush};
use crate::transcription::{Engine, Failure, Loaded, Options, Timings, Transcript};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoCliTranscribeModel {
    pub default_new_tokens: u64,
    pub supports_live: bool,
    pub load_ms: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTranscribeOptions {
    pub language: GufoCliBytes,
    pub context: GufoCliBytes,
    pub maximum_new_tokens: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTranscript {
    pub backend: GufoCliBytes,
    pub language: GufoCliBytes,
    pub text: GufoCliBytes,
    pub audio_samples: usize,
    pub sample_rate: u32,
    pub mel_frames: usize,
    pub audio_tokens: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub chunks: usize,
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    pub text_decoder_ms: f64,
    pub total_ms: f64,
}

pub type GufoCliTranscribeTextFn =
    Option<unsafe extern "C" fn(context: *mut c_void, text: GufoCliBytes)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTranscribeHost {
    pub create: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const GufoCliBytes,
            usize,
            *mut c_void,
            GufoCliTranscribeTextFn,
        ) -> *mut c_void,
    >,
    pub load: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            GufoCliBytes,
            u64,
            *mut GufoCliTranscribeModel,
            *mut c_void,
            GufoCliTranscribeTextFn,
        ) -> i32,
    >,
    pub run: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *const GufoCliTranscribeOptions,
            *mut GufoCliTranscript,
            *mut c_void,
            GufoCliTranscribeTextFn,
        ) -> bool,
    >,
    pub facts:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, GufoCliTranscribeTextFn) -> bool>,
    pub live_audio: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *mut usize,
            *mut u32,
            *mut c_void,
            GufoCliTranscribeTextFn,
        ) -> bool,
    >,
    pub live_open: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const GufoCliTranscribeOptions,
            *mut c_void,
            GufoCliTranscribeTextFn,
        ) -> bool,
    >,
    pub live_push: Option<
        unsafe extern "C" fn(
            *mut c_void,
            usize,
            usize,
            *mut c_void,
            GufoCliTranscribeTextFn,
            GufoCliTranscribeTextFn,
        ) -> bool,
    >,
    pub live_finish: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            GufoCliTranscribeTextFn,
            GufoCliTranscribeTextFn,
        ) -> bool,
    >,
    pub live_text: Option<unsafe extern "C" fn(*mut c_void) -> GufoCliBytes>,
    pub free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub catch_interrupt: Option<unsafe extern "C" fn(bool)>,
    pub interrupted: Option<unsafe extern "C" fn() -> bool>,
    pub native: Option<unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliTranscribeTextFn)>,
}

impl GufoCliTranscribeHost {
    pub(crate) fn complete(&self) -> bool {
        self.create.is_some()
            && self.load.is_some()
            && self.run.is_some()
            && self.facts.is_some()
            && self.live_audio.is_some()
            && self.live_open.is_some()
            && self.live_push.is_some()
            && self.live_finish.is_some()
            && self.live_text.is_some()
            && self.free.is_some()
            && self.catch_interrupt.is_some()
            && self.interrupted.is_some()
            && self.native.is_some()
    }
}

/// # Safety
/// `context` is the `Vec<u8>` the call lends; the text is readable for the
/// call.
#[allow(unsafe_code)]
unsafe extern "C" fn keep(context: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (kept, text) = unsafe { (&mut *context.cast::<Vec<u8>>(), text.get()) };
    *kept = text.unwrap_or_default().to_vec();
}

/// What a live call reports: its new text, then why it failed.
struct Listener<'a> {
    on_text: &'a mut dyn FnMut(&[u8]),
    error: Vec<u8>,
}

/// # Safety
/// `context` is the `Listener` the call lends; the text is readable for the
/// call.
#[allow(unsafe_code)]
unsafe extern "C" fn hear(context: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (listener, text) = unsafe { (&mut *context.cast::<Listener<'_>>(), text.get()) };
    (listener.on_text)(text.unwrap_or_default());
}

/// # Safety
/// As `hear`.
#[allow(unsafe_code)]
unsafe extern "C" fn keep_error(context: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (listener, text) = unsafe { (&mut *context.cast::<Listener<'_>>(), text.get()) };
    listener.error = text.unwrap_or_default().to_vec();
}

impl Options {
    /// The C form, valid while `self` is.
    fn ffi(&self) -> GufoCliTranscribeOptions {
        GufoCliTranscribeOptions {
            language: GufoCliBytes::new(&self.language),
            context: GufoCliBytes::new(&self.context),
            maximum_new_tokens: self.maximum_new_tokens,
        }
    }
}

/// The model over a complete table; owns what `create` returned.
pub(crate) struct HostEngine<'a> {
    table: &'a GufoCliTranscribeHost,
    registry: *mut c_void,
    model: *mut c_void,
}

const COMPLETE: &str = "checked by run_command_line";

#[allow(unsafe_code)]
impl<'a> HostEngine<'a> {
    /// # Safety
    /// The table is complete; its functions may be called with `registry`,
    /// which outlives the engine.
    pub(crate) unsafe fn new(table: &'a GufoCliTranscribeHost, registry: *mut c_void) -> Self {
        Self { table, registry, model: std::ptr::null_mut() }
    }

    /// The text `call` keeps, and its result.
    fn kept<T>(call: impl FnOnce(*mut c_void, GufoCliTranscribeTextFn) -> T) -> (T, Vec<u8>) {
        flush();
        let mut text = Vec::new();
        let result = call((&raw mut text).cast(), Some(keep));
        (result, text)
    }

    fn listen(
        on_text: &mut dyn FnMut(&[u8]),
        call: impl FnOnce(*mut c_void) -> bool,
    ) -> Result<(), Vec<u8>> {
        flush();
        let mut listener = Listener { on_text, error: Vec::new() };
        if call((&raw mut listener).cast()) { Ok(()) } else { Err(listener.error) }
    }
}

#[allow(unsafe_code)]
impl Drop for HostEngine<'_> {
    fn drop(&mut self) {
        if !self.model.is_null() {
            flush();
            let free = self.table.free.expect(COMPLETE);
            // SAFETY: `create` returned the model, which is freed once.
            unsafe { free(self.model) }
        }
    }
}

#[allow(unsafe_code)]
impl Engine for HostEngine<'_> {
    fn create(&mut self, provider_options: &[Vec<u8>]) -> Result<(), Vec<u8>> {
        let create = self.table.create.expect(COMPLETE);
        let options: Vec<GufoCliBytes> =
            provider_options.iter().map(|option| GufoCliBytes::new(option)).collect();
        // SAFETY: as `new` requires; the arguments outlive the call.
        let (model, error) = Self::kept(|context, keep| unsafe {
            create(self.registry, options.as_ptr(), options.len(), context, keep)
        });
        self.model = model;
        if model.is_null() { Err(error) } else { Ok(()) }
    }

    fn load(&mut self, model: &[u8], mmproj: &[u8], capacity: u64) -> Result<Loaded, Failure> {
        let load = self.table.load.expect(COMPLETE);
        let (model, mmproj) = (GufoCliBytes::new(model), GufoCliBytes::new(mmproj));
        let mut loaded = GufoCliTranscribeModel::default();
        // SAFETY: as in `create`.
        let (code, error) = Self::kept(|context, keep| unsafe {
            load(self.model, model, mmproj, capacity, &raw mut loaded, context, keep)
        });
        if code != 0 {
            return Err((code, error));
        }
        Ok(Loaded {
            default_new_tokens: loaded.default_new_tokens,
            supports_live: loaded.supports_live,
            load_ms: loaded.load_ms,
        })
    }

    fn run(&mut self, file: &[u8], options: &Options) -> Result<Transcript, Vec<u8>> {
        let run = self.table.run.expect(COMPLETE);
        let mut t = GufoCliTranscript {
            backend: GufoCliBytes::EMPTY,
            language: GufoCliBytes::EMPTY,
            text: GufoCliBytes::EMPTY,
            audio_samples: 0,
            sample_rate: 0,
            mel_frames: 0,
            audio_tokens: 0,
            prompt_tokens: 0,
            generated_tokens: 0,
            chunks: 0,
            decode_audio_ms: 0.0,
            feature_extraction_ms: 0.0,
            audio_encoder_ms: 0.0,
            text_decoder_ms: 0.0,
            total_ms: 0.0,
        };
        let (file, options) = (GufoCliBytes::new(file), options.ffi());
        // SAFETY: as in `create`.
        let (ok, error) = Self::kept(|context, keep| unsafe {
            run(self.model, file, &raw const options, &raw mut t, context, keep)
        });
        if !ok {
            return Err(error);
        }
        // SAFETY: the texts stay readable until the model runs again.
        let owned = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default().to_vec();
        Ok(Transcript {
            backend: owned(t.backend),
            language: owned(t.language),
            text: owned(t.text),
            audio_samples: t.audio_samples,
            sample_rate: t.sample_rate,
            mel_frames: t.mel_frames,
            audio_tokens: t.audio_tokens,
            prompt_tokens: t.prompt_tokens,
            generated_tokens: t.generated_tokens,
            chunks: t.chunks,
            timings: Timings {
                decode_audio_ms: t.decode_audio_ms,
                feature_extraction_ms: t.feature_extraction_ms,
                audio_encoder_ms: t.audio_encoder_ms,
                text_decoder_ms: t.text_decoder_ms,
                total_ms: t.total_ms,
            },
        })
    }

    fn facts(&mut self) -> Result<Vec<u8>, Vec<u8>> {
        let facts = self.table.facts.expect(COMPLETE);
        // SAFETY: as in `create`.
        let (ok, text) = Self::kept(|context, keep| unsafe { facts(self.model, context, keep) });
        if ok { Ok(text) } else { Err(text) }
    }

    fn live_audio(&mut self, file: &[u8]) -> Result<(usize, u32), Vec<u8>> {
        let live_audio = self.table.live_audio.expect(COMPLETE);
        let (mut samples, mut rate) = (0, 0);
        let file = GufoCliBytes::new(file);
        // SAFETY: as in `create`.
        let (ok, error) = Self::kept(|context, keep| unsafe {
            live_audio(self.model, file, &raw mut samples, &raw mut rate, context, keep)
        });
        if ok { Ok((samples, rate)) } else { Err(error) }
    }

    fn live_open(&mut self, options: &Options) -> Result<(), Vec<u8>> {
        let live_open = self.table.live_open.expect(COMPLETE);
        let options = options.ffi();
        // SAFETY: as in `create`.
        let (ok, error) = Self::kept(|context, keep| unsafe {
            live_open(self.model, &raw const options, context, keep)
        });
        if ok { Ok(()) } else { Err(error) }
    }

    fn live_push(
        &mut self,
        begin: usize,
        count: usize,
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<(), Vec<u8>> {
        let push = self.table.live_push.expect(COMPLETE);
        // SAFETY: as in `create`.
        Self::listen(on_text, |context| unsafe {
            push(self.model, begin, count, context, Some(hear), Some(keep_error))
        })
    }

    fn live_finish(&mut self, on_text: &mut dyn FnMut(&[u8])) -> Result<(), Vec<u8>> {
        let finish = self.table.live_finish.expect(COMPLETE);
        // SAFETY: as in `create`.
        Self::listen(on_text, |context| unsafe {
            finish(self.model, context, Some(hear), Some(keep_error))
        })
    }

    fn live_text(&mut self) -> Vec<u8> {
        let live_text = self.table.live_text.expect(COMPLETE);
        // SAFETY: as in `create`; the text is copied before the next call.
        unsafe { live_text(self.model).get() }.unwrap_or_default().to_vec()
    }

    fn catch_interrupt(&self, on: bool) {
        let catch = self.table.catch_interrupt.expect(COMPLETE);
        // SAFETY: as `new` requires.
        unsafe { catch(on) }
    }

    fn interrupted(&self) -> bool {
        let interrupted = self.table.interrupted.expect(COMPLETE);
        // SAFETY: as `new` requires.
        unsafe { interrupted() }
    }

    fn native(&self, path: &[u8]) -> Vec<u8> {
        let native = self.table.native.expect(COMPLETE);
        let path = GufoCliBytes::new(path);
        // SAFETY: as `new` requires; the arguments outlive the call.
        Self::kept(|context, keep| unsafe { native(path, context, keep) }).1
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) mod tests {
    use super::*;

    /// The model of `TABLE`: how often it was called.
    type Model = usize;

    unsafe extern "C" fn create(
        registry: *mut c_void,
        options: *const GufoCliBytes,
        count: usize,
        context: *mut c_void,
        result: GufoCliTranscribeTextFn,
    ) -> *mut c_void {
        if count == 0 {
            return Box::into_raw(Box::<Model>::default()).cast();
        }
        // SAFETY: the options are lent for the call.
        let options = unsafe { gufo_ffi::input(options, count) }.unwrap();
        assert!(registry.is_null());
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, options[0]) };
        std::ptr::null_mut()
    }
    unsafe extern "C" fn load(
        _: *mut c_void,
        model: GufoCliBytes,
        _: GufoCliBytes,
        capacity: u64,
        loaded: *mut GufoCliTranscribeModel,
        context: *mut c_void,
        result: GufoCliTranscribeTextFn,
    ) -> i32 {
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, model) };
        if capacity == 0 {
            return 2;
        }
        // SAFETY: the caller lends `loaded`.
        unsafe {
            *loaded =
                GufoCliTranscribeModel { default_new_tokens: 3, supports_live: true, load_ms: 4.0 };
        }
        0
    }
    unsafe extern "C" fn run(
        model: *mut c_void,
        file: GufoCliBytes,
        options: *const GufoCliTranscribeOptions,
        transcript: *mut GufoCliTranscript,
        context: *mut c_void,
        result: GufoCliTranscribeTextFn,
    ) -> bool {
        // SAFETY: `create` returned the model; the rest is lent for the call.
        let (model, options, transcript) =
            unsafe { (&mut *model.cast::<Model>(), &*options, &mut *transcript) };
        *model += 1;
        (transcript.backend, transcript.language) = (file, options.language);
        (transcript.text, transcript.chunks) = (options.context, *model);
        (transcript.sample_rate, transcript.total_ms) = (5, 6.0);
        if options.maximum_new_tokens == 0 {
            // SAFETY: the callback and context of this call.
            unsafe { result.unwrap()(context, GufoCliBytes::new(b"no tokens")) };
        }
        options.maximum_new_tokens != 0
    }
    unsafe extern "C" fn facts(
        _: *mut c_void,
        context: *mut c_void,
        result: GufoCliTranscribeTextFn,
    ) -> bool {
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, GufoCliBytes::new(b"{}")) };
        true
    }
    unsafe extern "C" fn live_audio(
        _: *mut c_void,
        file: GufoCliBytes,
        samples: *mut usize,
        rate: *mut u32,
        _: *mut c_void,
        _: GufoCliTranscribeTextFn,
    ) -> bool {
        // SAFETY: the file and the results are lent for the call.
        unsafe { (*samples, *rate) = (file.get().unwrap().len(), 8000) };
        true
    }
    unsafe extern "C" fn live_open(
        _: *mut c_void,
        _: *const GufoCliTranscribeOptions,
        context: *mut c_void,
        result: GufoCliTranscribeTextFn,
    ) -> bool {
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, GufoCliBytes::new(b"no stream")) };
        false
    }
    unsafe extern "C" fn live_push(
        _: *mut c_void,
        begin: usize,
        count: usize,
        context: *mut c_void,
        on_text: GufoCliTranscribeTextFn,
        result: GufoCliTranscribeTextFn,
    ) -> bool {
        assert_eq!((begin, count), (2, 3));
        // SAFETY: the callbacks and context of this call.
        unsafe {
            on_text.unwrap()(context, GufoCliBytes::new(b"one"));
            on_text.unwrap()(context, GufoCliBytes::new(b"two"));
            result.unwrap()(context, GufoCliBytes::new(b"push failed"));
        }
        false
    }
    unsafe extern "C" fn live_finish(
        _: *mut c_void,
        context: *mut c_void,
        on_text: GufoCliTranscribeTextFn,
        _: GufoCliTranscribeTextFn,
    ) -> bool {
        // SAFETY: the callback and context of this call.
        unsafe { on_text.unwrap()(context, GufoCliBytes::new(b"end")) };
        true
    }
    unsafe extern "C" fn live_text(_: *mut c_void) -> GufoCliBytes {
        GufoCliBytes::new(b"onetwoend")
    }
    unsafe extern "C" fn free(model: *mut c_void) {
        // SAFETY: `create` made the model, which is freed once.
        drop(unsafe { Box::from_raw(model.cast::<Model>()) });
    }
    unsafe extern "C" fn catch_interrupt(_: bool) {}
    unsafe extern "C" fn interrupted() -> bool {
        true
    }
    unsafe extern "C" fn native(
        path: GufoCliBytes,
        context: *mut c_void,
        result: GufoCliTranscribeTextFn,
    ) {
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, path) };
    }

    pub(crate) static TABLE: GufoCliTranscribeHost = GufoCliTranscribeHost {
        create: Some(create),
        load: Some(load),
        run: Some(run),
        facts: Some(facts),
        live_audio: Some(live_audio),
        live_open: Some(live_open),
        live_push: Some(live_push),
        live_finish: Some(live_finish),
        live_text: Some(live_text),
        free: Some(free),
        catch_interrupt: Some(catch_interrupt),
        interrupted: Some(interrupted),
        native: Some(native),
    };

    #[test]
    fn every_call_reaches_the_table() {
        assert!(TABLE.complete());
        assert!(!GufoCliTranscribeHost { native: None, ..TABLE }.complete());
        // SAFETY: the table is complete and takes a null registry.
        let mut engine = unsafe { HostEngine::new(&TABLE, std::ptr::null_mut()) };
        assert_eq!(engine.create(&[b"--x".to_vec()]), Err(b"--x".to_vec()));
        assert_eq!(engine.create(&[]), Ok(()));
        assert_eq!(engine.load(b"m", b"", 0), Err((2, b"m".to_vec())));
        let loaded = Loaded { default_new_tokens: 3, supports_live: true, load_ms: 4.0 };
        assert_eq!(engine.load(b"m", b"", 1), Ok(loaded));

        let mut options =
            Options { language: b"l".to_vec(), context: b"c".to_vec(), maximum_new_tokens: 0 };
        assert_eq!(engine.run(b"file", &options), Err(b"no tokens".to_vec()));
        options.maximum_new_tokens = 1;
        let expected = Transcript {
            backend: b"file".to_vec(),
            language: b"l".to_vec(),
            text: b"c".to_vec(),
            sample_rate: 5,
            chunks: 2,
            timings: Timings { total_ms: 6.0, ..Timings::default() },
            ..Transcript::default()
        };
        assert_eq!(engine.run(b"file", &options), Ok(expected));
        assert_eq!(engine.facts(), Ok(b"{}".to_vec()));

        assert_eq!(engine.live_audio(b"file"), Ok((4, 8000)));
        assert_eq!(engine.live_open(&options), Err(b"no stream".to_vec()));
        let mut heard = Vec::new();
        let pushed = engine.live_push(2, 3, &mut |text| heard.push(text.to_vec()));
        assert_eq!(pushed, Err(b"push failed".to_vec()));
        assert_eq!(engine.live_finish(&mut |text| heard.push(text.to_vec())), Ok(()));
        assert_eq!(heard, [b"one", b"two", b"end"]);
        assert_eq!(engine.live_text(), b"onetwoend");
        assert!(engine.interrupted());
        assert_eq!(engine.native(b"p"), b"p");
    }
}
