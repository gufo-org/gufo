//! The speech recognition model of `gufo transcribe`, over the host's
//! callbacks (`GufoCliTranscribeHost`).

use gufo_program_model::{
    GufoCliBytes, GufoCliOut, GufoCliTranscribeHost, GufoCliTranscribeModel,
    GufoCliTranscribeOptions, GufoCliTranscribeProvider, GufoCliTranscript,
};
use std::ffi::c_void;

use crate::host::abi::flush;
use crate::host::out::Given;
use crate::transcribe::run::{Engine, Loaded, Options, Provider, Timings, Transcript};

/// Selects a provider by the bytes, which it is given.
type SelectFn =
    unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut GufoCliTranscribeProvider) -> bool;

/// How a command hears Ctrl-C while a model runs.
#[derive(Clone, Copy)]
pub(crate) struct Interrupt {
    pub catch: unsafe extern "C" fn(bool),
    pub came: unsafe extern "C" fn() -> bool,
}

/// What a live call reports: each new text, then why it failed.
struct Listener<'a> {
    on_text: &'a mut dyn FnMut(&[u8]),
    error: Vec<u8>,
}

impl Listener<'_> {
    /// The C form, which the call uses while `self` is not touched.
    fn out(&mut self) -> GufoCliOut {
        GufoCliOut {
            out: std::ptr::from_mut(self).cast(),
            failed: Some(keep_error),
            text: Some(hear),
        }
    }
}

/// # Safety
/// `out` is the `Listener` the call was lent; the text is readable for the
/// call.
#[allow(unsafe_code)]
unsafe extern "C" fn hear(out: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (listener, text) = unsafe { (&mut *out.cast::<Listener<'_>>(), text.get()) };
    (listener.on_text)(text.unwrap_or_default());
}

/// # Safety
/// As `hear`.
#[allow(unsafe_code)]
unsafe extern "C" fn keep_error(out: *mut c_void, _: i32, message: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (listener, message) = unsafe { (&mut *out.cast::<Listener<'_>>(), message.get()) };
    listener.error = message.unwrap_or_default().to_vec();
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
    interrupt: Interrupt,
    model: *mut c_void,
}

const COMPLETE: &str = "checked by run_command_line";

#[allow(unsafe_code)]
impl<'a> HostEngine<'a> {
    /// # Safety
    /// The table is complete; its functions may be called with `registry`,
    /// which outlives the engine, and those of `interrupt` at any time.
    pub(crate) unsafe fn new(
        table: &'a GufoCliTranscribeHost,
        registry: *mut c_void,
        interrupt: Interrupt,
    ) -> Self {
        Self { table, registry, interrupt, model: std::ptr::null_mut() }
    }

    /// The result of `call`, or the model's own words for its failure.
    fn checked(call: impl FnOnce(GufoCliOut) -> bool) -> Result<Vec<u8>, Vec<u8>> {
        flush();
        let mut given = Given::default();
        let ok = call(given.out());
        if ok { Ok(given.text.unwrap_or_default()) } else { Err(reason(given)) }
    }

    fn listen(
        on_text: &mut dyn FnMut(&[u8]),
        call: impl FnOnce(GufoCliOut) -> bool,
    ) -> Result<(), Vec<u8>> {
        flush();
        let mut listener = Listener { on_text, error: Vec::new() };
        let ok = call(listener.out());
        if ok { Ok(()) } else { Err(listener.error) }
    }

    fn select(&mut self, select: SelectFn, by: &[u8]) -> Option<Provider> {
        flush();
        let mut selected = GufoCliTranscribeProvider::default();
        // SAFETY: as `new` requires; the arguments outlive the call.
        let found = unsafe { select(self.model, GufoCliBytes::new(by), &raw mut selected) };
        found.then_some(Provider { opens: selected.opens, takes_mmproj: selected.takes_mmproj })
    }
}

fn reason(given: Given) -> Vec<u8> {
    given.failure.map(|(_, message)| message).unwrap_or_default()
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
        flush();
        let mut given = Given::default();
        // SAFETY: as `new` requires; the arguments outlive the call.
        self.model = unsafe { create(self.registry, options.as_ptr(), options.len(), given.out()) };
        if self.model.is_null() { Err(reason(given)) } else { Ok(()) }
    }

    fn probe(&mut self, model: &[u8]) -> Option<Provider> {
        self.select(self.table.probe.expect(COMPLETE), model)
    }

    fn find(&mut self, id: &[u8]) -> Option<Provider> {
        self.select(self.table.find.expect(COMPLETE), id)
    }

    fn load(&mut self, model: &[u8], mmproj: &[u8], capacity: u64) -> Result<Loaded, Vec<u8>> {
        let load = self.table.load.expect(COMPLETE);
        let (model, mmproj) = (GufoCliBytes::new(model), GufoCliBytes::new(mmproj));
        let mut loaded = GufoCliTranscribeModel::default();
        // SAFETY: as in `create`.
        Self::checked(|out| unsafe {
            load(self.model, model, mmproj, capacity, &raw mut loaded, out)
        })?;
        Ok(Loaded {
            default_new_tokens: loaded.default_new_tokens,
            supports_live: loaded.supports_live,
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
        Self::checked(|out| unsafe { run(self.model, file, &raw const options, &raw mut t, out) })?;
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
        Self::checked(|out| unsafe { facts(self.model, out) })
    }

    fn live_audio(&mut self, file: &[u8]) -> Result<(usize, u32), Vec<u8>> {
        let live_audio = self.table.live_audio.expect(COMPLETE);
        let (mut samples, mut rate) = (0, 0);
        let file = GufoCliBytes::new(file);
        // SAFETY: as in `create`.
        Self::checked(|out| unsafe {
            live_audio(self.model, file, &raw mut samples, &raw mut rate, out)
        })?;
        Ok((samples, rate))
    }

    fn live_open(&mut self, options: &Options) -> Result<(), Vec<u8>> {
        let live_open = self.table.live_open.expect(COMPLETE);
        let options = options.ffi();
        // SAFETY: as in `create`.
        Self::checked(|out| unsafe { live_open(self.model, &raw const options, out) })?;
        Ok(())
    }

    fn live_push(
        &mut self,
        begin: usize,
        count: usize,
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<(), Vec<u8>> {
        let push = self.table.live_push.expect(COMPLETE);
        // SAFETY: as in `create`.
        Self::listen(on_text, |out| unsafe { push(self.model, begin, count, out) })
    }

    fn live_finish(&mut self, on_text: &mut dyn FnMut(&[u8])) -> Result<(), Vec<u8>> {
        let finish = self.table.live_finish.expect(COMPLETE);
        // SAFETY: as in `create`.
        Self::listen(on_text, |out| unsafe { finish(self.model, out) })
    }

    fn live_text(&mut self) -> Vec<u8> {
        let live_text = self.table.live_text.expect(COMPLETE);
        // SAFETY: as in `create`; the text is copied before the next call.
        unsafe { live_text(self.model).get() }.unwrap_or_default().to_vec()
    }

    fn catch_interrupt(&self, on: bool) {
        // SAFETY: as `new` requires.
        unsafe { (self.interrupt.catch)(on) }
    }

    fn interrupted(&self) -> bool {
        // SAFETY: as `new` requires.
        unsafe { (self.interrupt.came)() }
    }

    fn native(&self, path: &[u8]) -> Vec<u8> {
        let native = self.table.native.expect(COMPLETE);
        flush();
        let mut given = Given::default();
        // SAFETY: as `new` requires; the arguments outlive the call.
        unsafe { native(GufoCliBytes::new(path), given.out()) };
        given.text.unwrap_or_default()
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
        out: GufoCliOut,
    ) -> *mut c_void {
        if count == 0 {
            return Box::into_raw(Box::<Model>::default()).cast();
        }
        // SAFETY: the options are lent for the call.
        let options = unsafe { gufo_ffi::input(options, count) }.unwrap();
        assert!(registry.is_null());
        // SAFETY: the sink of this call.
        unsafe { out.failed.unwrap()(out.out, 2, options[0]) };
        std::ptr::null_mut()
    }
    /// Claims the model "m", without a projector.
    unsafe extern "C" fn probe(
        _: *mut c_void,
        model: GufoCliBytes,
        selected: *mut GufoCliTranscribeProvider,
    ) -> bool {
        // SAFETY: the name and the result are lent for the call.
        unsafe {
            (*selected).opens = true;
            model.get() == Some(b"m")
        }
    }
    /// Knows the provider "id", which takes a projector and does not open.
    unsafe extern "C" fn find(
        _: *mut c_void,
        id: GufoCliBytes,
        selected: *mut GufoCliTranscribeProvider,
    ) -> bool {
        // SAFETY: the ID and the result are lent for the call.
        unsafe {
            (*selected).takes_mmproj = true;
            id.get() == Some(b"id")
        }
    }
    unsafe extern "C" fn load(
        _: *mut c_void,
        model: GufoCliBytes,
        _: GufoCliBytes,
        capacity: u64,
        loaded: *mut GufoCliTranscribeModel,
        out: GufoCliOut,
    ) -> bool {
        if capacity == 0 {
            // SAFETY: the sink of this call.
            unsafe { out.failed.unwrap()(out.out, 1, model) };
            return false;
        }
        // SAFETY: the caller lends `loaded`.
        unsafe {
            *loaded = GufoCliTranscribeModel { default_new_tokens: 3, supports_live: true };
        }
        true
    }
    unsafe extern "C" fn run(
        model: *mut c_void,
        file: GufoCliBytes,
        options: *const GufoCliTranscribeOptions,
        transcript: *mut GufoCliTranscript,
        out: GufoCliOut,
    ) -> bool {
        // SAFETY: `create` returned the model; the rest is lent for the call.
        let (model, options, transcript) =
            unsafe { (&mut *model.cast::<Model>(), &*options, &mut *transcript) };
        *model += 1;
        (transcript.backend, transcript.language) = (file, options.language);
        (transcript.text, transcript.chunks) = (options.context, *model);
        (transcript.sample_rate, transcript.total_ms) = (5, 6.0);
        if options.maximum_new_tokens == 0 {
            // SAFETY: the sink of this call.
            unsafe { out.failed.unwrap()(out.out, 1, GufoCliBytes::new(b"no tokens")) };
        }
        options.maximum_new_tokens != 0
    }
    unsafe extern "C" fn facts(_: *mut c_void, out: GufoCliOut) -> bool {
        // SAFETY: the sink of this call.
        unsafe { out.text.unwrap()(out.out, GufoCliBytes::new(b"{}")) };
        true
    }
    unsafe extern "C" fn live_audio(
        _: *mut c_void,
        file: GufoCliBytes,
        samples: *mut usize,
        rate: *mut u32,
        _: GufoCliOut,
    ) -> bool {
        // SAFETY: the file and the results are lent for the call.
        unsafe { (*samples, *rate) = (file.get().unwrap().len(), 8000) };
        true
    }
    unsafe extern "C" fn live_open(
        _: *mut c_void,
        _: *const GufoCliTranscribeOptions,
        out: GufoCliOut,
    ) -> bool {
        // SAFETY: the sink of this call.
        unsafe { out.failed.unwrap()(out.out, 1, GufoCliBytes::new(b"no stream")) };
        false
    }
    unsafe extern "C" fn live_push(
        _: *mut c_void,
        begin: usize,
        count: usize,
        out: GufoCliOut,
    ) -> bool {
        assert_eq!((begin, count), (2, 3));
        // SAFETY: the sink of this call.
        unsafe {
            out.text.unwrap()(out.out, GufoCliBytes::new(b"one"));
            out.text.unwrap()(out.out, GufoCliBytes::new(b"two"));
            out.failed.unwrap()(out.out, 1, GufoCliBytes::new(b"push failed"));
        }
        false
    }
    unsafe extern "C" fn live_finish(_: *mut c_void, out: GufoCliOut) -> bool {
        // SAFETY: the sink of this call.
        unsafe { out.text.unwrap()(out.out, GufoCliBytes::new(b"end")) };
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
    unsafe extern "C" fn native(path: GufoCliBytes, out: GufoCliOut) {
        // SAFETY: the sink of this call.
        unsafe { out.text.unwrap()(out.out, path) };
    }

    pub(crate) static TABLE: GufoCliTranscribeHost = GufoCliTranscribeHost {
        create: Some(create),
        probe: Some(probe),
        find: Some(find),
        load: Some(load),
        run: Some(run),
        facts: Some(facts),
        live_audio: Some(live_audio),
        live_open: Some(live_open),
        live_push: Some(live_push),
        live_finish: Some(live_finish),
        live_text: Some(live_text),
        free: Some(free),
        native: Some(native),
    };

    #[test]
    fn every_call_reaches_the_table() {
        assert!(TABLE.complete());
        assert!(!GufoCliTranscribeHost { native: None, ..TABLE }.complete());
        let interrupt = Interrupt { catch: catch_interrupt, came: interrupted };
        // SAFETY: the table is complete and takes a null registry.
        let mut engine = unsafe { HostEngine::new(&TABLE, std::ptr::null_mut(), interrupt) };
        assert_eq!(engine.create(&[b"--x".to_vec()]), Err(b"--x".to_vec()));
        assert_eq!(engine.create(&[]), Ok(()));
        let claimed = Provider { opens: true, takes_mmproj: false };
        assert_eq!((engine.probe(b"m"), engine.probe(b"id")), (Some(claimed), None));
        let known = Provider { opens: false, takes_mmproj: true };
        assert_eq!((engine.find(b"id"), engine.find(b"m")), (Some(known), None));
        assert_eq!(engine.load(b"m", b"", 0), Err(b"m".to_vec()));
        let loaded = Loaded { default_new_tokens: 3, supports_live: true };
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
