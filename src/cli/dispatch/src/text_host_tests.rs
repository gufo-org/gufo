use super::*;

/// The path of the model, and what its driver answers.
struct Toy {
    path: Vec<u8>,
    code: i32,
    /// What the workload points to.
    _lengths: Vec<usize>,
    text: Vec<u8>,
}

/// # Safety
/// `create_text` or `create_bench` made the model.
unsafe fn toy<'a>(model: *mut c_void) -> &'a mut Toy {
    // SAFETY: as the caller guarantees.
    unsafe { &mut *model.cast::<Toy>() }
}

/// # Safety
/// The text is readable.
unsafe fn bytes(text: GufoCliBytes) -> Vec<u8> {
    // SAFETY: as the caller guarantees.
    unsafe { text.get() }.unwrap().to_vec()
}

/// # Safety
/// `result` may be called with `context`.
unsafe fn give(context: *mut c_void, result: GufoCliTextResultFn, text: &[u8]) {
    // SAFETY: as the caller guarantees.
    unsafe { result.unwrap()(context, GufoCliBytes::new(text)) }
}

fn boxed(toy: Toy) -> *mut c_void {
    Box::into_raw(Box::new(toy)).cast()
}

unsafe extern "C" fn create_text(
    _: *mut c_void,
    command: GufoCliBytes,
    request: *const GufoCliTextRequest,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> *mut c_void {
    // SAFETY: the arguments are lent for the call.
    let (request, command) = unsafe { (&*request, bytes(command)) };
    if request.verbose {
        // SAFETY: the callback and context of this call.
        unsafe { give(context, result, &command) };
        return std::ptr::null_mut();
    }
    // SAFETY: as above.
    let path = unsafe { bytes(request.model) };
    boxed(Toy { path, code: 0, _lengths: Vec::new(), text: Vec::new() })
}

unsafe extern "C" fn create_bench(
    _: *mut c_void,
    request: *const GufoCliBenchRequest,
    workload: *mut GufoCliTextWorkload,
    _: *mut c_void,
    _: GufoCliTextResultFn,
) -> *mut c_void {
    // SAFETY: the arguments are lent for the call.
    let (path, lengths) = unsafe {
        let request = &*request;
        let lengths = std::slice::from_raw_parts(request.n_gen.values, request.n_gen.count);
        (bytes(request.model), lengths)
    };
    let lengths: Vec<usize> = lengths.iter().map(|&n| usize::try_from(n).unwrap()).collect();
    // SAFETY: as above; the list lives as long as the model.
    unsafe {
        *workload = GufoCliTextWorkload {
            prompts: std::ptr::null(),
            prompt_count: 0,
            generations: lengths.as_ptr(),
            generation_count: lengths.len(),
            depths: std::ptr::null(),
            depth_count: 0,
            repetitions: 2,
            prefill_unit: 5,
        };
    }
    let code = i32::try_from(lengths.iter().sum::<usize>()).unwrap();
    boxed(Toy { path, code, _lengths: lengths, text: Vec::new() })
}

unsafe extern "C" fn open(
    model: *mut c_void,
    provider: *mut GufoCliTextProvider,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> bool {
    // SAFETY: the arguments are lent for the call.
    let toy = unsafe { toy(model) };
    if toy.path == b"missing" {
        // SAFETY: the callback and context of this call.
        unsafe { give(context, result, b"no file") };
        return false;
    }
    // SAFETY: as above.
    unsafe {
        *provider = GufoCliTextProvider {
            directory: false,
            known: true,
            id: GufoCliBytes::new(&toy.path),
            has_runner: true,
            has_driver: matches!(&toy.path[..], b"driven" | b"."),
            measures_concurrency: false,
        };
    }
    true
}

unsafe extern "C" fn prepare(
    model: *mut c_void,
    backend: GufoCliBytes,
    _: bool,
    prompt: GufoCliBytes,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> i32 {
    // SAFETY: the arguments are lent for the call.
    let (toy, backend, prompt) = unsafe { (toy(model), bytes(backend), bytes(prompt)) };
    if backend == b"mtp" {
        // SAFETY: the callback and context of this call.
        unsafe { give(context, result, b"no draft") };
        return 2;
    }
    if !prompt.is_empty() {
        toy.code = i32::try_from(prompt.len()).unwrap();
    }
    0
}

unsafe extern "C" fn drive(model: *mut c_void) -> i32 {
    // SAFETY: the model is lent for the call.
    unsafe { toy(model) }.code
}

unsafe extern "C" fn has_engine() -> bool {
    true
}

unsafe extern "C" fn load(
    model: *mut c_void,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> i32 {
    // SAFETY: the model, callback and context of this call.
    unsafe {
        give(context, result, b"toy");
        toy(model).code
    }
}

unsafe extern "C" fn message(
    model: *mut c_void,
    role: i32,
    content: GufoCliBytes,
    thought: GufoCliBytes,
    with_images: bool,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> bool {
    // SAFETY: the arguments are lent for the call.
    unsafe {
        let text = [&bytes(content)[..], b"/", &bytes(thought)].concat();
        toy(model).text = [format!("{role}").as_bytes(), &text].concat();
        if with_images {
            give(context, result, b"no image");
        }
    }
    !with_images
}

/// # Safety
/// The arguments of a table call.
unsafe fn answer(
    model: *mut c_void,
    answer: *mut GufoCliTextAnswer,
    text: &[u8],
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> bool {
    if text == b"fail" {
        // SAFETY: as the caller guarantees.
        unsafe { give(context, result, b"failed") };
        return false;
    }
    // SAFETY: as the caller guarantees.
    unsafe {
        let toy = toy(model);
        toy.text = text.to_vec();
        *answer = GufoCliTextAnswer {
            prompt_tokens: 1,
            cached_prompt_tokens: 14,
            completion_tokens: 2,
            prefill_ms: 3.0,
            decode_ms: 4.0,
            draft_rounds: 5,
            draft_tokens: 6,
            draft_accepted_tokens: 7,
            lookup_tokens: 8,
            lookup_accepted_tokens: 9,
            text: GufoCliBytes::new(&toy.text),
            reasoning_open: GufoCliBytes::new(b"("),
            reasoning_close: GufoCliBytes::new(b")"),
        };
    }
    true
}

unsafe extern "C" fn chat(
    model: *mut c_void,
    streamed: bool,
    out: *mut GufoCliTextAnswer,
    context: *mut c_void,
    on_text: GufoCliTextResultFn,
    result: GufoCliTextResultFn,
) -> bool {
    // SAFETY: the arguments are lent for the call.
    unsafe {
        let text = toy(model).text.clone();
        give(context, on_text, if streamed { b"streamed " } else { b"whole " });
        give(context, on_text, &text);
        answer(model, out, &text, context, result)
    }
}

unsafe extern "C" fn complete(
    model: *mut c_void,
    prompt: GufoCliBytes,
    out: *mut GufoCliTextAnswer,
    context: *mut c_void,
    on_text: GufoCliTextResultFn,
    result: GufoCliTextResultFn,
) -> bool {
    // SAFETY: the arguments are lent for the call.
    unsafe {
        give(context, on_text, b"raw");
        answer(model, out, &bytes(prompt), context, result)
    }
}

unsafe extern "C" fn measure(
    model: *mut c_void,
    prompt: GufoCliBytes,
    tokens: usize,
    reuse: bool,
    capture: bool,
    out: *mut GufoCliTextAnswer,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> bool {
    // SAFETY: the arguments are lent for the call.
    unsafe {
        let done = answer(model, out, &bytes(prompt), context, result);
        (*out).completion_tokens = tokens;
        (*out).cached_prompt_tokens = usize::from(reuse) * 2 + usize::from(capture);
        done
    }
}

unsafe extern "C" fn count_tokens(
    _: *mut c_void,
    text: GufoCliBytes,
    count: *mut usize,
    context: *mut c_void,
    result: GufoCliTextResultFn,
) -> bool {
    // SAFETY: the arguments are lent for the call.
    unsafe {
        let text = bytes(text);
        *count = text.len();
        if text == b"fail" {
            give(context, result, b"no count");
        }
        text != b"fail"
    }
}

unsafe extern "C" fn free(model: *mut c_void) {
    // SAFETY: a `create` made the model, which is freed once.
    drop(unsafe { Box::from_raw(model.cast::<Toy>()) });
}

unsafe extern "C" fn native(text: GufoCliBytes, context: *mut c_void, result: GufoCliTextResultFn) {
    // SAFETY: the callback and context of this call.
    unsafe { result.unwrap()(context, text) };
}

pub(crate) static TABLE: GufoCliTextHost = GufoCliTextHost {
    create_text: Some(create_text),
    create_bench: Some(create_bench),
    open: Some(open),
    prepare: Some(prepare),
    drive: Some(drive),
    has_engine: Some(has_engine),
    load: Some(load),
    message: Some(message),
    chat: Some(chat),
    complete: Some(complete),
    measure: Some(measure),
    count_tokens: Some(count_tokens),
    free: Some(free),
    native: Some(native),
};

fn made(path: &[u8]) -> HostModel<'static> {
    // SAFETY: the table is complete and takes a null registry.
    let mut model = unsafe { HostModel::new(&TABLE, std::ptr::null_mut()) };
    let request = prompt::Request { model: path.to_vec(), ..prompt::Request::default() };
    model.create_text(TextCommand::Chat, &request).unwrap();
    model
}

#[test]
fn a_table_needs_every_function() {
    assert!(TABLE.complete());
    assert!(!GufoCliTextHost { native: None, ..TABLE }.complete());
    assert!(!GufoCliTextHost { create_bench: None, ..TABLE }.complete());
}

#[test]
fn a_model_is_created_opened_and_prepared() {
    // SAFETY: as in `made`.
    let mut model = unsafe { HostModel::new(&TABLE, std::ptr::null_mut()) };
    let refused = prompt::Request { verbose: true, ..prompt::Request::default() };
    assert_eq!(model.create_text(TextCommand::Chat, &refused), Err(b"chat".to_vec()));
    assert_eq!(made(b"missing").open(), Err(b"no file".to_vec()));
    let mut model = made(b"driven");
    let expected = Provider {
        directory: false,
        known: true,
        id: b"driven".to_vec(),
        has_runner: true,
        has_driver: true,
        measures_concurrency: false,
    };
    assert_eq!(model.open(), Ok(expected));
    assert_eq!(model.prepare(b"mtp", true, b""), Err((2, b"no draft".to_vec())));
    assert_eq!(model.prepare(b"", true, b"four"), Ok(()));
    assert_eq!(model.drive(), 4);
    assert_eq!(model.native(b"\xff"), b"\xff");

    // SAFETY: as in `made`.
    let mut model = unsafe { HostModel::new(&TABLE, std::ptr::null_mut()) };
    let request = bench::Request { n_gen: Some(vec![3, 4]), ..bench::Request::default() };
    let workload = Workload {
        prompts: vec![],
        generations: vec![3, 4],
        depths: vec![],
        repetitions: 2,
        prefill_unit: 5,
    };
    assert_eq!(model.create_bench(&request), Ok(workload));
    assert_eq!(model.drive(), 7);
}

#[test]
fn a_loaded_model_answers() {
    let mut model = made(b"run");
    assert!(model.has_engine());
    assert!(matches!(model.load(), Ok(name) if name == b"toy"));
    for (prompt, refused) in [(&b"1"[..], true), (b"22", false)] {
        // The toy ends with the length of its prompt.
        let mut model = made(b"run");
        model.prepare(b"", false, prompt).unwrap();
        match model.load() {
            Err(Loading::Refused(message)) => assert!(refused && message == b"toy"),
            Err(Loading::Failed(message)) => assert!(!refused && message == b"toy"),
            Ok(_) => panic!("loaded"),
        }
    }

    assert_eq!(model.message(Role::User, b"a", b"", true), Err(b"no image".to_vec()));
    assert_eq!(model.message(Role::Assistant, b"b", b"c", false), Ok(()));
    let mut heard: Vec<u8> = Vec::new();
    let answer = model.chat(true, &mut |text| heard.extend(text)).unwrap();
    let expected = Answer {
        prompt_tokens: 1,
        cached_prompt_tokens: 14,
        completion_tokens: 2,
        prefill_ms: 3.0,
        decode_ms: 4.0,
        draft_rounds: 5,
        draft_tokens: 6,
        draft_accepted_tokens: 7,
        lookup_tokens: 8,
        lookup_accepted_tokens: 9,
        text: b"3b/c".to_vec(),
        reasoning_open: b"(".to_vec(),
        reasoning_close: b")".to_vec(),
    };
    assert_eq!(answer, expected);
    model.chat(false, &mut |text| heard.extend(text)).unwrap();
    model.complete(b"p", &mut |text| heard.extend(text)).unwrap();
    assert_eq!(heard, b"streamed 3b/cwhole 3b/craw");
    assert_eq!(model.complete(b"fail", &mut |_| {}), Err(b"failed".to_vec()));
    for (reuse, capture, cached) in [(false, true, 1), (true, false, 2)] {
        let run = model.measure(b"p", 12, Cache { reuse, capture }).unwrap();
        assert_eq!((run.completion_tokens, run.cached_prompt_tokens), (12, cached));
    }
    assert_eq!(model.measure(b"fail", 1, Cache::default()), Err(b"failed".to_vec()));
    assert_eq!(model.count_tokens(b"four"), Ok(4));
    assert_eq!(model.count_tokens(b"fail"), Err(b"no count".to_vec()));
}
