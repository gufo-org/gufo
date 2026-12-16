//! Decodes image request bodies (OpenAI `/v1/images/generations` and
//! `/v1/images/edits`, A1111 `/sdapi/v1/txt2img` and `img2img`) into the
//! values C++ builds `ext::ImageRequest` from, with the checks, check order
//! and error messages of the C++ decoders it replaces (src/cli/serve/
//! image_api.cpp and sdapi.cpp at Gufo 0.37). See include/gufo/image_request.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod fields;
mod form;
mod loras;
mod openai;
mod sdapi;
mod size;

use gufo_ffi::guard;
use gufo_json::{Limits, Value, ValueError, parse_value};
use std::borrow::Cow;
use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoImageDecode {
    Accepted = 0,
    Rejected = 1,
    NoMemory = 2,
    Stopped = 3,
    MultipartInternal = 4,
    Internal = 5,
}

/// `GufoImageApi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    Generation = 0,
    Edit = 1,
    Txt2img = 2,
    Img2img = 3,
}

/// `GufoImageSource`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Upload = 0,
    Inline = 1,
    MaskUpload = 2,
    MaskInline = 3,
}

pub use gufo_ffi::Text as GufoImageText;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoImageLoras {
    pub names: *const GufoImageText,
    pub paths: *const GufoImageText,
    pub count: usize,
}

#[repr(C)]
pub struct GufoImageRequest {
    pub api: i32,
    pub content_type: GufoImageText,
    pub body: GufoImageText,
    pub loras: GufoImageLoras,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GufoImageOptions {
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub seed: u64,
    pub strength: f64,
    pub guidance_scale: f64,
    pub count: usize,
    pub has_guidance: u8,
    pub random_seed: u8,
    pub default_loras: u8,
    pub init_from_upload: u8,
    pub background: u8,
    pub mask_invert: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GufoImageLora {
    pub index: usize,
    pub scale: f64,
}

#[repr(C)]
pub struct GufoImageAccepted {
    pub prompt: GufoImageText,
    pub negative_prompt: GufoImageText,
    pub loras: *const GufoImageLora,
    pub lora_count: usize,
}

type Bytes = *const u8;
type ServesModel = unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int;
type LoadImage = unsafe extern "C" fn(*mut c_void, i32, Bytes, usize, *mut i32, *mut i32) -> c_int;
type Accept = unsafe extern "C" fn(*mut c_void, *const GufoImageAccepted) -> c_int;
type Reject = unsafe extern "C" fn(*mut c_void, i32, Bytes, usize);

#[repr(C)]
pub struct GufoImageHost {
    pub serves_model: Option<ServesModel>,
    pub load_image: Option<LoadImage>,
    pub accept: Option<Accept>,
    pub reject: Option<Reject>,
}

/// As `GufoImageDecode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// 400, or 404 for a model the service does not serve.
    Rejected(i32, Cow<'static, [u8]>),
    NoMemory,
    Stopped,
    MultipartInternal,
    Internal,
}

pub type Outcome<T> = Result<T, Failure>;

fn rejected<T>(status: i32, message: impl Into<Cow<'static, [u8]>>) -> Outcome<T> {
    Err(Failure::Rejected(status, message.into()))
}

pub fn bad_request<T>(message: &'static str) -> Outcome<T> {
    rejected(400, message.as_bytes())
}

/// A 400 naming a member; member names are short constants.
fn named<T>(message: String) -> Outcome<T> {
    rejected(400, message.into_bytes())
}

/// A 400 whose message ends with client bytes, reserved before it is built.
pub fn bad_request_with<T>(prefix: &str, tail: &[u8]) -> Outcome<T> {
    rejected(400, concat(&[prefix.as_bytes(), tail])?)
}

/// `parts` in one buffer, reserved before it is built.
fn concat(parts: &[&[u8]]) -> Outcome<Vec<u8>> {
    let mut out = Vec::new();
    let size = parts.iter().map(|part| part.len()).sum();
    out.try_reserve_exact(size).map_err(|_| Failure::NoMemory)?;
    parts.iter().for_each(|part| out.extend_from_slice(part));
    Ok(out)
}

/// `json::parse`, with the message of the exception it throws after `prefix`.
fn parse_json(text: &[u8], prefix: &str) -> Outcome<Value> {
    parse_value(text, Limits::NONE).or_else(|error| match error {
        ValueError::Rejected(reason) => {
            bad_request_with(&format!("{prefix}JSON parse error: "), reason.as_bytes())
        }
        ValueError::NoMemory => bad_request_with(prefix, b"std::bad_alloc"),
        ValueError::TooLarge | ValueError::Internal => {
            bad_request_with(prefix, b"JSON parser failed")
        }
    })
}

/// The registered adapters, parallel arrays; `paths` is empty for OpenAI.
#[derive(Clone, Copy)]
pub struct Loras<'a> {
    pub names: &'a [&'a [u8]],
    pub paths: &'a [&'a [u8]],
}

/// What the decoder asks of C++.
pub trait Host {
    fn serves_model(&mut self, name: &[u8]) -> Outcome<bool>;
    /// The decoded image's width and height, or `None` for inline text that
    /// is not base64.
    fn load_image(&mut self, source: Source, bytes: &[u8]) -> Outcome<Option<(i32, i32)>>;
    /// Takes the strings, borrowed from the body, and the chosen adapters.
    fn accept(&mut self, prompt: &[u8], negative: &[u8], loras: &[GufoImageLora]) -> Outcome<()>;
}

/// Decodes `body` for `api` with `options` holding the defaults; on success
/// `options` holds the decoded values and `host` has accepted the strings.
pub fn decode(
    api: Api,
    content_type: &[u8],
    body: &[u8],
    loras: &Loras<'_>,
    options: &mut GufoImageOptions,
    host: &mut impl Host,
) -> Outcome<()> {
    match api {
        Api::Generation => {
            let root = parse_json(body, "")?;
            let Value::Object(object) = &root else {
                return bad_request("request must be a JSON object");
            };
            openai::decode(fields::Fields::Json(object), None, loras, options, host)
        }
        Api::Edit => {
            let form = form::read(content_type, body, host)?;
            let fields = fields::Fields::Form(&form.fields);
            let uploads = openai::Uploads { images: &form.uploads, mask: form.mask };
            openai::decode(fields, Some(uploads), loras, options, host)
        }
        Api::Txt2img | Api::Img2img => {
            sdapi::decode(body, api == Api::Img2img, loras, options, host)
        }
    }
}

/// The host's callbacks, each verified present, with the context they take.
struct Callbacks {
    context: *mut c_void,
    serves_model: ServesModel,
    load_image: LoadImage,
    accept: Accept,
    reject: Reject,
}

/// The byte ranges of `len` entries at `data`, or `None` when one is null
/// with a length.
///
/// # Safety
/// As `gufo_ffi::input`, for the array, each entry and the lifetime the
/// caller picks.
#[allow(unsafe_code)]
unsafe fn texts<'a>(data: *const GufoImageText, len: usize) -> Option<Vec<&'a [u8]>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    // SAFETY: the caller guarantees the array and each entry.
    for entry in unsafe { gufo_ffi::input(data, len) }? {
        // SAFETY: as above.
        out.push(unsafe { entry.get() }?);
    }
    Some(out)
}

// SAFETY (every call below): the caller of `gufo_image_decode` allows calling
// its callbacks with `context` until it returns, and each pointer passed
// outlives the call.
#[allow(unsafe_code)]
impl Callbacks {
    fn new(host: &GufoImageHost, context: *mut c_void) -> Option<Self> {
        Some(Self {
            context,
            serves_model: host.serves_model?,
            load_image: host.load_image?,
            accept: host.accept?,
            reject: host.reject?,
        })
    }

    fn reject(&mut self, status: i32, message: &[u8]) {
        let message = GufoImageText::new(message);
        // SAFETY: see the impl.
        unsafe { (self.reject)(self.context, status, message.data, message.len) };
    }
}

#[allow(unsafe_code)]
impl Host for Callbacks {
    fn serves_model(&mut self, name: &[u8]) -> Outcome<bool> {
        let name = GufoImageText::new(name);
        // SAFETY: see the impl.
        match unsafe { (self.serves_model)(self.context, name.data, name.len) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Failure::Stopped),
        }
    }

    fn load_image(&mut self, source: Source, bytes: &[u8]) -> Outcome<Option<(i32, i32)>> {
        let (bytes, mut size) = (GufoImageText::new(bytes), (0, 0));
        let (context, source_id) = (self.context, source as i32);
        let (width, height) = (&raw mut size.0, &raw mut size.1);
        // SAFETY: see the impl; `size` outlives the call.
        let result =
            unsafe { (self.load_image)(context, source_id, bytes.data, bytes.len, width, height) };
        match (result, source) {
            (0, _) => Ok(Some(size)),
            (1, Source::Inline | Source::MaskInline) => Ok(None),
            (1, _) => Err(Failure::Internal),
            _ => Err(Failure::Stopped),
        }
    }

    fn accept(&mut self, prompt: &[u8], negative: &[u8], loras: &[GufoImageLora]) -> Outcome<()> {
        let out = GufoImageAccepted {
            prompt: GufoImageText::new(prompt),
            negative_prompt: GufoImageText::new(negative),
            loras: loras.as_ptr(),
            lora_count: loras.len(),
        };
        // SAFETY: see the impl; `out` and what it points to outlive the call.
        match unsafe { (self.accept)(self.context, &out) } {
            0 => Ok(()),
            _ => Err(Failure::Stopped),
        }
    }
}

/// Decodes `request`, reporting through `host`. See
/// include/gufo/image_request.h.
///
/// # Safety
/// Each range in `request` points to its length in readable bytes, unchanged
/// during the call, or its length is 0; `request`, `options` and `host` point
/// to valid values; each callback may be called with `context` until this
/// returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_decode(
    request: *const GufoImageRequest,
    options: *mut GufoImageOptions,
    host: *const GufoImageHost,
    context: *mut c_void,
) -> GufoImageDecode {
    use GufoImageDecode as Status;
    guard(Status::Internal, || {
        const APIS: [Api; 4] = [Api::Generation, Api::Edit, Api::Txt2img, Api::Img2img];
        // SAFETY: the caller passes valid pointers, or null.
        let (Some(request), Some(options), Some(mut host)) = (unsafe {
            let host = host.as_ref();
            (
                request.as_ref(),
                options.as_mut(),
                host.and_then(|host| Callbacks::new(host, context)),
            )
        }) else {
            return Status::Internal;
        };
        let api = usize::try_from(request.api).ok().and_then(|api| APIS.get(api));
        // sdapi selects adapters by path; OpenAI passes none.
        let sdapi = matches!(api, Some(Api::Txt2img | Api::Img2img));
        let loras = &request.loras;
        // SAFETY: the caller guarantees each range and array.
        let (Some(&api), Some(content_type), Some(body), Some(names), Some(paths)) = (
            api,
            unsafe { request.content_type.get() },
            unsafe { request.body.get() },
            unsafe { texts(loras.names, loras.count) },
            unsafe { texts(loras.paths, if sdapi { loras.count } else { 0 }) },
        ) else {
            return Status::Internal;
        };
        let loras = Loras { names: &names, paths: &paths };
        let mut decoded = *options;
        match decode(api, content_type, body, &loras, &mut decoded, &mut host) {
            Ok(()) => {
                *options = decoded;
                Status::Accepted
            }
            Err(Failure::Rejected(status, message)) => {
                host.reject(status, &message);
                Status::Rejected
            }
            Err(Failure::NoMemory) => Status::NoMemory,
            Err(Failure::Stopped) => Status::Stopped,
            Err(Failure::MultipartInternal) => Status::MultipartInternal,
            Err(Failure::Internal) => Status::Internal,
        }
    })
}

#[cfg(test)]
mod tests;
