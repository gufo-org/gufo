//! Decoder tests through a fake host, and the C ABI.
#![allow(unsafe_code)]

use super::*;

/// Images are `W,H` text; `bad` is not base64 and `fail` fails.
#[derive(Default)]
struct Fake {
    loads: Vec<(Source, Vec<u8>)>,
    accepted: Option<(Vec<u8>, Vec<u8>, Vec<GufoImageLora>)>,
    fail_accept: bool,
}

impl Host for Fake {
    fn serves_model(&mut self, name: &[u8]) -> Outcome<bool> {
        Ok(name == b"m")
    }

    fn load_image(&mut self, source: Source, bytes: &[u8]) -> Outcome<Option<(i32, i32)>> {
        self.loads.push((source, bytes.to_vec()));
        match bytes {
            b"bad" => return Ok(None),
            b"fail" => return Err(Failure::Stopped),
            _ => {}
        }
        let text = std::str::from_utf8(bytes).unwrap_or("64,48");
        let (w, h) = text.split_once(',').unwrap_or(("64", "48"));
        Ok(Some((w.parse().unwrap_or(64), h.parse().unwrap_or(48))))
    }

    fn accept(&mut self, prompt: &[u8], negative: &[u8], loras: &[GufoImageLora]) -> Outcome<()> {
        if self.fail_accept {
            return Err(Failure::Stopped);
        }
        self.accepted = Some((prompt.to_vec(), negative.to_vec(), loras.to_vec()));
        Ok(())
    }
}

const NAMES: [&[u8]; 3] = [b"clay", b"ink", b"ink2"];
const PATHS: [&[u8]; 3] =
    [b"clay.safetensors", b"ink/style.safetensors", b"ink2/style.safetensors"];

fn defaults() -> GufoImageOptions {
    GufoImageOptions { width: 1024, height: 1024, strength: 1.0, ..GufoImageOptions::default() }
}

fn run(api: Api, content_type: &[u8], body: &[u8], fake: &mut Fake) -> Outcome<GufoImageOptions> {
    let loras = Loras { names: &NAMES, paths: &PATHS };
    let mut options = defaults();
    decode(api, content_type, body, &loras, &mut options, fake).map(|()| options)
}

fn json(api: Api, body: &str) -> Outcome<GufoImageOptions> {
    run(api, b"", body.as_bytes(), &mut Fake::default())
}

/// The rejection message, or "ok".
fn message(result: Outcome<GufoImageOptions>) -> String {
    match result {
        Ok(_) => "ok".into(),
        Err(Failure::Rejected(status, message)) => {
            format!("{} {}", status, String::from_utf8_lossy(&message))
        }
        Err(failure) => format!("{failure:?}"),
    }
}

fn generation(members: &str) -> String {
    message(json(Api::Generation, &format!(r#"{{"prompt":"p"{members}}}"#)))
}

fn txt2img(members: &str) -> String {
    message(json(Api::Txt2img, &format!(r#"{{"prompt":"p"{members}}}"#)))
}

#[test]
fn sizes_parse_as_from_chars() {
    let size = |text: &[u8]| {
        message(size::parse(text).map(|(w, h)| GufoImageOptions {
            width: w,
            height: h,
            ..defaults()
        }))
    };
    for bad in [
        &b"+32x32"[..],
        b" 32x32",
        b"32x",
        b"x32",
        b"32x32x32",
        b"2147483648x32",
        b"-x1",
        b"32x\xff",
    ] {
        assert_eq!(size(bad), "400 invalid image size", "{bad:?}");
    }
    assert_eq!(size(b"1024X1024"), "400 size must be WIDTHxHEIGHT or auto");
    assert_eq!(size::parse(b"-32x0032").ok(), Some((-32, 32)));
    assert_eq!(size::parse(b"-2147483648x2147483647").ok(), Some((i32::MIN, i32::MAX)));
}

#[test]
fn grids_round_ties_to_even() {
    // 80 / 32 = 2.5 and 112 / 32 = 3.5; 16 / 32 = 0.5 rounds to 0, then 32.
    assert_eq!((size::grid(80), size::grid(112), size::grid(16)), (64, 128, 32));
    assert_eq!(size::reference(64, 48), (1184, 896));
    assert_eq!(size::init_canvas(8192, 1024), (4096, 512));
    // 3000 x 2000 scales to the 4.5-megapixel limit; rounding up crosses it.
    assert_eq!(size::init_canvas(3000, 2000), (2656, 1760));
    assert_eq!(size::init_canvas(2172, 2172), (2144, 2144));
    assert_eq!(size::init_canvas(1, 1), (32, 32));
    assert_eq!((size::other(512, 64, 48), size::other(512, 48, 64)), (384, 672));
}

#[test]
fn openai_numbers_and_order() {
    assert_eq!(generation(r#","n":1.5"#), "400 invalid n");
    assert_eq!(generation(r#","seed":9007199254740991"#), "ok");
    assert_eq!(generation(r#","seed":9007199254740992"#), "400 invalid seed");
    let seed = json(Api::Generation, r#"{"prompt":"p","seed":-0}"#).unwrap();
    assert_eq!((seed.seed, seed.random_seed), (0, 0));
    assert_eq!(json(Api::Generation, r#"{"prompt":"p"}"#).unwrap().random_seed, 1);
    assert_eq!(generation(r#","steps":1"#), "400 invalid steps");
    assert_eq!(generation(r#","stream":null"#), "400 streaming image responses are unsupported");
    assert_eq!(generation(r#","model":"x""#), "404 requested image model is not loaded");
    assert_eq!(generation(r#","model":1"#), "400 model must be a string");
    // response_format short-circuits output_format.
    let output = "400 image output supports PNG with response_format b64_json";
    assert_eq!(generation(r#","response_format":"url","output_format":1"#), output);
    assert_eq!(generation(r#","output_format":1"#), "400 output_format must be a string");
    assert_eq!(
        message(json(Api::Generation, r#"{"prompt":1,"background":"x"}"#)),
        "400 background must be auto, opaque or transparent"
    );
    assert_eq!(message(json(Api::Generation, r#"{"model":"x"}"#)), "400 prompt is required");
    assert_eq!(
        generation(r#","guidance_scale":101"#),
        "400 guidance_scale must be a number from 0 to 100"
    );
    assert_eq!(generation(r#","strength":0"#), "400 strength must be a number from 0.01 to 1");
    assert_eq!(generation(r#","image":"bad""#), "400 image must be base64 or a data URL");
    assert_eq!(generation(r#","image":null"#), "400 image must be base64 or a data URL");
    let inline = json(Api::Generation, r#"{"prompt":"p","image":"80,112"}"#).unwrap();
    assert_eq!((inline.width, inline.height, inline.init_from_upload), (64, 128, 0));
}

#[test]
fn parse_failures_per_dialect() {
    assert_eq!(
        message(json(Api::Generation, "{")),
        "400 JSON parse error: expected object key string"
    );
    assert_eq!(
        message(json(Api::Txt2img, "{")),
        "400 invalid JSON: JSON parse error: expected object key string"
    );
    assert_eq!(message(json(Api::Generation, "[]")), "400 request must be a JSON object");
    assert_eq!(message(json(Api::Img2img, "[]")), "400 request body must be a JSON object");
    assert_eq!(message(json(Api::Txt2img, "")), "400 empty body");
}

const INIT_MESSAGE: &str = "400 init_images entries must be base64 images or data URLs";

#[test]
fn sdapi_numbers_and_order() {
    let seed = "400 seed must be an integer from -9007199254740991 to 9007199254740991";
    assert_eq!(txt2img(r#","seed":9007199254740992"#), seed);
    assert_eq!(txt2img(r#","seed":"1""#), "400 seed must be a number");
    assert_eq!(txt2img(r#","steps":2.5"#), "400 steps must be an integer from 2 to 100");
    assert_eq!(txt2img(r#","batch_size":11"#), "400 batch_size must be an integer from 1 to 10");
    assert_eq!(txt2img(r#","width":-0,"height":"x""#), "400 width and height must be positive");
    assert_eq!(txt2img(r#","width":0.5"#), "400 width must be an integer from 1 to 65536");
    assert_eq!(
        txt2img(r#","width":64,"height":65537"#),
        "400 height must be an integer from 1 to 65536"
    );
    assert_eq!(message(json(Api::Txt2img, r#"{"prompt":null}"#)), "400 prompt required");
    let random = json(Api::Txt2img, r#"{"prompt":"p","seed":-5,"cfg_scale":null}"#).unwrap();
    assert_eq!((random.random_seed, random.has_guidance), (1, 0));
    let img2img =
        |members: &str| message(json(Api::Img2img, &format!(r#"{{"prompt":"p"{members}}}"#)));
    assert_eq!(img2img(r#","init_images":[]"#), "400 init_images required");
    // The mask loads after the init image; white repaints unless inverted.
    let mask = "400 mask must be a base64 image or data URL";
    assert_eq!(img2img(r#","init_images":["bad"],"mask":"bad""#), INIT_MESSAGE);
    assert_eq!(img2img(r#","init_images":["64,48"],"mask":"bad""#), mask);
    assert_eq!(img2img(r#","init_images":["64,48"],"mask":1"#), mask);
    assert_eq!(
        img2img(r#","init_images":["64,48"],"mask":"64,48","inpainting_mask_invert":2"#),
        "400 inpainting_mask_invert must be an integer from 0 to 1"
    );
    let mut fake = Fake::default();
    let body =
        br#"{"prompt":"p","init_images":["64,48"],"mask":"64,48","inpainting_mask_invert":1}"#;
    assert_eq!(run(Api::Img2img, b"", body, &mut fake).unwrap().mask_invert, 1);
    assert_eq!(
        fake.loads.iter().map(|load| load.0).collect::<Vec<_>>(),
        [Source::Inline, Source::MaskInline]
    );
    // The start image and its mask share the 32-megapixel budget.
    assert_eq!(img2img(r#","init_images":["4096,4096"],"mask":"4096,4096""#), "ok");
    assert_eq!(
        img2img(r#","init_images":["4096,4096"],"mask":"5000,6000""#),
        "400 image inputs exceed 32 megapixels combined"
    );
    let body =
        br#"{"prompt":"p","init_images":["64,48"],"mask":null,"inpainting_mask_invert":"x"}"#;
    assert_eq!(run(Api::Img2img, b"", body, &mut Fake::default()).unwrap().mask_invert, 0);
    assert_eq!(img2img(r#","init_images":[1]"#), INIT_MESSAGE);
    // The init image loads before the strength check.
    let mut fake = Fake::default();
    let body = br#"{"prompt":"p","init_images":["80,112"],"denoising_strength":"x"}"#;
    assert_eq!(
        message(run(Api::Img2img, b"", body, &mut fake)),
        "400 denoising_strength must be a number"
    );
    assert_eq!(fake.loads.len(), 1);
    let options =
        json(Api::Img2img, r#"{"prompt":"p","init_images":["64,48"],"width":512}"#).unwrap();
    assert_eq!((options.width, options.height, options.strength), (512, 384, 0.75));
}

#[test]
fn loras_per_dialect() {
    let lora = |members: &str| {
        let mut fake = Fake::default();
        let body = format!(r#"{{"prompt":"p"{members}}}"#);
        let result = run(Api::Txt2img, b"", body.as_bytes(), &mut fake);
        (message(result), fake.accepted.map(|a| a.2))
    };
    let lora_message = "400 lora multiplier must be finite and at most 10 in magnitude";
    let big = r#"{"path":"clay.safetensors","multiplier":1e308}"#;
    assert_eq!(lora(&format!(r#","lora":[{big},{big}]"#)).0, lora_message);
    // High-noise entries are checked before they are skipped.
    let high = r#","lora":[{"path":"nope","is_high_noise":true}]"#;
    assert_eq!(lora(high).0, "400 invalid lora path: nope");
    let high = r#","lora":[{"path":"clay.safetensors","multiplier":"x","is_high_noise":true}]"#;
    assert_eq!(lora(high).0, "400 multiplier must be a number");
    let high = r#","lora":[{"path":"clay.safetensors","is_high_noise":1}]"#;
    assert_eq!(lora(high).0, "400 lora.is_high_noise must be a boolean");
    let shared = r#","lora":[{"path":"ink2/style.safetensors","multiplier":0.5},3,{"path":"ink2/style.safetensors"}]"#;
    assert_eq!(lora(shared), ("ok".into(), Some(vec![GufoImageLora { index: 2, scale: 1.5 }])));
    assert_eq!(lora(r#","lora":{}"#).0, "ok");
    assert_eq!(
        generation(r#","loras":[{"name":"ink","x":1}]"#),
        "400 unsupported LoRA parameter: x"
    );
    assert_eq!(generation(r#","loras":[{"name":"ink3"}]"#), "400 unknown LoRA adapter: ink3");
    assert_eq!(
        generation(r#","loras":[{"name":"ink","scale":-10.5}]"#),
        "400 LoRA scale must be finite and at most 10 in magnitude"
    );
    assert_eq!(generation(r#","loras":null"#), "400 loras must be an array");
    assert_eq!(json(Api::Generation, r#"{"prompt":"p"}"#).unwrap().default_loras, 1);
    assert_eq!(json(Api::Generation, r#"{"prompt":"p","loras":[]}"#).unwrap().default_loras, 0);
}

fn part(name: &[u8], content: &[u8]) -> Vec<u8> {
    let mut out = b"--b\r\nContent-Disposition: form-data; name=\"".to_vec();
    out.extend_from_slice(name);
    out.extend_from_slice(b"\"\r\n\r\n");
    out.extend_from_slice(content);
    out.extend_from_slice(b"\r\n");
    out
}

fn form(parts: &[(&[u8], &[u8])], fake: &mut Fake) -> String {
    let mut body: Vec<u8> = parts.iter().flat_map(|(name, content)| part(name, content)).collect();
    body.extend_from_slice(b"--b--\r\n");
    message(run(Api::Edit, b"multipart/form-data; boundary=b", &body, fake))
}

#[test]
fn forms_keep_bytes_and_order() {
    let mut fake = Fake::default();
    let parts: [(&[u8], &[u8]); 4] = [
        (b"image", b"16,16"),
        (b"prompt", b"caf\xe9"),
        (b"pr\xffompt", b"x"),
        (b"strength", b"0.5"),
    ];
    assert_eq!(form(&parts, &mut fake), "ok");
    assert_eq!(fake.accepted.unwrap().0, b"caf\xe9");
    let mut fake = Fake::default();
    let dup: [(&[u8], &[u8]); 3] = [(b"image", b"1,1"), (b"\xff", b"a"), (b"\xff", b"b")];
    assert_eq!(form(&dup, &mut fake), "400 duplicate field \u{fffd}");
    let mask: [(&[u8], &[u8]); 3] = [(b"image", b"1,1"), (b"mask", b"a"), (b"mask", b"b")];
    assert_eq!(form(&mask, &mut Fake::default()), "400 duplicate field mask");
    let field = vec![b'a'; 64 << 10];
    let mut long = vec![b'a'; (64 << 10) + 1];
    assert_eq!(form(&[(b"image", b"1,1"), (b"prompt", &field)], &mut Fake::default()), "ok");
    assert_eq!(
        form(&[(b"image", b"1,1"), (b"prompt", &long)], &mut Fake::default()),
        "400 multipart field too large"
    );
    // 20 MiB of uploads together is the limit; one byte more is rejected
    // before the load.
    long.resize(20 << 20, b'0');
    long[..5].copy_from_slice(b"1,1,,");
    let mut fake = Fake::default();
    assert_eq!(form(&[(b"image", &long), (b"prompt", b"p")], &mut fake), "ok");
    let message = "400 image inputs exceed 10 images or 20 MiB";
    let mut fake = Fake::default();
    assert_eq!(form(&[(b"image", &long), (b"image[]", b"1")], &mut fake), message);
    assert_eq!(fake.loads.len(), 1);
    assert_eq!(
        form(&[(b"prompt", b"p")], &mut Fake::default()),
        "400 image edit requires an image"
    );
}

#[test]
fn forms_sum_pixels_after_each_load() {
    let big: (&[u8], &[u8]) = (b"image", b"4096,4096");
    let mut fake = Fake::default();
    assert_eq!(form(&[big, big, (b"prompt", b"p")], &mut fake), "ok");
    let mut fake = Fake::default();
    let parts = [big, big, (b"image", b"1,1"), (b"prompt", b"p"), (b"prompt", b"p")];
    assert_eq!(form(&parts, &mut fake), "400 reference images exceed 32 megapixels combined");
    assert_eq!(fake.loads.len(), 3);
    // An invalid image stops the form before a later duplicate.
    let mut fake = Fake::default();
    let parts: [(&[u8], &[u8]); 3] = [(b"image", b"fail"), (b"prompt", b"p"), (b"prompt", b"p")];
    assert_eq!(form(&parts, &mut fake), "Stopped");
    let edit = |strength: &[u8]| {
        let mut fake = Fake::default();
        let parts: [(&[u8], &[u8]); 4] = [
            (b"image", b"80,112"),
            (b"image", b"64,48"),
            (b"prompt", b"p"),
            (b"strength", strength),
        ];
        let mut body: Vec<u8> =
            parts.iter().flat_map(|(name, content)| part(name, content)).collect();
        body.extend_from_slice(b"--b--\r\n");
        run(Api::Edit, b"multipart/form-data; boundary=b", &body, &mut fake).unwrap()
    };
    let init = edit(b"0.5");
    assert_eq!((init.init_from_upload, init.width, init.height), (1, 64, 128));
    let reference = edit(b"1");
    assert_eq!((reference.init_from_upload, reference.width, reference.height), (0, 1184, 896));
    // A mask makes the first upload the start image at full strength too.
    let mut fake = Fake::default();
    let parts: [(&[u8], &[u8]); 4] =
        [(b"mask", b"80,112"), (b"image", b"80,112"), (b"image", b"64,48"), (b"prompt", b"p")];
    assert_eq!(form(&parts, &mut fake), "ok");
    assert_eq!(fake.loads[0].0, Source::MaskUpload);
    let mut body: Vec<u8> = parts.iter().flat_map(|(name, content)| part(name, content)).collect();
    body.extend_from_slice(b"--b--\r\n");
    let masked = run(Api::Edit, b"multipart/form-data; boundary=b", &body, &mut Fake::default());
    let masked = masked.unwrap();
    assert_eq!((masked.init_from_upload, masked.width, masked.height), (1, 64, 128));
    // The mask's bytes count toward the 20 MiB of uploads.
    let mut big = vec![b'0'; 20 << 20];
    big[..5].copy_from_slice(b"1,1,,");
    let parts: [(&[u8], &[u8]); 2] = [(b"image", &big), (b"mask", b"1,1")];
    assert_eq!(form(&parts, &mut Fake::default()), "400 image inputs exceed 10 images or 20 MiB");
    // Its pixels count toward the 32 megapixels of uploads.
    let mut fake = Fake::default();
    let parts: [(&[u8], &[u8]); 3] =
        [(b"image", b"4096,4096"), (b"mask", b"5000,6000"), (b"prompt", b"p")];
    assert_eq!(form(&parts, &mut fake), "400 image inputs exceed 32 megapixels combined");
    assert_eq!(fake.loads.len(), 2);
    let parts: [(&[u8], &[u8]); 3] =
        [(b"mask", b"4096,4096"), (b"image", b"4096,4096"), (b"prompt", b"p")];
    assert_eq!(form(&parts, &mut Fake::default()), "ok");
}

#[test]
fn form_failures() {
    let edit = |content_type: &[u8], body: &[u8]| {
        message(run(Api::Edit, content_type, body, &mut Fake::default()))
    };
    assert_eq!(edit(b"text/plain", b""), "400 image edits require multipart/form-data");
    assert_eq!(edit(b"multipart/form-data", b""), "400 invalid multipart boundary");
    assert_eq!(
        edit(b"multipart/form-data; boundary=b", b"--b\r\n"),
        "400 multipart part headers are malformed"
    );
    assert_eq!(form(&[(b"n", b"\xff")], &mut Fake::default()), "400 JSON parse error: bad number");
    let mut many: Vec<(&[u8], &[u8])> = vec![(b"prompt", b"p")];
    many.extend(std::iter::repeat_n((&b"image"[..], &b"1,1"[..]), 11));
    assert_eq!(form(&many[..11], &mut Fake::default()), "ok");
    assert_eq!(form(&many, &mut Fake::default()), "400 image inputs exceed 10 images or 20 MiB");
    let names: Vec<Vec<u8>> = (0..31).map(|i| format!("f{i}").into_bytes()).collect();
    let mut fields = many[..2].to_vec();
    fields.extend(names.iter().take(30).map(|name| (name.as_slice(), &b"x"[..])));
    assert_eq!(form(&fields, &mut Fake::default()), "ok");
    fields.push((&names[30], b"x"));
    assert_eq!(form(&fields, &mut Fake::default()), "400 too many multipart fields");
    let mut fake = Fake { fail_accept: true, ..Fake::default() };
    assert_eq!(form(&many[..2], &mut fake), "Stopped");
}

unsafe extern "C" fn serves(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    1
}
unsafe extern "C" fn load(
    _: *mut c_void,
    _: i32,
    _: *const u8,
    _: usize,
    w: *mut i32,
    h: *mut i32,
) -> c_int {
    // SAFETY: the decoder passes valid out pointers.
    unsafe { (*w, *h) = (8, 8) };
    0
}
unsafe extern "C" fn accept(_: *mut c_void, _: *const GufoImageAccepted) -> c_int {
    0
}
unsafe extern "C" fn reject(context: *mut c_void, status: i32, message: *const u8, len: usize) {
    // SAFETY: the context is the test's `String`; the message is readable.
    unsafe {
        let out = &mut *context.cast::<String>();
        let message = std::slice::from_raw_parts(message, len);
        *out = format!("{status} {}", String::from_utf8_lossy(message));
    }
}

#[test]
#[allow(unsafe_code)]
fn c_abi() {
    let host = GufoImageHost {
        serves_model: Some(serves),
        load_image: Some(load),
        accept: Some(accept),
        reject: Some(reject),
    };
    let name = b"clay";
    let names = [GufoImageText { data: name.as_ptr(), len: 4 }];
    let request = |api: i32, body: &[u8], loras: GufoImageLoras| GufoImageRequest {
        api,
        content_type: GufoImageText::new(b""),
        body: GufoImageText::new(body),
        loras,
    };
    let call = |api: i32, body: &[u8], loras: &GufoImageLoras, host: &GufoImageHost| {
        let (mut options, mut out) = (defaults(), String::new());
        // SAFETY: every pointer is valid for the call.
        let status = unsafe {
            gufo_image_decode(
                &request(api, body, *loras),
                &mut options,
                host,
                (&raw mut out).cast(),
            )
        };
        (status, out, options)
    };
    let openai = GufoImageLoras { names: names.as_ptr(), paths: std::ptr::null(), count: 1 };
    let body = br#"{"prompt":"p","loras":[{"name":"clay","scale":2}],"n":3}"#;
    let (status, _, options) = call(0, body, &openai, &host);
    assert_eq!((status, options.count, options.default_loras), (GufoImageDecode::Accepted, 3, 0));
    let (status, out, options) = call(2, br#"{"prompt":""}"#, &openai, &host);
    assert_eq!((status, out.as_str(), options), (GufoImageDecode::Internal, "", defaults()));
    let sdapi = GufoImageLoras { names: names.as_ptr(), paths: names.as_ptr(), count: 1 };
    let (status, out, options) = call(2, br#"{"prompt":""}"#, &sdapi, &host);
    assert_eq!(
        (status, out.as_str(), options),
        (GufoImageDecode::Rejected, "400 prompt required", defaults())
    );
    assert_eq!(call(4, b"{}", &sdapi, &host).0, GufoImageDecode::Internal);
    assert_eq!(call(-1, b"{}", &sdapi, &host).0, GufoImageDecode::Internal);
    let missing = GufoImageHost { accept: None, ..host };
    assert_eq!(call(2, b"{}", &sdapi, &missing).0, GufoImageDecode::Internal);
    let null = GufoImageLoras { names: std::ptr::null(), paths: std::ptr::null(), count: 1 };
    assert_eq!(call(0, b"{}", &null, &host).0, GufoImageDecode::Internal);
    let (mut options, mut out) = (defaults(), String::new());
    let mut body = request(0, b"", openai);
    body.body.len = 1;
    // SAFETY: null body with a length, which the decoder must refuse.
    let status = unsafe { gufo_image_decode(&body, &mut options, &host, (&raw mut out).cast()) };
    assert_eq!(status, GufoImageDecode::Internal);
}
