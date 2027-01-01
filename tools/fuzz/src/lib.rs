//! One function per fuzz target. Where several readers share a target, the
//! first byte picks the reader.
use gufo_audio_decode as _;
use gufo_cache_manifest as _;
use gufo_chat_request::completion::{Api as CompletionApi, Completion, tokenize};
use gufo_embedding_request as embedding;
use gufo_gguf as _;
use gufo_gzip as _;
use gufo_http::{multipart, request};
use gufo_image_request as image;
use gufo_jpeg_decode as _;
use gufo_json::{Limits, Numbers, dump, parse_value};
use gufo_png as _;
use gufo_safetensors as _;
use gufo_realtime_voice::session as realtime;
use gufo_speech_request as speech;
use gufo_tokenizer_json as _;
use gufo_tp_wire as peer;
use gufo_video_request as video;

mod host;
use host::Host;

mod cpp {
    unsafe extern "C" {
        pub fn fuzz_chat(route: u8, data: *const u8, len: usize);
        pub fn fuzz_files(route: u8, data: *const u8, len: usize);
        pub fn fuzz_media(route: u8, data: *const u8, len: usize);
    }
}

type Entry = unsafe extern "C" fn(u8, *const u8, usize);

fn call(entry: Entry, data: &[u8]) {
    if let Some((route, rest)) = data.split_first() {
        // SAFETY: every entry in cpp/ only reads `rest`, during the call.
        unsafe { entry(*route, rest.as_ptr(), rest.len()) }
    }
}

/// Images and audio as the server decodes them.
pub fn media(data: &[u8]) {
    call(cpp::fuzz_media, data);
}

/// Files a user downloads or the cache keeps.
pub fn files(data: &[u8]) {
    call(cpp::fuzz_files, data);
}

const FORM: &[u8] = b"multipart/form-data; boundary=x";

/// Request bodies of every API route.
pub fn requests(data: &[u8]) {
    let Some((route, body)) = data.split_first() else { return };
    let host = &mut Host;
    let api = match route % 14 {
        route @ 0..=2 => return call(cpp::fuzz_chat, &[&[route], body].concat()),
        3 => {
            let _ = Completion::decode(body, CompletionApi::OpenAi, host);
            return;
        }
        4 => {
            let _ = Completion::decode(body, CompletionApi::LlamaServer, host);
            return;
        }
        5 => {
            let _ = tokenize(body);
            return;
        }
        6 => {
            let _ = embedding::decode(body, b"", Default::default(), host);
            return;
        }
        7 => {
            let _ = video::decode(FORM, body, host);
            return;
        }
        8 => {
            let _ = video::decode(b"application/json", body, host);
            return;
        }
        9 => {
            let conditioning = speech::Conditioning {
                voices: &[],
                default_voice: b"alloy",
                unconditioned: true,
                require_voice: false,
                reference_presets: true,
                reference_audio: speech::Mode::Optional,
                instructions: speech::Mode::Optional,
            };
            let _ = speech::decode(body, &conditioning, Default::default(), host);
            return;
        }
        10 => image::Api::Generation,
        11 => image::Api::Edit,
        12 => image::Api::Txt2img,
        _ => image::Api::Img2img,
    };
    let loras = image::Loras { names: &[b"a", b"b"], paths: &[b"a.safetensors", b"b"] };
    let _ = image::decode(api, FORM, body, &loras, &mut Default::default(), host);
}

/// What arrives on an open socket: Realtime client events, one per line, and
/// the frames of a TP=2 peer.
pub fn messages(data: &[u8]) {
    let Some((route, bytes)) = data.split_first() else { return };
    // Batches, cache transfers and the goodbye belong to no request.
    let sequence = u64::from(route / 3 % 2 == 0);
    match route % 3 {
        0 => {
            let session = realtime::Session::new("id".to_owned(), "model".to_owned());
            if route & 32 != 0 {
                session.configure_items(&Host);
            }
            for event in bytes.split(|&byte| byte == b'\n') {
                let _ = session.classify_client_event(event, route & 4 != 0, route & 8 != 0);
                let _ = session.handle_client_event(event, route & 16 != 0, &mut Host);
            }
        }
        1 => {
            if let Ok(command) = peer::command::decode(bytes, sequence) {
                let _ = peer::command::encode(&command, &mut peer::wire::Writer(Vec::new()));
            }
        }
        _ => {
            if let Ok(response) = peer::response::decode(bytes, sequence) {
                let _ = peer::response::encode(&response, &mut peer::wire::Writer(Vec::new()));
            }
        }
    }
}

/// Request heads, forms, queries and WebSocket frames.
pub fn http(data: &[u8]) {
    let Some((route, bytes)) = data.split_first() else { return };
    match route % 4 {
        0 => {
            let whole = request::parse_head(bytes, 0);
            // A head that arrives in two pieces parses the same.
            let cut = bytes.len() / 2;
            if whole != request::Parsed::Partial
                && request::parse_head(&bytes[..cut], 0) == request::Parsed::Partial
            {
                assert_eq!(whole, request::parse_head(bytes, cut));
            }
        }
        1 => {
            let end = bytes.iter().position(|&byte| byte == b'\n').unwrap_or(bytes.len());
            let limits = multipart::Limits { max_fields: 32, unique_names: true };
            let body = &bytes[(end + 1).min(bytes.len())..];
            let _ = multipart::parse(&bytes[..end], body, limits, &mut |_| true);
        }
        2 => {
            let _ = request::url_decode(bytes);
            let _ = request::query_param(bytes, b"model");
            let _ = request::has_token(bytes, b"upgrade");
        }
        _ => {
            let mut reader = gufo_websocket::Reader::new(1 << 20);
            let mut rest = bytes;
            let mut read = |out: &mut [u8]| {
                let Some((head, tail)) = rest.split_at_checked(out.len()) else { return false };
                out.copy_from_slice(head);
                rest = tail;
                true
            };
            while !matches!(
                reader.next(&mut read),
                gufo_websocket::Event::End
                    | gufo_websocket::Event::Close(_)
                    | gufo_websocket::Event::Error(_)
            ) {}
        }
    }
}

/// JSON and base64: what is read, written and read again stays the same.
pub fn text(data: &[u8]) {
    let Some((route, bytes)) = data.split_first() else { return };
    if route % 2 == 0 {
        let Ok(value) = parse_value(bytes, Limits::NONE) else { return };
        let written = dump(&value, Numbers::AsParsed).expect("a parsed value can be written");
        let again = parse_value(written.as_bytes(), Limits::NONE).expect("written JSON parses");
        assert_eq!(written, dump(&again, Numbers::AsParsed).unwrap());
    } else {
        let mut encoded = vec![0; gufo_base64::encoded_len(bytes.len()).unwrap()];
        gufo_base64::encode(bytes, &mut encoded);
        let mut decoded = vec![0; gufo_base64::decoded_capacity(encoded.len())];
        let len = gufo_base64::decode(&encoded, true, usize::MAX, &mut decoded)
            .expect("encoded base64 decodes");
        assert_eq!(bytes, &decoded[..len]);
        let mut out = vec![0; gufo_base64::decoded_capacity(bytes.len())];
        let _ = gufo_base64::decode(bytes, false, usize::MAX, &mut out);
    }
}

pub const TARGETS: &[(&str, fn(&[u8]))] = &[
    ("requests", requests),
    ("http", http),
    ("messages", messages),
    ("media", media),
    ("files", files),
    ("text", text),
];
