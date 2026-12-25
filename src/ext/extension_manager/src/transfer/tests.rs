//! Downloads against results recorded from the curl implementation this one
//! replaced (#1510): the Hub GET, the ranged, resumable download, the path
//! escape, and the registry through `gufo extension list`. The servers answer
//! like Hugging Face: `/resolve` redirects through a relative hop to a CDN on
//! another host with a signed query. Each case compares its result and every
//! request, with ports replaced by names.
//!
//! `fetch expired.bin` and `fetch corrupt.bin` were recorded from this
//! implementation: when two chunks met an expired CDN location, curl's failed
//! with HTTP 410 for the second, and after a SHA-256 mismatch it fetched every
//! range twice.

use super::{download, hub};
use crate::error::{Error, Result};
use crate::host::Item;
use crate::host::env::Vars;
use crate::host::test::Script;
use gufo_json::Value;
use gufo_testing::{CA, Request, Server, TempDir, reply};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const RECORDED: &str =
    include_str!("../../../../../tests/ext/extension_manager/http_client_expected.json");
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const TOKEN: &str = "hf_fixture_token";
const CHUNK: usize = 1 << 20;
/// The query of a signed CDN location: escapes in both cases, `+`, `|`, `{}`
/// and a space.
const SIGNED: &str = "?X-Sig=a%2fb%2F+c|{}&e= x";
/// Error texts that are the client's code names where curl had messages.
const RENAMED: [(&str, &str); 6] = [
    ("get limit", "cannot read https://127.0.0.1:{E}/api/big: response_too_large"),
    ("get https downgrade", "cannot read https://127.0.0.1:{E}/api/downgrade: redirect_refused"),
    ("get 31 redirects", "cannot read https://127.0.0.1:{E}/api/hop/31: too_many_redirects"),
    (
        "registry downgrade",
        "Warning: cannot fetch the extension registry https://127.0.0.1:{E}/registry/down: \
         redirect_refused",
    ),
    (
        "registry 404",
        "Warning: cannot fetch the extension registry https://127.0.0.1:{E}/registry/404: HTTP 404",
    ),
    (
        "registry too large",
        "Warning: cannot fetch the extension registry https://127.0.0.1:{E}/registry/big: \
         response_too_large",
    ),
];

/// The content of a file, different at each offset and for each name.
fn file(name: &str) -> Option<Vec<u8>> {
    let size = match name {
        "big.bin" | "short.bin" | "gone.bin" | "whole.bin" | "nope.bin" | "expired.bin"
        | "corrupt.bin" => CHUNK * 5 / 2,
        "small.bin" => 1000,
        "gated.bin" => 100,
        "wrongsize.bin" => 3 * CHUNK,
        _ => return None,
    };
    let mut state = name.bytes().fold(1u64, |state, byte| state.wrapping_mul(31) + u64::from(byte));
    let bytes = (0..size).map(|_| {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (state >> 56) as u8
    });
    Some(bytes.collect())
}

/// The Hub, the registry and the CDN, each its own server with this answer.
#[derive(Default)]
struct Hub {
    /// Web (HTTP), endpoint (HTTPS) and CDN (HTTPS) ports.
    ports: OnceLock<[u16; 3]>,
    /// What went wrong once in this case, so that it does not again.
    seen: Mutex<HashSet<String>>,
    /// CDN locations handed out in this case.
    signed: Mutex<usize>,
}

impl Hub {
    fn first(&self, key: String) -> bool {
        self.seen.lock().unwrap().insert(key)
    }

    /// `peer`: the same service at another host, which must not get the token.
    fn answer(&self, request: &Request, peer: &str) -> Vec<u8> {
        let [web, endpoint, cdn] = *self.ports.get().unwrap();
        let moved = |location: &str| reply(302, &[("Location", location)], "");
        let path = request.path();
        let resolve = format!("/owner/repo/resolve/{REVISION}/");
        if let Some(hops) = path.strip_prefix("/api/hop/") {
            return match hops.parse::<u32>().unwrap() {
                0 => reply(200, &[], "[]"),
                hops => moved(&(hops - 1).to_string()),
            };
        }
        if let Some(name) = path.strip_prefix(&resolve).or(path.strip_prefix("/hop/")) {
            let Some(data) = file(name) else { return reply(404, &[], "") };
            let token = format!("Bearer {TOKEN}");
            if name == "gated.bin" && request.header("authorization") != Some(&token) {
                return reply(401, &[], "");
            }
            if name == "wrongsize.bin" {
                let range = format!("bytes 0-0/{}", data.len() + 1);
                return reply(206, &[("Content-Range", &range)], "x");
            }
            if path.starts_with("/owner") {
                return moved(&format!("/hop/{name}"));
            }
            let mut location = format!("https://localhost:{cdn}/cdn/{name}{SIGNED}");
            if name == "expired.bin" {
                let mut signed = self.signed.lock().unwrap();
                *signed += 1;
                location += &format!("&n={signed}");
            }
            return moved(&location);
        }
        if let Some(name) = path.strip_prefix("/cdn/") {
            return file(name)
                .map_or_else(|| reply(404, &[], ""), |data| self.cdn(request, name, &data));
        }
        match path {
            "/api/ok" => reply(200, &[], r#"{"ok":true}"#),
            "/api/big" => reply(200, &[], [b'x'; 2000]),
            "/api/away" => moved(&format!("{peer}/api/back")),
            "/api/back" => moved(&format!("{peer}/api/ok")),
            "/api/downgrade" => moved(&format!("http://127.0.0.1:{web}/api/ok")),
            "/api/upgrade" => moved(&format!("https://127.0.0.1:{endpoint}/api/ok")),
            "/registry/ok" => moved("../index.json"),
            "/registry/down" => moved(&format!("http://127.0.0.1:{web}/index.json")),
            "/registry/big" => reply(200, &[], vec![b' '; 17 << 20]),
            "/index.json" => reply(
                200,
                &[],
                r#"{"schema": 1, "extensions": {"demo": {"source": "https://example.invalid/demo",
                    "description": "Demo", "releases": []}}}"#,
            ),
            _ => reply(404, &[], "no"),
        }
    }

    fn cdn(&self, request: &Request, name: &str, data: &[u8]) -> Vec<u8> {
        let range = request.header("range").and_then(|range| {
            let (begin, end) = range.strip_prefix("bytes=")?.split_once('-')?;
            Some((begin.parse().unwrap(), end.parse().unwrap()))
        });
        let (begin, end): (usize, usize) = range.unwrap_or((0, data.len() - 1));
        // The first request asks for one byte, to learn the size.
        let chunk = end > 0;
        let once = |key: &str| self.first(format!("{key}{begin}"));
        match name {
            "nope.bin" if chunk => return reply(416, &[], ""),
            // Both later chunks meet the first location expired.
            "expired.bin" if begin > 0 && request.target.ends_with("&n=1") => {
                return reply(410, &[], "");
            }
            "gone.bin" if begin == CHUNK && once("gone") => return reply(410, &[], ""),
            "small.bin" => return reply(200, &[], data),
            "whole.bin" if chunk && begin == 0 && once("whole") => return reply(200, &[], data),
            _ => {}
        }
        let mut body = data[begin..=end].to_vec();
        // The first download of each range is damaged; the hash check refetches.
        if name == "corrupt.bin" && chunk && once("corrupt") {
            body.fill(0);
        }
        let range = format!("bytes {begin}-{end}/{}", data.len());
        let mut answer = reply(206, &[("Content-Range", &range)], &body);
        if name == "short.bin" && chunk && begin == 0 && once("short") {
            answer.truncate(answer.len() - body.len() / 2);
        }
        answer
    }
}

/// The disk of a download: plenty of space and no reflinks.
struct Plenty;

impl download::Disk for Plenty {
    fn write_err(&mut self, _: &[u8]) -> Result<()> {
        Ok(())
    }
    fn available_space(&mut self, _: &Path) -> Result<u64> {
        Ok(1 << 40)
    }
    fn clone_file(&mut self, _: &Path, _: &Path) -> Result<bool> {
        Ok(false)
    }
}

fn sha256(bytes: &[u8]) -> String {
    let mut hashers = super::Hashers::default();
    let hasher = hashers.begin().unwrap();
    hashers.update(hasher, bytes).unwrap();
    String::from_utf8(hashers.finish(hasher).unwrap()).unwrap()
}

/// Servers, the recorded results and the names of the ports.
struct Fixture {
    hub: Arc<Hub>,
    /// By the name the recording has for its port.
    servers: [(char, Server); 4],
    recorded: Value,
    compared: HashSet<String>,
    ca: TempDir,
}

type Env<'a> = &'a [(&'static str, &'a str)];
type Outcome = Vec<(&'static str, String)>;

impl Fixture {
    fn new() -> Self {
        let hub = Arc::new(Hub::default());
        let answer = |peer: fn([u16; 3]) -> String| {
            let hub = Arc::clone(&hub);
            move |request: &Request| hub.answer(request, &peer(*hub.ports.get().unwrap()))
        };
        let web = Server::new(answer(|[web, ..]| format!("http://localhost:{web}")));
        let endpoint = Server::tls(answer(|[.., cdn]| format!("https://localhost:{cdn}")));
        let cdn = Server::tls(answer(|[_, endpoint, _]| format!("https://127.0.0.1:{endpoint}")));
        hub.ports.set([web.port, endpoint.port, cdn.port]).unwrap();
        let ca = TempDir::new("download-ca");
        ca.write("ca.pem", CA);
        Self {
            hub,
            servers: [('E', endpoint), ('W', web), ('C', cdn), ('P', Server::proxy())],
            recorded: crate::error::parse(RECORDED.as_bytes()).unwrap(),
            compared: HashSet::new(),
            ca,
        }
    }

    fn address(&self, name: char) -> String {
        let server = self.servers.iter().find(|server| server.0 == name).unwrap();
        format!("127.0.0.1:{}", server.1.port)
    }

    /// Ports by their names.
    fn label(&self, text: &str) -> String {
        let named = |text: String, (name, server): &(char, Server)| {
            let port = server.port;
            text.replace(&format!("127.0.0.1:{port}"), &format!("127.0.0.1:{{{name}}}"))
                .replace(&format!("localhost:{port}"), &format!("localhost:{{{name}}}"))
        };
        self.servers.iter().fold(text.to_owned(), named)
    }

    /// `method target version [["name", "value"], ...]`, as recorded.
    fn requests(&self) -> Vec<String> {
        let mut all = Vec::new();
        for (name, server) in &self.servers {
            for request in server.take_requests() {
                let mut headers = request.headers.clone();
                headers.iter_mut().for_each(|(name, _)| name.make_ascii_lowercase());
                headers.retain(|(name, _)| name != "proxy-connection");
                headers.sort();
                let headers: Vec<_> =
                    headers.iter().map(|(name, value)| format!("[{name:?}, {value:?}]")).collect();
                let Request { method, target, version, .. } = &request;
                let headers = headers.join(", ");
                all.push(self.label(&format!("{name} {method} {target} {version} [{headers}]")));
            }
        }
        all.sort();
        all
    }

    /// Runs a case with its environment and compares it with its recording.
    fn case(&mut self, name: &str, env: Env<'_>, run: impl FnOnce(&Path) -> Outcome) {
        let root = TempDir::new("download");
        let (endpoint, at) = (format!("https://{}", self.address('E')), |path: &str| {
            root.join(path).to_str().unwrap().to_owned()
        });
        let ca = self.ca.join("ca.pem").to_str().unwrap().to_owned();
        let mut vars = HashMap::from([
            ("HF_ENDPOINT", Some(&*endpoint)),
            ("HF_TOKEN", None),
            ("SSL_CERT_FILE", Some(&*ca)),
        ]);
        let (home, cache, extensions) = (at("home"), at("hub"), at("extensions"));
        vars.insert("HF_HOME", Some(&home));
        vars.insert("HF_HUB_CACHE", Some(&cache));
        vars.insert("GUFO_EXTENSIONS_DIR", Some(&extensions));
        for unset in ["SSL_CERT_DIR", "NIX_SSL_CERT_FILE", "GUFO_EXTENSION_REGISTRY"] {
            vars.insert(unset, None);
        }
        for proxy in ["http_proxy", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"] {
            vars.insert(proxy, None);
        }
        vars.extend([("no_proxy", None), ("NO_PROXY", None)]);
        vars.extend(env.iter().map(|&(name, value)| (name, Some(value))));
        self.hub.seen.lock().unwrap().clear();
        *self.hub.signed.lock().unwrap() = 0;

        let vars = Vars::set(vars);
        let got = run(&root);
        drop(vars);
        let requests = self.requests();
        let recorded = self.recorded.get(name).unwrap_or_else(|| panic!("{name} is not recorded"));
        let expected = recorded.get("requests").unwrap().as_array().unwrap();
        let expected: Vec<_> = expected.iter().map(|line| line.as_str().unwrap()).collect();
        assert_eq!(requests, expected, "{name}");
        let result = recorded.get("result").unwrap().as_object().unwrap();
        for (key, value) in result.members() {
            let mut expected = match value.as_str() {
                Some(text) => text.to_owned(),
                None => gufo_json::dump(value, gufo_json::Numbers::AsParsed).unwrap(),
            };
            let renamed = RENAMED.iter().find(|renamed| renamed.0 == name);
            if let Some((_, text)) = renamed.filter(|_| matches!(&**key, "error" | "warning")) {
                expected = (*text).to_owned();
            }
            let got = got.iter().find(|got| got.0 == key).map(|got| self.label(&got.1));
            assert_eq!(got, Some(expected), "{name}: {key}");
        }
        assert_eq!(got.len(), result.len(), "{name}: {got:?}");
        self.compared.insert(name.to_owned());
    }

    fn get(&mut self, name: &str, url: &str, env: Env<'_>) {
        self.case(name, env, |_| match hub::get(url.as_bytes(), 1000, None) {
            Ok(body) => vec![
                ("ok", "true".into()),
                ("body_sha256", sha256(&body)),
                ("body_length", body.len().to_string()),
            ],
            Err(error) => failed(error),
        });
    }

    fn fetch(&mut self, name: &str, path: &str, connections: usize, env: Env<'_>) {
        let data = file(path).unwrap_or_default();
        let item = Item {
            repo: "owner/repo".into(),
            revision: REVISION.into(),
            path: path.into(),
            size: data.len().max(1) as u64,
            sha256: if data.is_empty() { "0".repeat(64) } else { sha256(&data) },
        };
        let options = download::Options {
            connections,
            chunk_bytes: CHUNK as u64,
            backoff: Duration::from_millis(1),
        };
        self.case(name, env, |root| {
            let store = root.join("store");
            if let Err(error) =
                download::fetch(&mut Plenty, std::slice::from_ref(&item), &store, options, None)
            {
                return failed(error);
            }
            let same = std::fs::read(store.join("blobs").join(&item.sha256)).unwrap() == data;
            vec![("ok", "true".into()), ("blobs", format!("[{same}]"))]
        });
    }

    /// `gufo extension list` with the registry at `path`.
    fn registry(&mut self, name: &str, path: &str) {
        let url = format!("https://{}/registry/{path}", self.address('E'));
        self.case(name, &[("GUFO_EXTENSION_REGISTRY", &url)], |_| {
            let mut host = Script { downloads: true, ..Script::default() };
            let config = crate::command::tests::config();
            let code = crate::command::run(&mut host, &config, &[b"list"]).unwrap();
            let line = |text: String, word: &str| {
                let line = text
                    .lines()
                    .find(|line| line.contains(word))
                    .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "));
                line.unwrap_or_else(|| "null".into())
            };
            vec![
                ("code", code.to_string()),
                ("row", line(host.out_text(), "demo")),
                ("warning", line(host.err_text(), "registry")),
            ]
        });
    }
}

fn failed(error: Error) -> Outcome {
    let Error::Message(text) = error else { panic!("{error:?}") };
    vec![("ok", "false".into()), ("error", String::from_utf8(text).unwrap())]
}

#[test]
fn downloads_match_the_recorded_ones() {
    let mut fixture = Fixture::new();
    let (endpoint, plain) =
        (format!("https://{}", fixture.address('E')), format!("http://{}", fixture.address('W')));
    let proxy = fixture.address('P');
    let token = ("HF_TOKEN", TOKEN);
    let at_plain = ("HF_ENDPOINT", &*plain);
    let secure = |path: &str| format!("{endpoint}/api/{path}");

    fixture.get("get token", &secure("ok"), &[token]);
    fixture.get("get relative hops", &secure("hop/3"), &[token]);
    fixture.get("get token leaves and returns", &secure("away"), &[token]);
    fixture.get("get 404", &secure("404"), &[]);
    fixture.get("get limit", &secure("big"), &[]);
    fixture.get("get https downgrade", &secure("downgrade"), &[]);
    let upgrade = format!("{plain}/api/upgrade");
    fixture.get("get http endpoint upgrade", &upgrade, &[at_plain, token]);
    fixture.get("get http endpoint downgrade", &secure("downgrade"), &[at_plain]);
    fixture.get("get 30 redirects", &secure("hop/30"), &[]);
    fixture.get("get 31 redirects", &secure("hop/31"), &[]);
    fixture.get("get https_proxy", &secure("ok"), &[("https_proxy", &proxy), token]);
    let http_proxy = [at_plain, ("http_proxy", &*proxy), token];
    fixture.get("get http_proxy", &format!("{plain}/api/ok"), &http_proxy);
    let no_proxy = [("https_proxy", &*proxy), ("NO_PROXY", "127.0.0.1")];
    fixture.get("get NO_PROXY", &secure("ok"), &no_proxy);

    for name in [
        "big.bin",
        "small.bin",
        "short.bin",
        "gone.bin",
        "whole.bin",
        "nope.bin",
        "expired.bin",
        "corrupt.bin",
        "wrongsize.bin",
    ] {
        fixture.fetch(&format!("fetch {name}"), name, 4, &[token]);
    }
    fixture.fetch("fetch gated.bin", "gated.bin", 4, &[]);
    fixture.fetch("fetch missing", "missing.bin", 4, &[]);
    fixture.fetch("fetch http endpoint through http_proxy", "big.bin", 2, &http_proxy);

    fixture.case("escape every byte", &[], |_| {
        let every: Vec<u8> = (0..=255).collect();
        vec![("escaped", String::from_utf8(hub::escape(&every)).unwrap()), ("ok", "true".into())]
    });
    fixture.registry("registry ok", "ok");
    fixture.registry("registry 404", "404");
    fixture.registry("registry downgrade", "down");
    fixture.registry("registry too large", "big");
    let recorded = fixture.recorded.as_object().unwrap().len();
    assert_eq!(fixture.compared.len(), recorded, "every recorded case runs");
}
