//! Hugging Face Hub settings and reads: the endpoint, the token, the cache
//! and the `Get` of an API or file URL (download::Get, Endpoint, Token,
//! HubCache and EscapePath of src/cli/model/download.cpp).

use crate::error::{Error, Result, fail};
use crate::fs;
use gufo_http_client::{Abort, Hooks, Method, Request};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// An environment variable's bytes; empty when unset.
fn env(name: &str) -> Vec<u8> {
    std::env::var_os(name).map(|value| value.as_encoded_bytes().to_vec()).unwrap_or_default()
}

/// HF_HOME, else `<user cache>/huggingface`; `None` when neither is known.
fn hf_home(user_cache: Option<&Path>) -> Option<PathBuf> {
    match fs::env("HF_HOME") {
        Some(home) => Some(PathBuf::from(home)),
        None => user_cache.map(|cache| cache.join("huggingface")),
    }
}

/// HF_ENDPOINT, else https://huggingface.co, without trailing slashes.
pub fn endpoint() -> Vec<u8> {
    let mut endpoint = env("HF_ENDPOINT");
    if endpoint.is_empty() {
        endpoint = b"https://huggingface.co".to_vec();
    }
    while endpoint.last() == Some(&b'/') {
        endpoint.pop();
    }
    endpoint
}

/// HF_TOKEN, else the first line of the token `hf auth login` saved, without
/// trailing `\r` and spaces; empty when there is none.
pub fn token(user_cache: Option<&Path>) -> Result<Vec<u8>> {
    let token = env("HF_TOKEN");
    if !token.is_empty() {
        return Ok(token);
    }
    let Some(home) = hf_home(user_cache) else {
        return Ok(Vec::new());
    };
    let text = fs::read_unchecked(&home.join("token"))?;
    let mut line = text.split(|&byte| byte == b'\n').next().unwrap_or_default().to_vec();
    while matches!(line.last(), Some(b'\r' | b' ')) {
        line.pop();
    }
    Ok(line)
}

/// HF_HUB_CACHE, else `$HF_HOME/hub`; `None` when neither is known.
pub fn hub_cache(user_cache: Option<&Path>) -> Option<PathBuf> {
    match fs::env("HF_HUB_CACHE") {
        Some(cache) => Some(PathBuf::from(cache)),
        None => hf_home(user_cache).map(|home| home.join("hub")),
    }
}

/// `path` with RFC 3986 unreserved bytes and `/` kept, the rest `%XX`.
pub fn escape(path: &[u8]) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut escaped = Vec::with_capacity(path.len());
    for &byte in path {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            escaped.push(byte);
        } else {
            escaped.extend_from_slice(&[
                b'%',
                HEX[usize::from(byte >> 4)],
                HEX[usize::from(byte & 15)],
            ]);
        }
    }
    escaped
}

/// The URL of one repository file at a revision.
pub fn file_url(endpoint: &[u8], repo: &[u8], revision: &[u8], path: &[u8]) -> Vec<u8> {
    [endpoint, b"/", repo, b"/resolve/", revision, b"/", &escape(path)].concat()
}

/// The body of a GET of a Hub `url`, at most `limit` bytes. The token goes
/// only to the first request's scheme, host and port; an http:// endpoint
/// may redirect between http and https.
pub fn get(url: &[u8], limit: u64, user_cache: Option<&Path>) -> Result<Vec<u8>> {
    let token = token(user_cache)?;
    let authorization = [&b"Bearer "[..], &token].concat();
    let mut headers: Vec<(&[u8], &[u8])> = vec![(b"User-Agent", b"gufo-model")];
    if !token.is_empty() {
        headers.push((b"Authorization", &authorization));
    }
    let failed = |reason: &[u8]| fail(&[b"cannot read ", url, b": ", reason]);
    let Ok(text) = std::str::from_utf8(url) else {
        return Err(failed(gufo_http_client::Error::InvalidRequest.to_string().as_bytes()));
    };
    let request = Request {
        method: Method::Get,
        url: text,
        headers: &headers,
        body: &[],
        connect_timeout: Duration::from_secs(30),
        total_timeout: Some(Duration::from_secs(300)),
        max_body_bytes: limit,
        https_only: !endpoint().starts_with(b"http://"),
        direct: false,
        max_redirects: 30,
        low_speed: None,
    };
    let mut body = Vec::new();
    let mut memory = false;
    let mut sink = |bytes: &[u8]| {
        if body.try_reserve(bytes.len()).is_err() {
            memory = true;
            return Err(Abort);
        }
        body.extend_from_slice(bytes);
        Ok(())
    };
    let hooks = Hooks { head: None, body: &mut sink, allow: None, cancelled: None };
    match gufo_http_client::fetch(&request, hooks) {
        Ok(status) if status >= 400 => Err(failed(format!("HTTP {status}").as_bytes())),
        Ok(_) => Ok(body),
        Err(_) if memory => Err(Error::NoMemory),
        Err(error) => Err(failed(error.to_string().as_bytes())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::env;
    use gufo_testing::TempDir;

    #[test]
    fn escape_keeps_unreserved_bytes_and_slashes() {
        assert_eq!(escape(b"a/B-9._~"), b"a/B-9._~");
        assert_eq!(escape(b"x y+%\xff"), b"x%20y%2B%25%FF");
        assert_eq!(file_url(b"https://h", b"o/r", b"v", b"a b"), b"https://h/o/r/resolve/v/a%20b");
    }

    #[test]
    fn settings_follow_the_environment() {
        let _lock = env::lock();
        let dir = TempDir::new("hub-settings");
        for name in ["HF_ENDPOINT", "HF_TOKEN", "HF_HOME", "HF_HUB_CACHE"] {
            env::set(name, None);
        }
        assert_eq!(endpoint(), b"https://huggingface.co");
        env::set("HF_ENDPOINT", Some(Path::new("http://local//")));
        assert_eq!(endpoint(), b"http://local");
        assert_eq!(token(None).unwrap(), b"");
        std::fs::create_dir_all(dir.join("huggingface")).unwrap();
        std::fs::write(dir.join("huggingface/token"), b"hf_saved \r\nnext").unwrap();
        assert_eq!(token(Some(&dir)).unwrap(), b"hf_saved");
        assert_eq!(hub_cache(Some(&dir)), Some(dir.join("huggingface/hub")));
        env::set("HF_HOME", Some(&dir.join("home")));
        assert_eq!(hub_cache(Some(&dir)), Some(dir.join("home/hub")));
        env::set("HF_HUB_CACHE", Some(&dir.join("cache")));
        assert_eq!(hub_cache(None), Some(dir.join("cache")));
        env::set("HF_TOKEN", Some(Path::new("hf_env")));
        assert_eq!(token(None).unwrap(), b"hf_env");
        for name in ["HF_ENDPOINT", "HF_TOKEN", "HF_HOME", "HF_HUB_CACHE"] {
            env::set(name, None);
        }
        assert_eq!(hub_cache(None), None);
    }
}
