//! The extension registry index download (`Download` of
//! src/cli/extension/host.cpp): HTTPS only, at most 16 MiB.

use crate::error::{Result, fail};
use gufo_http_client::{Abort, Head, Hooks, Method, Request};
use std::time::Duration;

const MAXIMUM_INDEX_BYTES: u64 = 16 << 20;

/// The body at an HTTPS `url`. A status from 400 fails before any body.
pub fn get(url: &[u8]) -> Result<Vec<u8>> {
    if !url.starts_with(b"https://") {
        return Err(fail(&[b"the extension registry must be served over HTTPS: ", url]));
    }
    let failed =
        |reason: &[u8]| fail(&[b"cannot fetch the extension registry ", url, b": ", reason]);
    let Ok(text) = std::str::from_utf8(url) else {
        return Err(failed(gufo_http_client::Error::InvalidRequest.to_string().as_bytes()));
    };
    let request = Request {
        method: Method::Get,
        url: text,
        headers: &[],
        body: &[],
        connect_timeout: Duration::from_secs(15),
        total_timeout: Some(Duration::from_secs(60)),
        max_body_bytes: MAXIMUM_INDEX_BYTES,
        https_only: true,
        direct: false,
        max_redirects: 30,
        low_speed: None,
    };
    let mut status = 0u16;
    let mut head = |head: &Head| {
        status = head.status;
        if head.status >= 400 { Err(Abort) } else { Ok(()) }
    };
    let mut body = Vec::new();
    let mut sink = |bytes: &[u8]| {
        body.try_reserve(bytes.len()).map_err(|_| Abort)?;
        body.extend_from_slice(bytes);
        Ok(())
    };
    let hooks = Hooks { head: Some(&mut head), body: &mut sink, allow: None, cancelled: None };
    match gufo_http_client::fetch(&request, hooks) {
        Ok(_) => Ok(body),
        Err(gufo_http_client::Error::Aborted) if status >= 400 => {
            Err(failed(format!("HTTP {status}").as_bytes()))
        }
        Err(gufo_http_client::Error::Aborted) => Err(failed(b"out of memory")),
        Err(error) => Err(failed(error.to_string().as_bytes())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    #[test]
    fn refuses_plain_http() {
        let error = fail(&[b"the extension registry must be served over HTTPS: http://x/i.json"]);
        assert_eq!(get(b"http://x/i.json"), Err(error));
        assert_ne!(get(b"https://\xff"), Err(Error::Internal));
    }
}
