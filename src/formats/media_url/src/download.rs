//! Downloads over HTTPS.

use std::net::IpAddr;
use std::time::Duration;

use gufo_http_client::{Abort, Error as Http, Head, Hooks, Method, Request};

use crate::{Allow, Budget, Error, GUFO_MEDIA_URL_MAX_BYTES, invalid};

const MAX_URL: usize = 8192;
const CONNECT_MILLIS: u64 = 5000;
const FAILED: &str = "cannot download image within size/time limits";

/// Downloads `url` within `budget` and `millis`, connecting only to addresses
/// that `allow` accepts, also after a redirect.
pub(crate) fn fetch(
    url: &[u8],
    budget: &mut Budget,
    millis: u64,
    allow: Allow,
) -> Result<Vec<u8>, Error> {
    if !url.starts_with(b"https://") || url.len() > MAX_URL {
        return invalid("image URL must use HTTPS or a base64 data URL");
    }
    let Ok(url) = std::str::from_utf8(url) else { return invalid(FAILED) };
    let request = Request {
        method: Method::Get,
        url,
        headers: &[],
        body: b"",
        connect_timeout: Duration::from_millis(millis.min(CONNECT_MILLIS)),
        total_timeout: Some(Duration::from_millis(millis)),
        max_body_bytes: budget.remaining_bytes.min(GUFO_MEDIA_URL_MAX_BYTES) as u64,
        https_only: true,
        // A proxy would hide the destination address from the filter.
        direct: true,
        max_redirects: 3,
        low_speed: None,
    };
    // Statuses from 400 fail before any body is delivered.
    let mut head = |head: &Head| if head.status >= 400 { Err(Abort) } else { Ok(()) };
    let allow = |ip: IpAddr, scope: u32| {
        scope == 0
            && match ip {
                IpAddr::V4(ip) => allow(&ip.octets()),
                IpAddr::V6(ip) => allow(&ip.octets()),
            }
    };
    let mut bytes = Vec::new();
    let mut body = |data: &[u8]| {
        budget.remaining_bytes = budget.remaining_bytes.checked_sub(data.len()).ok_or(Abort)?;
        bytes.try_reserve(data.len()).map_err(|_| Abort)?;
        bytes.extend_from_slice(data);
        Ok(())
    };
    let hooks =
        Hooks { head: Some(&mut head), body: &mut body, allow: Some(&allow), cancelled: None };
    match gufo_http_client::fetch(&request, hooks) {
        Err(Http::InternalError) => Err(Error::Internal),
        Ok(_) if !bytes.is_empty() => Ok(bytes),
        _ => invalid(FAILED),
    }
}
