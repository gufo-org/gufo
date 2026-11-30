//! URLs and redirects as curl 8.22 handles them (`lib/urlapi.c`,
//! `lib/transfer.c`): `Location` is resolved by RFC 3986 section 5.2 and
//! percent-encoded as `urlencode_str` does, and the caller's URL gets the same
//! encoding. A fragment is dropped and a URL with userinfo is refused.

use http::HeaderMap;
use http::header::LOCATION;

use crate::error::Error;

/// A URL reference split as in RFC 3986 appendix B, fragment dropped.
struct Reference<'a> {
    scheme: Option<&'a [u8]>,
    authority: Option<&'a [u8]>,
    path: &'a [u8],
    query: Option<&'a [u8]>,
}

fn split(text: &[u8]) -> Reference<'_> {
    let text = &text[..text.iter().position(|&b| b == b'#').unwrap_or(text.len())];
    let (mut rest, query) = match text.iter().position(|&b| b == b'?') {
        Some(at) => (&text[..at], Some(&text[at + 1..])),
        None => (text, None),
    };
    let mut scheme = None;
    if let Some(colon) = rest.iter().position(|&b| b == b':') {
        let name = &rest[..colon];
        let valid = |b: &u8| b.is_ascii_alphanumeric() || b"+-.".contains(b);
        if name.first().is_some_and(u8::is_ascii_alphabetic) && name.iter().all(valid) {
            scheme = Some(name);
            rest = &rest[colon + 1..];
        }
    }
    let mut authority = None;
    if let Some(tail) = rest.strip_prefix(b"//") {
        let end = tail.iter().position(|&b| b == b'/').unwrap_or(tail.len());
        authority = Some(&tail[..end]);
        rest = &tail[end..];
    }
    Reference { scheme, authority, path: rest, query }
}

/// RFC 3986 section 5.2.4.
fn remove_dots(mut input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let pop = |out: &mut Vec<u8>| out.truncate(out.iter().rposition(|&b| b == b'/').unwrap_or(0));
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix(b"../").or_else(|| input.strip_prefix(b"./")) {
            input = rest;
        } else if input.starts_with(b"/./") || input == b"/." {
            input = if input.len() > 2 { &input[2..] } else { b"/" };
        } else if input.starts_with(b"/../") || input == b"/.." {
            input = if input.len() > 3 { &input[3..] } else { b"/" };
            pop(&mut out);
        } else if input == b"." || input == b".." {
            input = b"";
        } else {
            let end = input[1..].iter().position(|&b| b == b'/').map_or(input.len(), |at| at + 1);
            out.extend_from_slice(&input[..end]);
            input = &input[end..];
        }
    }
    out
}

/// curl's `urlencode_str`: controls, spaces and bytes from 0x7f are
/// percent-encoded, a space as `+` in the query, and `%xx` escapes are
/// upper-cased. `<`, `>`, `` ` `` and, in the query, `"` are also encoded,
/// which curl would send raw, because `http::Uri` refuses them.
fn encode(out: &mut String, part: &[u8], query: bool) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut at = 0;
    while at < part.len() {
        let b = part[at];
        let escape = part.get(at + 1..at + 3).filter(|hex| hex.iter().all(u8::is_ascii_hexdigit));
        match b {
            b'%' if escape.is_some() => {
                out.push('%');
                escape.into_iter().flatten().for_each(|h| out.push(h.to_ascii_uppercase() as char));
                at += 2;
            }
            b' ' if query => out.push('+'),
            b'"' if query => out.push_str("%22"),
            ..=b' ' | 0x7f.. | b'<' | b'>' | b'`' => {
                out.extend([
                    '%',
                    HEX[usize::from(b >> 4)] as char,
                    HEX[usize::from(b & 15)] as char,
                ]);
            }
            _ => out.push(b as char),
        }
        at += 1;
    }
}

/// Joins the parts into an absolute http(s) URL: lower-case scheme, no
/// userinfo, at least `/` as the path.
fn join(scheme: &[u8], authority: &[u8], path: &[u8], query: Option<&[u8]>) -> Option<String> {
    let scheme = String::from_utf8(scheme.to_ascii_lowercase()).ok()?;
    let host_ok = authority.iter().all(|&b| b.is_ascii_graphic() && b != b'@');
    if !matches!(scheme.as_str(), "http" | "https") || authority.is_empty() || !host_ok {
        return None;
    }
    let mut url = format!("{scheme}://{}", std::str::from_utf8(authority).ok()?);
    encode(&mut url, if path.is_empty() { b"/" } else { path }, false);
    if let Some(query) = query {
        url.push('?');
        encode(&mut url, query, true);
    }
    Some(url)
}

/// The caller's URL, encoded as a redirect target would be.
pub(crate) fn normalize(url: &str) -> Result<String, Error> {
    let parts = split(url.as_bytes());
    match (parts.scheme, parts.authority) {
        (Some(scheme), Some(authority)) => {
            join(scheme, authority, &remove_dots(parts.path), parts.query)
        }
        _ => None,
    }
    .ok_or(Error::InvalidRequest)
}

/// The `Location` to follow: `None` without a non-empty one, and a protocol
/// error for two different values.
pub(crate) fn location(headers: &HeaderMap) -> Result<Option<&[u8]>, Error> {
    let mut found: Option<&[u8]> = None;
    for value in headers.get_all(LOCATION) {
        let value = value.as_bytes().trim_ascii();
        match found {
            _ if value.is_empty() => {}
            None => found = Some(value),
            Some(seen) if seen == value => {}
            Some(_) => return Err(Error::ProtocolError),
        }
    }
    Ok(found)
}

/// Resolves `location` against `base`, a URL `normalize` returned.
/// `https_only` refuses an `http` target.
pub(crate) fn resolve(base: &str, location: &[u8], https_only: bool) -> Result<String, Error> {
    let (base, next) = (split(base.as_bytes()), split(location));
    let base_authority = base.authority.unwrap_or_default();
    let (scheme, authority, path, query) = match (next.scheme, next.authority) {
        (Some(scheme), authority) => {
            (scheme, authority.unwrap_or_default(), remove_dots(next.path), next.query)
        }
        (None, Some(authority)) => {
            (base.scheme.unwrap_or_default(), authority, remove_dots(next.path), next.query)
        }
        (None, None) => {
            let path = if next.path.is_empty() {
                base.path.to_vec()
            } else if next.path.starts_with(b"/") {
                remove_dots(next.path)
            } else {
                let cut = base.path.iter().rposition(|&b| b == b'/').map_or(0, |at| at + 1);
                let mut merged = if cut == 0 { b"/".to_vec() } else { base.path[..cut].to_vec() };
                merged.extend_from_slice(next.path);
                remove_dots(&merged)
            };
            let query = if next.path.is_empty() { next.query.or(base.query) } else { next.query };
            (base.scheme.unwrap_or_default(), base_authority, path, query)
        }
    };
    let url = join(scheme, authority, &path, query).ok_or(Error::RedirectRefused)?;
    if https_only && !url.starts_with("https:") {
        return Err(Error::RedirectRefused);
    }
    Ok(url)
}
