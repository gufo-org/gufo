//! The proxy for a target, read from the environment as curl 8.22 reads it
//! (`lib/proxy.c`). HTTP and SOCKS5 proxies are supported; any other scheme
//! fails instead of connecting directly.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use http::{HeaderValue, Uri};
use hyper_util::client::proxy::matcher::Matcher;
use ipnet::{Ipv4Net, Ipv6Net};

use crate::Env;
use crate::error::Error;

/// curl's port for a proxy URL without one.
const DEFAULT_PORT: u16 = 1080;

/// A proxy: HTTP with its `Proxy-Authorization` value, or SOCKS5.
#[derive(Debug)]
pub(crate) struct Proxy {
    pub uri: Uri,
    pub auth: Option<HeaderValue>,
    pub socks: Option<Socks>,
}

/// A SOCKS5 proxy's settings.
#[derive(Debug)]
pub(crate) struct Socks {
    /// `socks5h`: the proxy resolves the target.
    pub remote_dns: bool,
    /// User and password.
    pub login: Option<(String, String)>,
}

/// The proxy for a `scheme` target on `host` (IPv6 in brackets), or `None`.
/// `x_proxy` comes first, then `X_PROXY` except for http, then `all_proxy`
/// and `ALL_PROXY`. `no_proxy` is read before `NO_PROXY`. Empty is unset.
pub(crate) fn select(scheme: &str, host: &str, env: Env) -> Result<Option<Proxy>, Error> {
    let get = |name: &str| env(name).filter(|value| !value.is_empty());
    let bypass = get("no_proxy").or_else(|| get("NO_PROXY"));
    if bypass.is_some_and(|list| no_proxy(host, &list)) {
        return Ok(None);
    }
    let name = format!("{scheme}_proxy");
    let mut value = get(&name);
    if value.is_none() && scheme != "http" {
        value = get(&name.to_ascii_uppercase());
    }
    match value.or_else(|| get("all_proxy")).or_else(|| get("ALL_PROXY")) {
        Some(value) => parse(&value).map(Some),
        None => Ok(None),
    }
}

/// Parses a proxy value; no scheme means `http://`.
fn parse(value: &str) -> Result<Proxy, Error> {
    let (scheme, rest) = value.split_once("://").unwrap_or(("http", value));
    let scheme = scheme.to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "socks5" | "socks5h") {
        return Err(Error::ProxyUnsupported);
    }
    // The Matcher drops `user@host`; curl sends it with an empty password.
    let rest = match rest.split_once('@') {
        Some((user, host)) if !user.contains(':') => format!("{user}:@{host}"),
        _ => rest.to_owned(),
    };
    let matcher = Matcher::builder().http(format!("{scheme}://{rest}")).no("").build();
    let intercept =
        matcher.intercept(&Uri::from_static("http://target/")).ok_or(Error::ProxyUnsupported)?;
    let host = intercept.uri().host().ok_or(Error::ProxyUnsupported)?;
    let port = intercept.uri().port_u16().unwrap_or(DEFAULT_PORT);
    Ok(Proxy {
        uri: format!("{scheme}://{host}:{port}/").parse().map_err(|_| Error::ProxyUnsupported)?,
        auth: intercept.basic_auth().cloned(),
        socks: (scheme != "http").then(|| Socks {
            remote_dns: scheme == "socks5h",
            login: intercept.raw_auth().map(|(user, pass)| (user.to_owned(), pass.to_owned())),
        }),
    })
}

/// curl's `proxy_check_noproxy`: whether `host` matches the comma-separated
/// `list`. Names match exactly or as a domain suffix, ignoring case and one
/// leading or trailing dot; addresses match exactly or by CIDR prefix.
pub(crate) fn no_proxy(host: &str, list: &str) -> bool {
    if host.is_empty() {
        return false;
    }
    if list == "*" {
        return true;
    }
    let ip = match host.strip_prefix('[') {
        Some(inner) => match inner.strip_suffix(']').and_then(|ip| ip.parse::<Ipv6Addr>().ok()) {
            Some(ip) => Some(IpAddr::V6(ip)),
            None => return false,
        },
        None => host.parse::<Ipv4Addr>().ok().map(IpAddr::V4),
    };
    let name = host.strip_suffix('.').unwrap_or(host);
    let mut rest = list;
    loop {
        rest = rest.trim_start_matches([' ', '\t']);
        let (token, tail) = rest.split_at(rest.find([' ', '\t', ',']).unwrap_or(rest.len()));
        let matched = match ip {
            _ if token.is_empty() => false,
            Some(ip) => ip_matches(ip, token),
            None => name_matches(name, token),
        };
        if matched {
            return true;
        }
        rest = tail.trim_start_matches([' ', '\t']);
        if !rest.starts_with(',') {
            return false;
        }
        rest = rest.trim_start_matches(',');
    }
}

fn name_matches(name: &str, token: &str) -> bool {
    let token = token.strip_suffix('.').unwrap_or(token);
    let token = token.strip_prefix('.').unwrap_or(token).as_bytes();
    let name = name.as_bytes();
    match name.len().checked_sub(token.len()) {
        Some(0) => name.eq_ignore_ascii_case(token),
        Some(cut) => name[cut - 1] == b'.' && name[cut..].eq_ignore_ascii_case(token),
        None => false,
    }
}

/// curl's `match_ip`: no prefix or `/0` is an exact match, and a prefix
/// length must be all digits.
fn ip_matches(ip: IpAddr, token: &str) -> bool {
    let (network, bits) = token.split_once('/').unwrap_or((token, "0"));
    if bits.is_empty() || !bits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let bits = bits.parse::<u8>().unwrap_or(u8::MAX);
    match (ip, network.parse()) {
        (IpAddr::V4(ip), Ok(IpAddr::V4(net))) if bits <= 32 => {
            Ipv4Net::new(net, if bits == 0 { 32 } else { bits }).is_ok_and(|net| net.contains(&ip))
        }
        (IpAddr::V6(ip), Ok(IpAddr::V6(net))) if bits <= 128 => {
            Ipv6Net::new(net, if bits == 0 { 128 } else { bits }).is_ok_and(|net| net.contains(&ip))
        }
        _ => false,
    }
}
