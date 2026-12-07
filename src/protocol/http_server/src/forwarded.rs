//! The client address a request is served for.
//!
//! A reverse proxy on the same host (llama-swap, nginx, Caddy) connects over
//! loopback, so every client behind it would share the proxy's address. When
//! the socket peer is loopback, the client is instead the rightmost address in
//! `X-Forwarded-For` that is not loopback: each proxy appends the address it
//! received the connection from, so entries a client wrote itself stay to the
//! left of the ones the local proxies added. Only loopback is trusted, so a
//! client that connects directly from another host cannot choose its address.

use std::net::IpAddr;

use http::{HeaderMap, HeaderName};

const X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");

/// The address `peer` serves the request for, canonical: IPv4-mapped IPv6
/// addresses become IPv4, so one client has one address however it connects.
/// A remote peer is the client. A loopback peer is too when `X-Forwarded-For`
/// is missing, holds only loopback addresses, or its rightmost other entry is
/// not an address.
pub(crate) fn client_addr(peer: IpAddr, headers: &HeaderMap) -> IpAddr {
    let peer = peer.to_canonical();
    if !peer.is_loopback() {
        return peer;
    }
    // Repeated header lines form one list, in order, so walk the last first.
    for line in headers.get_all(X_FORWARDED_FOR).iter().rev() {
        for entry in line.as_bytes().rsplit(|byte| *byte == b',') {
            match parse_entry(entry) {
                Some(addr) if addr.is_loopback() => {}
                Some(addr) => return addr,
                // Anything left of an entry that is not an address, such as
                // `unknown`, was not appended by a trusted proxy.
                None => return peer,
            }
        }
    }
    peer
}

/// One `X-Forwarded-For` entry: an address, optionally bracketed or with a
/// port, as some proxies write it. A zone (`fe80::1%eth0`, as Go's proxy writes
/// link-local clients) is dropped: it names the proxy's interface, not the
/// client.
fn parse_entry(entry: &[u8]) -> Option<IpAddr> {
    let text = std::str::from_utf8(entry).ok()?.trim();
    let host = if let Some(rest) = text.strip_prefix('[') {
        // `[addr]` or `[addr]:port`.
        let (host, after) = rest.split_once(']')?;
        if !after.is_empty() {
            after.strip_prefix(':')?.parse::<u16>().ok()?;
        }
        host
    } else if let Some((host, port)) = text.split_once(':').filter(|(host, _)| host.contains('.')) {
        // IPv4 with a port; a bare IPv6 address has no dot before its colon.
        port.parse::<u16>().ok()?;
        host
    } else {
        text
    };
    let host = match host.split_once('%') {
        Some((addr, zone)) if addr.contains(':') && !zone.is_empty() => addr,
        _ => host,
    };
    Some(host.parse::<IpAddr>().ok()?.to_canonical())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client(peer: &str, values: &[&str]) -> String {
        let mut headers = HeaderMap::new();
        for value in values {
            headers.append("x-forwarded-for", value.parse().unwrap());
        }
        client_addr(peer.parse().unwrap(), &headers).to_string()
    }

    #[test]
    fn a_remote_peer_is_the_client_whatever_it_sends() {
        assert_eq!(client("203.0.113.7", &["198.51.100.1"]), "203.0.113.7");
        assert_eq!(client("10.0.0.2", &["198.51.100.1"]), "10.0.0.2");
        assert_eq!(client("::ffff:203.0.113.7", &[]), "203.0.113.7");
    }

    #[test]
    fn a_loopback_peer_without_a_forwarded_client_stays_the_client() {
        assert_eq!(client("127.0.0.1", &[]), "127.0.0.1");
        assert_eq!(client("::1", &["127.0.0.1, ::1"]), "::1");
        assert_eq!(client("::ffff:127.0.0.1", &[]), "127.0.0.1");
    }

    #[test]
    fn a_local_proxy_names_the_client() {
        assert_eq!(client("127.0.0.1", &["198.51.100.1"]), "198.51.100.1");
        assert_eq!(client("::1", &["2001:db8::1"]), "2001:db8::1");
        assert_eq!(client("127.0.0.1", &["::ffff:198.51.100.1"]), "198.51.100.1");
    }

    #[test]
    fn entries_a_client_wrote_are_left_of_the_proxy_entry() {
        assert_eq!(client("127.0.0.1", &["1.2.3.4, 198.51.100.1"]), "198.51.100.1");
        assert_eq!(client("127.0.0.1", &["127.0.0.1, 198.51.100.1"]), "198.51.100.1");
        assert_eq!(client("127.0.0.1", &["garbage, 198.51.100.1"]), "198.51.100.1");
    }

    #[test]
    fn chained_local_proxies_are_skipped() {
        assert_eq!(client("127.0.0.1", &["198.51.100.1, 127.0.0.1"]), "198.51.100.1");
        assert_eq!(client("127.0.0.1", &["198.51.100.1, 127.0.0.1, ::1"]), "198.51.100.1");
        // A proxy on another host is the client for everything behind it.
        assert_eq!(client("127.0.0.1", &["198.51.100.1, 192.0.2.9"]), "192.0.2.9");
    }

    #[test]
    fn repeated_header_lines_form_one_list() {
        assert_eq!(client("127.0.0.1", &["198.51.100.1", "127.0.0.1"]), "198.51.100.1");
        assert_eq!(client("127.0.0.1", &["1.2.3.4", "198.51.100.1"]), "198.51.100.1");
    }

    #[test]
    fn an_entry_that_is_not_an_address_ends_the_walk() {
        assert_eq!(client("127.0.0.1", &["198.51.100.1, unknown"]), "127.0.0.1");
        assert_eq!(client("127.0.0.1", &[""]), "127.0.0.1");
        assert_eq!(client("127.0.0.1", &["198.51.100.1,,"]), "127.0.0.1");
    }

    #[test]
    fn bracketed_and_ported_entries_are_addresses() {
        assert_eq!(client("127.0.0.1", &["[2001:db8::1]"]), "2001:db8::1");
        assert_eq!(client("127.0.0.1", &["[2001:db8::1]:443"]), "2001:db8::1");
        assert_eq!(client("127.0.0.1", &["198.51.100.1:8080"]), "198.51.100.1");
        assert_eq!(client("127.0.0.1", &["198.51.100.1, 127.0.0.1:5000"]), "198.51.100.1");
        assert_eq!(client("127.0.0.1", &["198.51.100.1:http"]), "127.0.0.1");
        assert_eq!(client("127.0.0.1", &["[2001:db8::1]:x"]), "127.0.0.1");
    }

    #[test]
    fn a_zone_names_the_proxy_interface_not_the_client() {
        assert_eq!(client("127.0.0.1", &["fe80::1%eth0"]), "fe80::1");
        assert_eq!(client("127.0.0.1", &["[fe80::1%eth0]:443"]), "fe80::1");
        assert_eq!(client("127.0.0.1", &["198.51.100.1%eth0"]), "127.0.0.1");
    }

    #[test]
    fn bytes_that_are_not_text_end_the_walk() {
        let mut headers = HeaderMap::new();
        headers.append("x-forwarded-for", http::HeaderValue::from_bytes(b"\xff").unwrap());
        assert_eq!(client_addr("127.0.0.1".parse().unwrap(), &headers).to_string(), "127.0.0.1");
    }
}
