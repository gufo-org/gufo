use std::net::IpAddr;

use crate::is_public;

fn public(address: &str) -> bool {
    match address.parse().unwrap() {
        IpAddr::V4(ip) => is_public(&ip.octets()),
        IpAddr::V6(ip) => is_public(&ip.octets()),
    }
}

/// The first and last address of each special-use range, and its neighbours.
#[test]
fn special_use_ranges_end_where_they_should() {
    for (before, first, last, after) in [
        ("", "0.0.0.0", "0.255.255.255", "1.0.0.0"),
        ("9.255.255.255", "10.0.0.0", "10.255.255.255", "11.0.0.0"),
        ("100.63.255.255", "100.64.0.0", "100.127.255.255", "100.128.0.0"),
        ("126.255.255.255", "127.0.0.0", "127.255.255.255", "128.0.0.0"),
        ("169.253.255.255", "169.254.0.0", "169.254.255.255", "169.255.0.0"),
        ("172.15.255.255", "172.16.0.0", "172.31.255.255", "172.32.0.0"),
        ("191.255.255.255", "192.0.0.0", "192.0.0.255", "192.0.1.0"),
        ("192.0.1.255", "192.0.2.0", "192.0.2.255", "192.0.3.0"),
        ("192.88.98.255", "192.88.99.0", "192.88.99.255", "192.88.100.0"),
        ("192.167.255.255", "192.168.0.0", "192.168.255.255", "192.169.0.0"),
        ("198.17.255.255", "198.18.0.0", "198.19.255.255", "198.20.0.0"),
        ("198.51.99.255", "198.51.100.0", "198.51.100.255", "198.51.101.0"),
        ("203.0.112.255", "203.0.113.0", "203.0.113.255", "203.0.114.0"),
        ("223.255.255.255", "224.0.0.0", "255.255.255.255", ""),
        ("", "::", "1fff:ffff::", "2000::"),
        ("2000:ffff::", "2001::", "2001:1ff:ffff::", "2001:200::"),
        ("2001:db7:ffff::", "2001:db8::", "2001:db8:ffff::", "2001:db9::"),
        ("2001:ffff::", "2002::", "2002:ffff::", "2003::"),
        ("3ffe:ffff::", "3fff::", "3fff:fff:ffff::", "3fff:1000::"),
        ("3fff:ffff::", "4000::", "ffff:ffff::", ""),
    ] {
        for (address, expected) in [(before, true), (first, false), (last, false), (after, true)] {
            assert!(address.is_empty() || public(address) == expected, "{address}");
        }
    }
}

#[test]
fn embedded_and_local_addresses_are_not_public() {
    for address in [
        "169.254.169.254",
        "::1",
        "::ffff:127.0.0.1",
        "::ffff:8.8.8.8",
        "64:ff9b::a00:1",
        "2002:7f00:1::",
        "fc00::1",
        "fe80::1",
        "ff02::1",
    ] {
        assert!(!public(address), "{address}");
    }
    assert!(public("8.8.8.8") && public("2001:4860:4860::8888"));
}

#[test]
fn only_4_and_16_bytes_are_addresses() {
    for len in 0..20 {
        assert_eq!(is_public(&[0x20; 20][..len]), len == 4 || len == 16, "{len} bytes");
    }
}
