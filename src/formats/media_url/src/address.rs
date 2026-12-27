//! The addresses a request may make the server connect to.

/// Whether a network-order IPv4 or IPv6 address is outside every local and
/// special-use range; false for any other length.
pub fn is_public(address: &[u8]) -> bool {
    match *address {
        [a, b, c, _] => !matches!(
            (a, b, c),
            (0 | 10 | 127 | 224.., ..)
                | (100, 64..=127, _)
                | (169, 254, _)
                | (172, 16..=31, _)
                | (192, 168, _)
                | (192, 0, 0 | 2)
                | (192, 88, 99)
                | (198, 18 | 19, _)
                | (198, 51, 100)
                | (203, 0, 113)
        ),
        // Only native global unicast (2000::/3).
        [a, b, c, d, ..] if address.len() == 16 && a & 0xe0 == 0x20 => !matches!(
            (a, b, c, d),
            // No Teredo or other 2001::/23 and no 6to4, which could reach an
            // embedded private IPv4 address; mapped IPv4 and NAT64 are outside
            // 2000::/3. Documentation: 2001:db8::/32 and 3fff::/20.
            (0x20, 0x01, 0 | 1, _)
                | (0x20, 0x01, 0x0d, 0xb8)
                | (0x20, 0x02, ..)
                | (0x3f, 0xff, 0..=0x0f, _)
        ),
        _ => false,
    }
}
