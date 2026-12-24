//! The server's side of the opening handshake (RFC 6455, section 4.2.2).

use gufo_sha1::Sha1;

/// Appended to the client's key before hashing.
const GUID: &[u8] = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// The length of a `Sec-WebSocket-Accept` value: base64 of a SHA-1 digest.
pub const ACCEPT_LEN: usize = 28;

/// The `Sec-WebSocket-Accept` value for the `Sec-WebSocket-Key` `key`: base64
/// of SHA-1 of the key followed by the GUID. The key is not validated.
pub fn accept_key(key: &[u8]) -> [u8; ACCEPT_LEN] {
    let mut hash = Sha1::new();
    hash.update(key);
    hash.update(GUID);
    let mut accept = [0; ACCEPT_LEN];
    gufo_base64::encode(&hash.finish(), &mut accept);
    accept
}

/// Whether `key` is a `Sec-WebSocket-Key`: 16 bytes in canonical base64.
pub fn is_key(key: &[u8]) -> bool {
    const KEY_BYTES: usize = 16;
    let mut decoded = [0; KEY_BYTES.div_ceil(3) * 3];
    key.len() == KEY_BYTES.div_ceil(3) * 4
        && gufo_base64::decode(key, true, KEY_BYTES, &mut decoded) == Ok(KEY_BYTES)
}

#[cfg(test)]
mod tests {
    use super::{accept_key, is_key};

    #[test]
    fn known_keys() {
        assert_eq!(&accept_key(b"dGhlIHNhbXBsZSBub25jZQ=="), b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
        assert_eq!(&accept_key(b""), b"Kfh9QIsMVZcl6xEPYxPHzW8SZ8w=");
        assert_eq!(&accept_key(b"AAAAAAAAAAAAAAAAAAAAAA=="), b"ICX+Yqv66kxgM0FcWaLWlFLwTAI=");
    }

    /// The keys of every length up to 200, whose joined values hash to what
    /// Python's hashlib gives.
    #[test]
    fn keys_of_every_length() {
        let joined: Vec<u8> = (0..=200_usize)
            .flat_map(|len| {
                let key: Vec<u8> = (0..len).map(|index| (index * 7 + len) as u8).collect();
                accept_key(&key)
            })
            .collect();
        assert_eq!(&accept_key(&joined), b"aTYE8IzGVDn8Kps9G8ssjDbhFcA=");
    }

    #[test]
    fn a_key_is_16_bytes_in_canonical_base64() {
        assert!(is_key(b"dGhlIHNhbXBsZSBub25jZQ=="));
        for key in [
            &b""[..],
            b"dGhlIHNhbXBsZSBub25jZQ",
            b"dGhlIHNhbXBsZSBub25jZR==",
            b"dGhlIHNhbXBsZSBub25jZWE=",
            b"dGhlIHNhbXBsZSBub25jZWFh",
            b"dGhlIHNhbXBsZSBub25j",
            b"dGhlIHNhbXBsZSBub25jZ===",
            b"dGhlIHNhbXBsZSBub2-jZQ==",
            b"dGhlIHNhbXBsZSBub25jZQ==\n",
            b"dGhlIHNhbXBsZSBub25jZQ==AAAA",
        ] {
            assert!(!is_key(key), "{}", String::from_utf8_lossy(key));
        }
    }
}
