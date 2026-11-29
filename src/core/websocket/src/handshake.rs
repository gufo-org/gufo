//! The server's side of the opening handshake (RFC 6455, section 4.2.2).

use crate::sha1::Sha1;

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

#[cfg(test)]
mod tests {
    use super::accept_key;

    #[test]
    fn known_keys() {
        assert_eq!(
            &accept_key(b"dGhlIHNhbXBsZSBub25jZQ=="),
            b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
        assert_eq!(&accept_key(b""), b"Kfh9QIsMVZcl6xEPYxPHzW8SZ8w=");
        assert_eq!(
            &accept_key(b"AAAAAAAAAAAAAAAAAAAAAA=="),
            b"ICX+Yqv66kxgM0FcWaLWlFLwTAI="
        );
    }
}
