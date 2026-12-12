use super::{HmacKey, equal_constant_time};

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// RFC 4231 test cases 1-4, 6 and 7 (case 5 truncates the tag).
#[test]
fn rfc_4231_vectors() {
    let long_key = vec![0xaa; 131];
    let cases: [(Vec<u8>, Vec<u8>, &str); 6] = [
        (
            vec![0x0b; 20],
            b"Hi There".to_vec(),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
        ),
        (
            b"Jefe".to_vec(),
            b"what do ya want for nothing?".to_vec(),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
        ),
        (
            vec![0xaa; 20],
            vec![0xdd; 50],
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe",
        ),
        (
            unhex("0102030405060708090a0b0c0d0e0f10111213141516171819"),
            vec![0xcd; 50],
            "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b",
        ),
        (
            long_key.clone(),
            b"Test Using Larger Than Block-Size Key - Hash Key First".to_vec(),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
        ),
        (
            long_key,
            b"This is a test using a larger than block-size key and a larger than block-size data. The key needs to be hashed before being used by the HMAC algorithm.".to_vec(),
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2",
        ),
    ];
    for (key, message, expected) in cases {
        let key = HmacKey::new(&key);
        assert_eq!(hex(&key.tag(&[&message])), expected);
        // The same tag from pieces split at every position.
        for split in 0..=message.len() {
            assert_eq!(hex(&key.tag(&[&message[..split], &message[split..]])), expected);
        }
    }
}

/// Keys of exactly one block are used as they are; one byte longer is hashed.
#[test]
fn block_size_boundary() {
    let block = vec![0x5a; 64];
    let longer = vec![0x5a; 65];
    let message = b"boundary";
    assert_ne!(HmacKey::new(&block).tag(&[message]), HmacKey::new(&longer).tag(&[message]));
    // A 65-byte key equals its SHA-256 digest used as the key.
    use sha2::Digest;
    let digest = sha2::Sha256::digest(&longer);
    assert_eq!(HmacKey::new(&longer).tag(&[message]), HmacKey::new(&digest).tag(&[message]));
}

#[test]
fn constant_time_comparison() {
    assert!(equal_constant_time(b"", b""));
    assert!(equal_constant_time(b"abc", b"abc"));
    assert!(!equal_constant_time(b"abc", b"abd"));
    assert!(!equal_constant_time(b"abc", b"bbc"));
    assert!(!equal_constant_time(b"abc", b"ab"));
}
