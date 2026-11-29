use super::{Finished, Sha256};

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes).unwrap();
    hasher.finish().unwrap()
}

/// Deterministic bytes that differ at every position.
fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|at| (at * 131 + at / 251) as u8).collect()
}

#[test]
fn fips_180_examples() {
    let cases: [(&[u8], &str); 3] = [
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];
    for (message, expected) in cases {
        assert_eq!(hex(digest(message)), expected);
    }
    let mut hasher = Sha256::new();
    for _ in 0..1000 {
        hasher.update(&[b'a'; 1000]).unwrap();
    }
    assert_eq!(
        hex(hasher.finish().unwrap()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

/// From NIST CAVP SHA256ShortMsg.rsp and SHA256LongMsg.rsp (byte-oriented
/// messages); `Len` is in bits.
const CAVP: [(&str, &str); 9] = [
    // Len = 0
    (
        "",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    // Len = 8
    (
        "d3",
        "28969cdfa74a12c82f3bad960b0b000aca2ac329deea5c2328ebc6f2ba9802c1",
    ),
    // Len = 16
    (
        "11af",
        "5ca7133fa735326081558ac312c620eeca9970d1e70a4b95533d956f072d1f98",
    ),
    // Len = 440
    (
        "3ebfb06db8c38d5ba037f1363e118550aad94606e26835a01af05078533cc25f2f39573c04b632f62f68c294ab31f2a3e2a1a0d8c2be51",
        "6595a2ef537a69ba8583dfbf7f5bec0ab1f93ce4c8ee1916eff44a93af5749c4",
    ),
    // Len = 448
    (
        "2d52447d1244d2ebc28650e7b05654bad35b3a68eedc7f8515306b496d75f3e73385dd1b002625024b81a02f2fd6dffb6e6d561cb7d0bd7a",
        "cfb88d6faf2de3a69d36195acec2e255e2af2b7d933997f348e09f6ce5758360",
    ),
    // Len = 504
    (
        "e2f76e97606a872e317439f1a03fcd92e632e5bd4e7cbc4e97f1afc19a16fde92d77cbe546416b51640cddb92af996534dfd81edb17c4424cf1ac4d75aceeb",
        "18041bd4665083001fba8c5411d2d748e8abbfdcdfd9218cb02b68a78e7d4c23",
    ),
    // Len = 512
    (
        "5a86b737eaea8ee976a0a24da63e7ed7eefad18a101c1211e2b3650c5187c2a8a650547208251f6d4237e661c7bf4c77f335390394c37fa1a9f9be836ac28509",
        "42e61e174fbb3897d6dd6cef3dd2802fe67b331953b06114a65c772859dfc1aa",
    ),
    // Len = 1304
    (
        "451101250ec6f26652249d59dc974b7361d571a8101cdfd36aba3b5854d3ae086b5fdd4597721b66e3c0dc5d8c606d9657d0e323283a5217d1f53f2f284f57b85c8a61ac8924711f895c5ed90ef17745ed2d728abd22a5f7a13479a462d71b56c19a74a40b655c58edfe0a188ad2cf46cbf30524f65d423c837dd1ff2bf462ac4198007345bb44dbb7b1c861298cdf61982a833afc728fae1eda2f87aa2c9480858bec",
        "3c593aa539fdcdae516cdf2f15000f6634185c88f505b39775fb9ab137a10aa2",
    ),
    // Len = 2096
    (
        "6b918fb1a5ad1f9c5e5dbdf10a93a9c8f6bca89f37e79c9fe12a57227941b173ac79d8d440cde8c64c4ebc84a4c803d198a296f3de060900cc427f58ca6ec373084f95dd6c7c427ecfbf781f68be572a88dbcbb188581ab200bfb99a3a816407e7dd6dd21003554d4f7a99c93ebfce5c302ff0e11f26f83fe669acefb0c1bbb8b1e909bd14aa48ba3445c88b0e1190eef765ad898ab8ca2fe507015f1578f10dce3c11a55fb9434ee6e9ad6cc0fdc4684447a9b3b156b908646360f24fec2d8fa69e2c93db78708fcd2eef743dcb9353819b8d667c48ed54cd436fb1476598c4a1d7028e6f2ff50751db36ab6bc32435152a00abd3d58d9a8770d9a3e52d5a3628ae3c9e0325",
        "46500b6ae1ab40bde097ef168b0f3199049b55545a1588792d39d594f493dca7",
    ),
];

#[test]
fn cavp_vectors() {
    for (message, expected) in CAVP {
        assert_eq!(hex(digest(&unhex(message))), expected);
    }
}

#[test]
fn every_split_matches_one_update() {
    for len in 0..=200 {
        let bytes = pattern(len);
        let whole = digest(&bytes);
        for split in 0..=len {
            let mut hasher = Sha256::new();
            hasher.update(&bytes[..split]).unwrap();
            hasher.update(&bytes[split..]).unwrap();
            assert_eq!(hasher.finish().unwrap(), whole, "len {len} split {split}");
        }
        let mut hasher = Sha256::new();
        for byte in &bytes {
            hasher.update(std::slice::from_ref(byte)).unwrap();
        }
        assert_eq!(hasher.finish().unwrap(), whole, "len {len} byte at a time");
    }
}

#[test]
fn clone_digests_a_prefix() {
    let bytes = pattern(1000);
    let mut hasher = Sha256::new();
    hasher.update(&bytes[..333]).unwrap();
    let mut prefix = hasher.clone();
    hasher.update(&bytes[333..]).unwrap();
    assert_eq!(prefix.finish().unwrap(), digest(&bytes[..333]));
    assert_eq!(hasher.finish().unwrap(), digest(&bytes));
}

#[test]
fn finished_state_rejects_use() {
    let mut hasher = Sha256::new();
    hasher.finish().unwrap();
    assert_eq!(hasher.update(b"a"), Err(Finished));
    assert_eq!(hasher.finish(), Err(Finished));
    assert_eq!(hasher.clone().finish(), Err(Finished));
}
