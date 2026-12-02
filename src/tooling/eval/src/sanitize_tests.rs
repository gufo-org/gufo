use super::*;

fn redactor() -> Redactor {
    Redactor {
        base_url: "http://10.0.0.5:8080/v1".to_owned(),
        bearer_token: "sk-secret".to_owned(),
        home: "/home/tester".to_owned(),
    }
}

fn sanitize(text: &str) -> (String, usize) {
    let result = redactor().sanitize(text);
    (result.text, result.redactions)
}

#[test]
fn literals_count_each_occurrence() {
    assert_eq!(
        sanitize("http://10.0.0.5:8080/v1/x sk-secret sk-secret /home/tester/m"),
        ("<endpoint>/x <credential> <credential> <home>/m".to_owned(), 4)
    );
    let empty =
        Redactor { base_url: String::new(), bearer_token: String::new(), home: String::new() };
    assert_eq!(empty.sanitize("plain").redactions, 0);
}

#[test]
fn patterns_count_once_each() {
    assert_eq!(
        sanitize("127.0.0.1 and 127.1.2.3, 10.9.8.7"),
        ("<private-address> and <private-address>, <private-address>".to_owned(), 2)
    );
    assert_eq!(
        sanitize("192.168.1.50 172.16.0.1 172.31.255.255 /Users/al/f"),
        ("<private-address> <private-address> <private-address> /Users/<user>/f".to_owned(), 3)
    );
}

#[test]
fn addresses_need_word_boundaries_and_short_octets() {
    for text in [
        "1127.0.0.1",
        "127.0.0.1234",
        "127.0.0.1a",
        "x10.0.0.1",
        "100.0.0.1",
        "172.15.0.1",
        "172.32.0.1",
        "172.160.0.1",
        "192.168.1",
        "10.0.0",
        "10.0.0.",
    ] {
        assert_eq!(sanitize(text), (text.to_owned(), 0), "{text}");
    }
    assert_eq!(sanitize("(10.0.0.1)"), ("(<private-address>)".to_owned(), 1));
    assert_eq!(sanitize("10.0.0.1.5"), ("<private-address>.5".to_owned(), 1));
}

#[test]
fn home_paths() {
    assert_eq!(
        sanitize("/home/bob/x /home/al ice/"),
        ("/home/<user>/x /home/al ice/".to_owned(), 1)
    );
    // The match consumes its trailing slash.
    assert_eq!(sanitize("/home/a/home/b/"), ("/home/<user>/home/b/".to_owned(), 1));
    // Replacing a match with itself is not a redaction.
    assert_eq!(sanitize("/home/<user>/x"), ("/home/<user>/x".to_owned(), 0));
    assert_eq!(sanitize("/home/é/"), ("/home/<user>/".to_owned(), 1));
}

#[test]
fn identities_are_truncated_then_redacted() {
    let long = format!("{}{}", "x".repeat(505), "sk-secret");
    assert_eq!(redactor().safe_identity(&long), format!("{}sk-secr", "x".repeat(505)));
    // A cut inside a character keeps the text UTF-8.
    let wide = format!("a{}", "é".repeat(300));
    assert_eq!(redactor().safe_identity(&wide).len(), 511);
}
