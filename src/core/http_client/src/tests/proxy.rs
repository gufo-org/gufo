use super::{CA, env};
use crate::error::Error;
use crate::proxy::{no_proxy, select};
use crate::tls;

/// The proxy URI and auth `select` picks, or the error name.
fn proxy_for(scheme: &str, host: &str, pairs: &[(&str, &str)]) -> String {
    match select(scheme, host, &env(pairs)) {
        Ok(Some(proxy)) => {
            let auth = proxy.auth.map(|auth| format!(" {}", auth.to_str().unwrap()));
            let socks = proxy.socks.map(|socks| format!(" {} {:?}", socks.remote_dns, socks.login));
            format!("{}{}{}", proxy.uri, auth.unwrap_or_default(), socks.unwrap_or_default())
        }
        Ok(None) => "direct".into(),
        Err(error) => error.to_string(),
    }
}

#[test]
fn proxy_lookup_follows_curl() {
    let p = "http://p:1/";
    assert_eq!(proxy_for("http", "h", &[("http_proxy", "p:1")]), p);
    assert_eq!(proxy_for("http", "h", &[("HTTP_PROXY", "p:1")]), "direct");
    assert_eq!(proxy_for("https", "h", &[("HTTPS_PROXY", "p:1")]), p);
    assert_eq!(proxy_for("https", "h", &[("https_proxy", "p:1"), ("HTTPS_PROXY", "q:2")]), p);
    assert_eq!(proxy_for("http", "h", &[("all_proxy", "p:1"), ("ALL_PROXY", "q:2")]), p);
    assert_eq!(proxy_for("http", "h", &[("http_proxy", ""), ("ALL_PROXY", "p:1")]), p);
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "p:1"), ("no_proxy", "h"), ("NO_PROXY", "x")]),
        "direct"
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "p:1"), ("no_proxy", ""), ("NO_PROXY", "h")]),
        "direct"
    );
    assert_eq!(proxy_for("http", "h", &[("http_proxy", "HTTP://p")]), "http://p:1080/");
    assert_eq!(proxy_for("http", "h", &[("http_proxy", "u:p@p:1")]), "http://p:1/ Basic dTpw");
    assert_eq!(proxy_for("http", "h", &[("http_proxy", "u@p:1")]), "http://p:1/ Basic dTo=");
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "u%40x:a%3Ab@p:1")]),
        "http://p:1/ Basic dUB4OmE6Yg=="
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "SOCKS5://p")]),
        "socks5://p:1080/ false None"
    );
    assert_eq!(
        proxy_for("https", "h", &[("ALL_PROXY", "socks5h://u%40x:a@p:1")]),
        r#"socks5h://p:1/ true Some(("u@x", "a"))"#
    );
    for refused in ["socks4://p:1", "socks4a://p", "https://p", "ftp://p", "http://", "socks5://"] {
        assert_eq!(
            proxy_for("http", "h", &[("http_proxy", refused)]),
            "proxy_unsupported",
            "{refused}"
        );
    }
}

#[test]
fn no_proxy_matches_curl() {
    let cases = [
        ("h.example.com", "*", true),
        ("h.example.com", "*, x", false),
        ("h.example.com", "example.com", true),
        ("h.example.com", ".example.com", true),
        ("h.example.com", "EXAMPLE.COM.", true),
        ("example.com", ".example.com", true),
        ("h.example.com", "ample.com", false),
        ("example.com.", "example.com", true),
        ("h.example.com", "x, ,,  example.com", true),
        ("h.example.com", "x example.com", false),
        ("h.example.com", "", false),
        ("", "*", false),
        ("127.0.0.1", "127.0.0.1", true),
        ("127.0.0.1", "127.0.0.0/8", true),
        ("127.0.0.1", "127.0.0.0/0", false),
        ("127.0.0.1", "127.0.0.0/33", false),
        ("127.0.0.1", "127.0.0.1/", false),
        ("127.0.0.1", "127.0.0.1/x", false),
        ("127.0.0.1", "127.0.0.0/8x", false),
        ("127.0.0.1", "127.0.0.0/+8", false),
        ("127.0.0.1", "10.0.0.0/8, 127.0.0.1/32", true),
        ("127.0.0.1", "0.0.1", false),
        ("[::1]", "::1", true),
        ("[::1]", "::/64", true),
        ("[::1]", "[::1]", false),
        ("[fe80::1]", "fe80::/10", true),
        ("[2001:db8::1]", "2001:db9::/32", false),
        ("[::1", "::1", false),
    ];
    for (host, list, expected) in cases {
        assert_eq!(no_proxy(host, list), expected, "{host} in {list:?}");
    }
}

#[test]
fn roots_come_from_nix_ssl_cert_file_alone() {
    let dir = std::env::temp_dir().join(format!("gufo-http-client-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ca = dir.join("ca.pem");
    std::fs::write(&ca, CA).unwrap();
    let ca = ca.to_str().unwrap();
    assert!(
        tls::config(&env(&[("NIX_SSL_CERT_FILE", ca), ("SSL_CERT_FILE", "/nonexistent")])).is_ok()
    );
    for file in ["/nonexistent", "/dev/null"] {
        let result = tls::config(&env(&[("NIX_SSL_CERT_FILE", file), ("SSL_CERT_FILE", ca)]));
        assert_eq!(result.err(), Some(Error::TlsRootsUnavailable), "{file}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
