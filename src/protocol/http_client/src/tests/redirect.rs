use gufo_testing::{Server, reply};

use super::{get, run};
use crate::Request;
use crate::error::Error;
use crate::redirect::{normalize, resolve};

#[test]
fn location_resolves_by_rfc_3986() {
    // RFC 3986 section 5.4.1, plus the fragment drop and curl's root path.
    let base = "http://a/b/c/d;p?q";
    for (location, expected) in [
        ("g", "http://a/b/c/g"),
        ("./g", "http://a/b/c/g"),
        ("g/", "http://a/b/c/g/"),
        ("/g", "http://a/g"),
        ("//g", "http://g/"),
        ("?y", "http://a/b/c/d;p?y"),
        ("g?y", "http://a/b/c/g?y"),
        ("#s", "http://a/b/c/d;p?q"),
        ("g#s", "http://a/b/c/g"),
        ("g?y#s", "http://a/b/c/g?y"),
        (";x", "http://a/b/c/;x"),
        ("g;x?y#s", "http://a/b/c/g;x?y"),
        (".", "http://a/b/c/"),
        ("./", "http://a/b/c/"),
        ("..", "http://a/b/"),
        ("../g", "http://a/b/g"),
        ("../..", "http://a/"),
        ("../../g", "http://a/g"),
        ("../../../g", "http://a/g"),
        ("/./g", "http://a/g"),
        ("g/../h", "http://a/b/c/h"),
        ("HTTPS://B:8443/x/../y", "https://B:8443/y"),
        ("//h:1", "http://h:1/"),
        // curl's encoding: %20 in the path, + in the query, upper-case escapes.
        ("/p q/%2f|{}?a b&c=%2f+|{}", "http://a/p%20q/%2F|{}?a+b&c=%2F+|{}"),
        ("/\u{e9}\x01<`>?\"", "http://a/%C3%A9%01%3C%60%3E?%22"),
        ("/100%", "http://a/100%"),
    ] {
        assert_eq!(
            resolve(base, location.as_bytes(), false).as_deref(),
            Ok(expected),
            "{location}"
        );
    }
    for refused in ["ftp://a/", "g:h", "http://u@h/", "http:/x", "//", "http://"] {
        assert_eq!(
            resolve(base, refused.as_bytes(), false),
            Err(Error::RedirectRefused),
            "{refused}"
        );
    }
    assert_eq!(resolve("https://a/", b"http://b/", true), Err(Error::RedirectRefused));
    assert_eq!(resolve("https://a/", b"//b/", true).as_deref(), Ok("https://b/"));
    assert_eq!(normalize("HTTPS://h/a/./b/../c d#f", true).as_deref(), Ok("https://h/a/c%20d"));
    assert_eq!(normalize("http://h", false).as_deref(), Ok("http://h/"));
    for invalid in ["h/x", "ftp://h/", "http://u:p@h/", "http:///x"] {
        assert_eq!(normalize(invalid, false), Err(Error::InvalidRequest), "{invalid}");
    }
}

/// `/to<status>/<location>` redirects there, `/hop/<n>` counts down to 0,
/// and anything unlisted answers 200 with `ok:<path>`.
fn origin() -> Server {
    Server::new(|request| {
        let path = request.target.as_str();
        let to = |status, location: &str| reply(status, &[("Location", location)], "");
        if let Some((status, location)) = path.strip_prefix("/to").and_then(|r| r.split_once('/')) {
            return to(status.parse().unwrap(), location);
        }
        if let Some(n) = path.strip_prefix("/hop/").and_then(|n| n.parse::<u32>().ok())
            && n > 0
        {
            return to(302, &format!("/hop/{}", n - 1));
        }
        match path {
            "/bare" => reply(302, &[], ""),
            "/empty" => to(302, ""),
            "/dup" => reply(302, &[("Location", "/a"), ("Location", "/a")], ""),
            "/conflict" => reply(302, &[("Location", "/a"), ("Location", "/b")], ""),
            "/big" => reply(302, &[("Location", "/done")], "x".repeat(100)),
            "/weird" => to(302, "/p q/%2f|{}?a b&c=%2f+|{}"),
            "/abort" => reply(200, &[("X-Abort", "1")], "x"),
            _ => reply(200, &[], format!("ok:{path}")),
        }
    })
}

fn follow(url: &str, max_redirects: u32) -> (Result<u16, Error>, String) {
    let request = Request { max_redirects, max_body_bytes: 64, ..get(url) };
    let (result, body, _) = run(&request, &[]);
    (result, String::from_utf8(body).unwrap())
}

#[test]
fn redirects_follow_any_3xx_with_a_location() {
    let a = origin();
    let base = a.url();
    for status in [300, 301, 302, 303, 304, 305, 306, 307, 308, 399] {
        assert_eq!(follow(&format!("{base}/to{status}//done"), 1), (Ok(200), "ok:/done".into()));
    }
    for (path, expected) in [
        ("/bare", Ok(302)),
        ("/empty", Ok(302)),
        ("/dup", Ok(200)),
        ("/conflict", Err(Error::ProtocolError)),
        ("/big", Ok(200)),
        ("/hop/3", Ok(200)),
    ] {
        assert_eq!(follow(&format!("{base}{path}"), 3).0, expected, "{path}");
    }
    assert_eq!(follow(&format!("{base}/hop/4"), 3).0, Err(Error::TooManyRedirects));
    assert_eq!(follow(&format!("{base}/hop/1"), 0), (Ok(302), String::new()));
    let weird = run(&Request { max_redirects: 1, ..get(&format!("{base}/weird")) }, &[]);
    assert_eq!((weird.0, weird.2), (Ok(200), format!("{base}/p%20q/%2F|{{}}?a+b&c=%2F+|{{}}")));
    let last = a.take_requests().pop().unwrap();
    assert_eq!(last.target, "/p%20q/%2F|{}?a+b&c=%2F+|{}");
    let abort = run(&Request { max_redirects: 1, ..get(&format!("{base}/to302//abort")) }, &[]);
    assert_eq!((abort.0, abort.1.len()), (Err(Error::Aborted), 0));
    let post = Request { method: crate::Method::Post, max_redirects: 1, ..get(&base) };
    assert_eq!(run(&post, &[]).0, Err(Error::InvalidRequest));
    let https_only = Request { https_only: true, ..get(&base) };
    assert_eq!(run(&https_only, &[]).0, Err(Error::InvalidRequest));
}

#[test]
fn authorization_stays_with_the_first_origin() {
    let (a, b) = (origin(), origin());
    let headers: &[(&[u8], &[u8])] = &[(b"Authorization", b"Bearer t")];
    let back = format!("http://127.0.0.1:{}/done", a.port);
    let chain =
        format!("http://127.0.0.1:{}/to302/http://127.0.0.1:{}/to302/{back}", a.port, b.port);
    let request = Request { headers, max_redirects: 5, ..get(&chain) };
    assert_eq!(run(&request, &[]).0, Ok(200));
    let sent = |origin: &Server| -> Vec<bool> {
        let requests = origin.take_requests();
        requests.iter().map(|r| r.header("authorization") == Some("Bearer t")).collect()
    };
    assert_eq!((sent(&a), sent(&b)), (vec![true, true], vec![false]));
    let c = origin();
    let host = format!(
        "http://127.0.0.1:{}/to302/http://LOCALHOST:{}/to302/http://localhost:{0}/x",
        c.port, c.port
    );
    let request = Request { headers, max_redirects: 5, ..get(&host) };
    assert_eq!(run(&request, &[]).0, Ok(200));
    assert_eq!(sent(&c), [true, false, false]);
    let d = origin();
    let case = format!("http://LOCALHOST:{}/to302/http://localhost:{0}/x", d.port);
    let request = Request { headers, max_redirects: 5, ..get(&case) };
    assert_eq!(run(&request, &[]).0, Ok(200));
    assert_eq!(sent(&d), [true, true]);
}
