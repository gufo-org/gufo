mod address;
mod data;
mod download;
mod ffi;

use crate::{Budget, Error, GUFO_MEDIA_URL_MAX_BYTES, Kind};

const KINDS: [Kind; 3] = [Kind::Image, Kind::Audio, Kind::Video];

fn budget(remaining_bytes: usize) -> Budget {
    Budget { accepts_images: true, remaining_bytes, remaining_ms: 10_000 }
}

/// The result, with a failure's text, and the bytes left.
fn outcome(result: Result<Vec<u8>, Error>, budget: &Budget) -> (Result<Vec<u8>, String>, usize) {
    let text = |error| match error {
        Error::Invalid(message) => String::from_utf8_lossy(&message).into_owned(),
        other => format!("{other:?}"),
    };
    (result.map_err(text), budget.remaining_bytes)
}

fn read(kind: Kind, url: impl AsRef<[u8]>, bytes: usize) -> (Result<Vec<u8>, String>, usize) {
    let mut budget = budget(bytes);
    let result = crate::read(kind, url.as_ref(), &mut budget);
    outcome(result, &budget)
}

/// Every kind refuses `url` with `message` and keeps the budget.
#[track_caller]
fn refused(url: impl AsRef<[u8]>, message: &str) {
    for kind in KINDS {
        assert_eq!(read(kind, url.as_ref(), 64), (Err(message.into()), 64), "{kind:?}");
    }
}

#[test]
fn the_budget_is_checked_before_the_url() {
    const SPENT: &str = "request image byte or time budget exceeded";
    for url in ["", "data:image/png;base64,AQID", "ftp://x", "https://127.0.0.1:1/"] {
        for kind in KINDS {
            for (accepts_images, remaining_bytes, remaining_ms, expected) in [
                (false, 0, 0, "model does not support image input"),
                (false, 64, 1000, "model does not support image input"),
                (true, 0, 1000, SPENT),
                (true, 64, 0, SPENT),
                (true, 64, -1, SPENT),
                (true, 64, i64::MIN, SPENT),
            ] {
                let mut budget = Budget { accepts_images, remaining_bytes, remaining_ms };
                let result = crate::read(kind, url.as_bytes(), &mut budget);
                assert_eq!(outcome(result, &budget), (Err(expected.into()), remaining_bytes));
            }
        }
    }
}

#[test]
fn only_https_is_downloaded() {
    const HTTPS: &str = "image URL must use HTTPS or a base64 data URL";
    for url in ["http://127.0.0.1:1/", "file:///tmp/image.png", "file:"] {
        refused(url, HTTPS);
    }
    for url in ["", "/etc/passwd", "ftp://x", "HTTPS://127.0.0.1:1/", "DATA:image/png;base64,AQID"]
    {
        assert_eq!(read(Kind::Image, url, 64), (Err(HTTPS.into()), 64), "{url}");
    }
    let long = |len| format!("{:a<len$}", "https://127.0.0.1:1/");
    refused(long(8193), HTTPS);
    refused(long(8192), "cannot download image within size/time limits");
}

#[test]
fn a_url_yields_at_most_the_limit() {
    // One byte over the limit, in a text of the longest length.
    let url = format!("data:image/png;base64,{}", "A".repeat(27_962_028));
    let much = 4 * GUFO_MEDIA_URL_MAX_BYTES;
    let (result, left) = read(Kind::Image, &url, much);
    assert_eq!((result.unwrap_err().as_str(), left), ("image exceeds encoded byte limit", much));
    let (result, left) = read(Kind::Image, format!("{}=", &url[..url.len() - 1]), much);
    assert_eq!((result.unwrap().len(), left), (20 << 20, 3 * GUFO_MEDIA_URL_MAX_BYTES));
    let (result, left) = read(Kind::Image, url + "AAAA", much);
    assert_eq!((result.unwrap_err().as_str(), left), ("invalid or oversized base64 image", much));
}
