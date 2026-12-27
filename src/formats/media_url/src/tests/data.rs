use super::{read, refused};
use crate::Kind;

const DATA: &[u8] = &[1, 2, 3];

#[test]
fn each_kind_has_its_media_types() {
    for (kind, media) in [
        (Kind::Image, &["image/png", "image/jpeg", "image/jpg", "image/webp"][..]),
        (
            Kind::Audio,
            &["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/flac", "audio/ogg"],
        ),
        (Kind::Video, &["video/mp4", "video/webm", "video/x-matroska", "video/quicktime"]),
    ] {
        for media in media {
            for header in [
                format!("{media};base64"),
                format!("{media};BASE64"),
                format!("{media};name=a.b;base64").to_uppercase(),
            ] {
                let url = format!("data:{header},AQID");
                assert_eq!(read(kind, &url, 8), (Ok(DATA.to_vec()), 5), "{url}");
            }
            for other in [Kind::Image, Kind::Audio, Kind::Video] {
                let accepted = read(other, format!("data:{media};base64,AQID"), 8).0.is_ok();
                assert_eq!(accepted, other == kind, "{media} as {other:?}");
            }
        }
    }
}

#[test]
fn a_header_is_checked_from_its_length_to_its_type() {
    refused("data:", "image data URL has no data");
    refused("data:image/png;base64", "image data URL has no data");
    refused("data:image/png,AQID", "image data URL must be base64-encoded");
    refused("data:image/png;base64;x=1,AQID", "image data URL must be base64-encoded");
    refused("data:,AQID", "image data URL must be base64-encoded");
    // The comma may be at 256, counted from the start of the URL.
    let url = |comma: usize| {
        format!("{:Q<width$};base64,AQID", "data:image/png;n=", width = comma - ";base64".len())
    };
    assert_eq!(read(Kind::Image, url(256), 8), (Ok(DATA.to_vec()), 5));
    refused(url(257), "image data URL has no data");
}

#[test]
fn a_refused_type_is_quoted_for_images_only() {
    let quoted = |media: &str| {
        let message = "is not supported; use PNG, JPEG or WebP";
        (Err(format!("image data URL type \"{media}\" {message}")), 8)
    };
    for (header, media) in [("IMAGE/GIF;a=b", "image/gif"), ("", ""), ("audio/wav", "audio/wav")] {
        assert_eq!(read(Kind::Image, format!("data:{header};base64,AQID"), 8), quoted(media));
    }
    // Any bytes, unchanged.
    let mut budget = super::budget(8);
    let result = crate::read(Kind::Image, b"data:\xff\0;base64,AQID", &mut budget);
    let Err(crate::Error::Invalid(message)) = result else { panic!("{result:?}") };
    assert_eq!(
        &message[..],
        b"image data URL type \"\xff\0\" is not supported; use PNG, JPEG or WebP"
    );
    for kind in [Kind::Audio, Kind::Video] {
        let result = read(kind, "data:image/gif;base64,AQID", 8);
        assert_eq!(result, (Err("unsupported media data URL type".into()), 8));
    }
}

#[test]
fn base64_is_strict() {
    for (text, expected) in [
        ("", "invalid or oversized base64 image"),
        ("AAA", "invalid or oversized base64 image"),
        ("AQID\n", "invalid or oversized base64 image"),
        ("AAAA=", "invalid or oversized base64 image"),
        ("=", "request image byte budget exceeded"),
        ("==", "request image byte budget exceeded"),
        ("A===", "invalid base64 image padding"),
        ("AA==AAAA", "invalid base64 image padding"),
        ("AA=A", "invalid base64 image character"),
        ("A-_A", "invalid base64 image character"),
        ("AB==", "noncanonical base64 image"),
        ("AQJ=", "noncanonical base64 image"),
    ] {
        let url = format!("data:image/png;base64,{text}");
        assert_eq!(read(Kind::Image, url, 64), (Err(expected.into()), 64), "{text:?}");
        // Audio and video may leave out the header.
        for kind in [Kind::Audio, Kind::Video] {
            assert_eq!(read(kind, text, 64), (Err(expected.into()), 64), "{text:?}");
        }
    }
    for kind in [Kind::Audio, Kind::Video] {
        assert_eq!(read(kind, "AQID", 8), (Ok(DATA.to_vec()), 5));
        let result = read(kind, "/etc/passwd", 64);
        assert_eq!(result, (Err("invalid or oversized base64 image".into()), 64));
    }
}

#[test]
fn the_decoded_size_must_fit_the_budget() {
    let url = |text: &str| format!("data:image/png;base64,{text}");
    for (text, size) in [("AQID", 3), ("AQI=", 2), ("AQ==", 1), ("AQIDBAU=", 5)] {
        assert_eq!(read(Kind::Image, url(text), size), (Ok((1..=size as u8).collect()), 0));
        if size > 1 {
            let expected = (Err("request image byte budget exceeded".into()), size - 1);
            assert_eq!(read(Kind::Image, url(text), size - 1), expected);
        }
    }
    // One budget serves every URL of a request.
    let mut budget = super::budget(6);
    for _ in 0..2 {
        assert!(crate::read(Kind::Image, url("AQID").as_bytes(), &mut budget).is_ok());
    }
    assert!(crate::read(Kind::Image, url("AQID").as_bytes(), &mut budget).is_err());
    assert_eq!(budget.remaining_bytes, 0);
}
