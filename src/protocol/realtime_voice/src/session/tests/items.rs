use super::*;

const ALL: ItemFeatures = ItemFeatures { images: true, system_messages: true, consumed: true };

fn open(duplex_ready: Option<bool>, item_features: ItemFeatures) -> (Session, FakeHost) {
    let session = Session::new("items".into(), "voice".into());
    let host = FakeHost { duplex_ready, item_features, ..FakeHost::default() };
    session.configure_duplex(&host);
    session.configure_items(&host);
    (session, host)
}

/// Sends `event`; returns the types of the events it caused.
fn send(session: &Session, host: &mut FakeHost, event: &str, audio_open: bool) -> Vec<String> {
    host.events.clear();
    assert_eq!(session.handle_client_event(event.as_bytes(), audio_open, host), Ok(false));
    event_types(host)
}

fn message(id: &str, role: &str, content: &str) -> String {
    format!(
        r#"{{"type":"conversation.item.create","event_id":"e1","item":{{"type":"message","id":"{id}","role":"{role}","content":[{content}]}}}}"#
    )
}

fn consumed(session: &Session, host: &mut FakeHost, ids: &[&str]) -> Vec<String> {
    host.events.clear();
    host.read = ids.iter().map(|id| (*id).to_string()).collect();
    assert_eq!(session.report_consumed(host), Ok(()));
    host.events
        .iter()
        .map(|event| {
            assert_eq!(event_type(event), "conversation.item.consumed");
            let event = parse_value(event.as_bytes(), Limits::NONE).unwrap();
            member_str(event.as_object().unwrap(), "item_id").to_string()
        })
        .collect()
}

#[test]
fn features_are_advertised_only_when_the_provider_has_one() {
    let (session, _) = open(Some(false), ItemFeatures::default());
    assert!(!session.session_created().contains("item_features"));
    let (session, mut host) = open(None, ItemFeatures { images: true, ..Default::default() });
    let expected = r#""item_features":{"images":true,"system_messages":false,"consumed":false}"#;
    assert!(session.session_created().contains(expected));
    let update = r#"{"type":"session.update","session":{"instructions":"hello"}}"#;
    assert_eq!(send(&session, &mut host, update, false), ["session.updated"]);
    assert!(host.events[0].contains(expected));
}

#[test]
fn messages_keep_their_parts_in_order_and_the_echo_leaves_pictures_out() {
    let (session, mut host) = open(Some(false), ALL);
    let content = r#"{"type":"input_text","text":"a"},{"type":"input_image","image_url":"data:image/png;base64,AQID","detail":"low"},{"type":"input_text","text":"b"}"#;
    let sent = message("m", "user", content);
    assert_eq!(send(&session, &mut host, &sent, true), ["conversation.item.created"]);
    assert!(host.events[0].contains(r#"{"type":"input_image","detail":"low"}"#));
    assert!(!host.events[0].contains("AQID"));
    let expected = Item {
        id: "m".into(),
        role: Role::User,
        call_id: String::new(),
        parts: vec![
            Part::Text("a".into()),
            Part::Image { file: vec![1, 2, 3], detail: ImageDetail::Low },
            Part::Text("b".into()),
        ],
    };
    assert_eq!(host.items, [expected]);
}

#[test]
fn picture_detail_maps_to_three_levels() {
    for (detail, expected) in [
        ("", ImageDetail::Auto),
        (r#","detail":null"#, ImageDetail::Auto),
        (r#","detail":"auto""#, ImageDetail::Auto),
        (r#","detail":"low""#, ImageDetail::Low),
        (r#","detail":"high""#, ImageDetail::High),
        (r#","detail":"original""#, ImageDetail::High),
    ] {
        let (session, mut host) = open(Some(false), ALL);
        let part = format!(
            r#"{{"type":"input_image","image_url":"data:image/webp;name=a.webp;BASE64,AQID"{detail}}}"#
        );
        send(&session, &mut host, &message("m", "user", &part), false);
        assert_eq!(host.items[0].parts, [Part::Image { file: vec![1, 2, 3], detail: expected }]);
    }
}

#[test]
fn bad_pictures_are_refused_before_the_provider_sees_the_item() {
    let (session, mut host) = open(Some(false), ALL);
    let url = |url: &str| format!(r#"{{"type":"input_image","image_url":"{url}"}}"#);
    let png = "data:image/png;base64,";
    // One byte over what the pictures of a message may hold together.
    let half = url(&format!("{png}{}", "A".repeat((3 << 20) / 6 * 4)));
    let over = format!("{half},{half},{}", url(&format!("{png}AA==")));
    for (part, reason) in [
        (url("https://example.com/a.png"), "data URL"),
        (url("file:///tmp/a.png"), "data URL"),
        (url("DATA:image/png;base64,AQID"), "data URL"),
        (url(""), "data URL"),
        (r#"{"type":"input_image"}"#.into(), "data URL"),
        (r#"{"type":"input_image","image_url":{"url":"data:,"}}"#.into(), "data URL"),
        (url("data:image/gif;base64,AQID"), "PNG, JPEG or WebP"),
        (url("data:image/png,AQID"), "base64-encoded"),
        (url("data:image/png;base64"), "data URL"),
        (url(png), "valid base64"),
        (url(&format!("{png}AQ=D")), "valid base64"),
        (url(&format!("{png}AQI")), "valid base64"),
        (url(&format!("{png}AQ!D")), "valid base64"),
        (over, "3 MiB"),
        (
            r#"{"type":"input_image","image_url":"data:image/png;base64,AQID","detail":6}"#.into(),
            "detail must be",
        ),
        (
            r#"{"type":"input_image","image_url":"data:image/png;base64,AQID","file_id":"f"}"#
                .into(),
            "file_id",
        ),
    ] {
        assert_eq!(send(&session, &mut host, &message("m", "user", &part), false), ["error"]);
        assert!(host.events[0].contains(reason), "{reason}: {}", host.events[0]);
        assert!(host.events[0].contains(r#""event_id":"e1""#));
    }
    assert!(host.items.is_empty());
}

#[test]
fn a_refused_item_can_be_sent_again_and_is_reported_once() {
    let (session, mut host) = open(Some(false), ALL);
    let sent = message("m", "user", r#"{"type":"input_text","text":"a"}"#);
    host.refuse_items = true;
    assert_eq!(send(&session, &mut host, &sent, false), ["error"]);
    assert!(host.events[0].contains("no room"));
    assert!(consumed(&session, &mut host, &["m"]).is_empty());
    host.refuse_items = false;
    assert_eq!(send(&session, &mut host, &sent, false), ["conversation.item.created"]);
    // Another unread item cannot take its ID.
    assert_eq!(send(&session, &mut host, &sent, false), ["error"]);
    assert!(host.events[0].contains("already exists"));
    assert_eq!(host.items.len(), 1);
    assert_eq!(consumed(&session, &mut host, &["unknown", "m", "m"]), ["m"]);
    assert!(consumed(&session, &mut host, &["m"]).is_empty());
}

#[test]
fn unread_items_outlive_cancel_and_clear_but_not_deletion() {
    let (session, mut host) = open(Some(false), ALL);
    for id in ["a", "b"] {
        send(&session, &mut host, &message(id, "user", r#"{"type":"input_text"}"#), false);
    }
    send(&session, &mut host, r#"{"type":"response.cancel"}"#, true);
    send(&session, &mut host, r#"{"type":"input_audio_buffer.clear"}"#, true);
    let delete = r#"{"type":"conversation.item.delete","item_id":"b"}"#;
    assert_eq!(send(&session, &mut host, delete, false), ["conversation.item.deleted"]);
    assert_eq!(consumed(&session, &mut host, &["a", "b"]), ["a"]);
}

#[test]
fn system_items_are_messages_only_when_supported() {
    let note = message("s", "system", r#"{"type":"input_text","text":"Job done."}"#);
    let images = ItemFeatures { images: true, ..Default::default() };
    for features in [ItemFeatures::default(), images] {
        let (session, mut host) = open(None, features);
        assert_eq!(send(&session, &mut host, &note, true), ["conversation.item.created"]);
        send(&session, &mut host, r#"{"type":"input_audio_buffer.clear"}"#, true);
        assert_eq!(host.configured[0].instructions, "Job done.");
        assert!(host.items.is_empty());
    }
    let (session, mut host) = open(None, ALL);
    // A message cannot land inside a user turn.
    assert_eq!(send(&session, &mut host, &note, true), ["error"]);
    assert_eq!(send(&session, &mut host, &note, false), ["conversation.item.created"]);
    assert!(host.configured.is_empty());
    assert_eq!(host.items[0].role, Role::System);
    assert_eq!(host.items[0].parts, [Part::Text("Job done.".into())]);
    let picture = r#"{"type":"input_image","image_url":"data:image/png;base64,AQID"}"#;
    let pictured = message("p", "system", picture);
    assert_eq!(send(&session, &mut host, &pictured, false), ["error"]);
}

#[test]
fn turn_based_results_stay_a_batch_ahead_of_the_next_message() {
    let (session, mut host) = open(None, ALL);
    let result = r#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"c","output":"ok"}}"#;
    assert_eq!(send(&session, &mut host, result, false), ["conversation.item.created"]);
    assert!(host.items.is_empty() && host.tool_outputs.is_empty());
    let note = message("s", "system", r#"{"type":"input_text","text":"Job done."}"#);
    send(&session, &mut host, &note, false);
    assert_eq!(host.tool_outputs, [["ok".to_string()]]);
    assert_eq!(host.items.len(), 1);
    // Speech and pictures do not mix in one message.
    let mixed = r#"{"type":"input_audio","audio":"AAA="},{"type":"input_image","image_url":"data:image/png;base64,AQID"}"#;
    assert_eq!(send(&session, &mut host, &message("m", "user", mixed), false), ["error"]);
}

#[test]
fn without_images_a_picture_part_is_still_unsupported() {
    let (session, mut host) = open(Some(false), ItemFeatures::default());
    let picture = r#"{"type":"input_image","image_url":"data:image/png;base64,AQID"}"#;
    assert_eq!(send(&session, &mut host, &message("m", "user", picture), false), ["error"]);
    assert!(host.events[0].contains("unsupported content part field: image_url"));
    assert!(consumed(&session, &mut host, &["m"]).is_empty());
}
