use super::*;

#[test]
fn continuous_duplex_rejects_turns_and_bad_audio_without_losing_input() {
    let session = Session::new("duplex".into(), "voice".into());
    let mut host = FakeHost { duplex_ready: Some(false), ..FakeHost::default() };
    for message in [
        r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad"}}}}}"#,
        r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{}}}}}"#,
        r#"{"type":"input_audio_buffer.commit"}"#,
        r#"{"type":"response.create"}"#,
        r#"{"type":"conversation.item.create","item":{"type":"message","role":"user"}}"#,
    ] {
        assert_eq!(session.handle_client_event(message.as_bytes(), false, &mut host), Ok(false));
        assert_eq!(event_types(&host), ["error"]);
        assert!(host.events[0].contains("continuous duplex"));
        host.events.clear();
    }
    assert!(host.vad_updates.is_empty());
    assert!(host.configured.is_empty());
    let update = br#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":null}}}}"#;
    assert_eq!(session.handle_client_event(update, false, &mut host), Ok(false));
    assert_eq!(event_types(&host), ["session.updated"]);
    let append = append_event(4800);
    assert_eq!(session.handle_client_event(append.as_bytes(), false, &mut host), Ok(false));
    let bad = br#"{"type":"input_audio_buffer.append","audio":"AQ==","event_id":"odd"}"#;
    assert_eq!(session.handle_client_event(bad, true, &mut host), Ok(false));
    assert_eq!(event_types(&host), ["session.updated", "error"]);
    assert!(host.events[1].contains("odd"));
    assert_eq!(host.audio_bytes, 4800);
    assert_eq!(session.handle_client_event(append.as_bytes(), true, &mut host), Ok(false));
    assert_eq!(host.audio_bytes, 9600);
    assert_eq!(host.committed_calls, 0);
}

#[test]
fn continuous_duplex_responds_without_commits() {
    let session = Session::new("duplex".into(), "voice".into());
    let mut host = FakeHost { duplex_ready: Some(false), ..FakeHost::default() };
    let append = append_event(4800);
    assert!(host.events.is_empty());
    assert_eq!(session.handle_client_event(append.as_bytes(), false, &mut host), Ok(false));
    host.duplex_ready = Some(true);
    assert_eq!(session.handle_client_event(append.as_bytes(), true, &mut host), Ok(true));
    let mut send = |event: &str| host.send_event(event);
    session.response_start(&mut send).unwrap();
    session.response_audio(&[0, 0], &mut send).unwrap();
    session
        .response_finish(
            &ResponseOutcome {
                ok: true,
                cancelled: false,
                incomplete: false,
                input_tokens: 1,
                output_tokens: 1,
                calls: Vec::new(),
                failure: String::new(),
            },
            &mut send,
        )
        .unwrap();
    assert!(host.events.iter().any(|e| event_type(e) == "response.output_audio.delta"));
    host.duplex_ready = Some(false);
    assert_eq!(session.handle_client_event(append.as_bytes(), false, &mut host), Ok(false));
    assert_eq!(host.committed_calls, 0);
    assert_eq!(host.audio_bytes, 14400);
    assert_eq!(session.state.lock().unwrap().turn_samples, 0);
}
