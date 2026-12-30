use super::*;

fn start(session: &Session, host: &mut FakeHost) -> String {
    host.duplex_ready = Some(true);
    assert_eq!(session.handle_client_event(append_event(3840).as_bytes(), true, host), Ok(true));
    session.response_start(&mut |event| host.send_event(event)).unwrap().1
}

fn unit(turn: Turn) -> ResponseOutcome {
    ResponseOutcome { ok: true, turn, input_tokens: 3, output_tokens: 2, ..Default::default() }
}

fn call(id: &str) -> FunctionCall {
    FunctionCall { name: "check".into(), arguments: "{}".into(), call_id: id.into() }
}

#[test]
fn continuous_units_share_response_item_transcript_and_usage() {
    let session = Session::new("stream".into(), "voice".into());
    let mut host = FakeHost { duplex_ready: Some(true), ..FakeHost::default() };
    session.configure_duplex(&host);
    let id = start(&session, &mut host);
    {
        let mut send = |e: &str| host.send_event(e);
        session.response_text("Two", &mut send).unwrap();
        session.response_audio(&[1, 0], &mut send).unwrap();
        session.response_finish(&unit(Turn::Continues), &mut send).unwrap();
    }
    assert!(session.has_response());
    assert!(!event_types(&host).iter().any(|e| e.ends_with(".done")));
    // A listening gap alone is no turn boundary.
    host.duplex_ready = Some(false);
    assert_eq!(
        session.handle_client_event(append_event(960).as_bytes(), true, &mut host),
        Ok(false)
    );
    assert_eq!(start(&session, &mut host), id);
    let mut send = |e: &str| host.send_event(e);
    session.response_text(" words.", &mut send).unwrap();
    session.response_audio(&[2, 0], &mut send).unwrap();
    session.response_finish(&unit(Turn::Ended), &mut send).unwrap();
    assert!(!session.has_response());
    assert_eq!(
        event_types(&host),
        [
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_audio_transcript.delta",
            "response.output_audio.delta",
            "response.output_audio_transcript.delta",
            "response.output_audio.delta",
            "response.output_audio.done",
            "response.output_audio_transcript.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.done"
        ]
    );
    for event in &host.events {
        assert!(event.contains(&id));
        if event_type(event).ends_with(".delta") {
            assert!(event.contains(r#""item_id":"item_stream_1""#));
        }
    }
    let done = host.events.last().unwrap();
    assert!(done.contains(r#""transcript":"Two words.""#));
    assert!(done.contains(r#""input_tokens":6,"output_tokens":4,"total_tokens":10"#));
    assert_ne!(start(&session, &mut host), id);
}

#[test]
fn provider_can_yield_without_more_audio() {
    let session = Session::new("yield".into(), "voice".into());
    let mut host = FakeHost::default();
    let id = start(&session, &mut host);
    let mut send = |e: &str| host.send_event(e);
    session.response_audio(&[1, 0], &mut send).unwrap();
    session.response_finish(&unit(Turn::Continues), &mut send).unwrap();
    assert_eq!(start(&session, &mut host), id);
    session.response_finish(&unit(Turn::Yielded), &mut |e| host.send_event(e)).unwrap();
    assert!(!session.has_response());
    let done = host.events.last().unwrap();
    assert_eq!(event_type(done), "response.done");
    assert!(done.contains(r#""status":"cancelled""#));
    assert!(done.contains(r#""reason":"turn_detected""#));
    assert!(done.contains(r#""status":"incomplete""#));
}

#[test]
fn a_yield_after_the_turn_ended_reaches_the_client() {
    let session = Session::new("late".into(), "voice".into());
    let mut host = FakeHost::default();
    start(&session, &mut host);
    session.response_finish(&unit(Turn::Ended), &mut |e| host.send_event(e)).unwrap();
    host.events.clear();
    start(&session, &mut host);
    session.response_finish(&unit(Turn::Yielded), &mut |e| host.send_event(e)).unwrap();
    assert_eq!(event_types(&host), ["response.created", "response.done"]);
    assert!(host.events[1].contains(r#""reason":"turn_detected""#));
    assert!(host.events[1].contains(r#""output":[]"#));
}

#[test]
fn a_yield_stops_speech_and_still_publishes_its_calls() {
    let session = Session::new("yield".into(), "voice".into());
    let mut host = FakeHost::default();
    start(&session, &mut host);
    session.response_audio(&[1, 0], &mut |e| host.send_event(e)).unwrap();
    session.response_finish(&unit(Turn::Continues), &mut |e| host.send_event(e)).unwrap();
    // The user cuts in with a request. The model gives up the floor and
    // calls a tool in the same unit.
    start(&session, &mut host);
    let mut last = unit(Turn::Yielded);
    last.calls.push(call("lookup"));
    session.response_finish(&last, &mut |e| host.send_event(e)).unwrap();
    assert!(!session.has_response());
    let done = host.events.last().unwrap();
    assert!(done.contains(r#""reason":"turn_detected""#));
    assert!(done.contains(r#""call_id":"lookup""#));
    assert_eq!(session.state.lock().unwrap().pending_calls, ["lookup"]);
    host.events.clear();
    let result = br#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"lookup","output":"ok"}}"#;
    assert_eq!(session.handle_client_event(result, true, &mut host), Ok(false));
    assert_eq!(event_types(&host), ["conversation.item.created"]);
    assert_eq!(host.duplex_results, [("lookup".to_string(), "ok".to_string())]);
}

#[test]
fn calls_can_precede_speech_and_arrive_while_the_message_is_open() {
    let session = Session::new("tools".into(), "voice".into());
    let mut host = FakeHost::default();
    let id = start(&session, &mut host);
    let mut first = unit(Turn::Continues);
    first.calls.push(call("lookup"));
    session.response_finish(&first, &mut |e| host.send_event(e)).unwrap();
    // A client can act on the tool item before the response ends.
    assert_eq!(event_type(host.events.last().unwrap()), "response.output_item.done");
    assert_eq!(session.state.lock().unwrap().pending_calls, ["lookup"]);
    assert_eq!(start(&session, &mut host), id);
    let mut second = unit(Turn::Continues);
    second.calls.push(call("later"));
    let mut send = |e: &str| host.send_event(e);
    session.response_text("Hello", &mut send).unwrap();
    session.response_audio(&[1, 0], &mut send).unwrap();
    session.response_finish(&second, &mut send).unwrap();
    let result = br#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"later","output":"ok"}}"#;
    assert_eq!(session.handle_client_event(result, true, &mut host), Ok(false));
    let previous = session.state.lock().unwrap().previous_item.clone();
    assert_eq!(start(&session, &mut host), id);
    let mut send = |e: &str| host.send_event(e);
    session.response_text("!", &mut send).unwrap();
    session.response_finish(&unit(Turn::Ended), &mut send).unwrap();
    for event in host.events.iter().filter(|e| event_type(e).ends_with(".delta")) {
        assert!(event.contains(r#""output_index":1"#));
        assert!(event.contains(r#""item_id":"item_tools_2""#));
    }
    let done = host.events.last().unwrap();
    let first = done.find(r#""call_id":"lookup""#).unwrap();
    let message = done.find(r#""transcript":"Hello!""#).unwrap();
    let last = done.find(r#""call_id":"later""#).unwrap();
    assert!(first < message && message < last);
    let state = session.state.lock().unwrap();
    assert_eq!(state.pending_calls, ["lookup"]);
    assert_eq!(state.previous_item, previous);
}

#[test]
fn invalid_calls_fail_the_response_without_publishing_a_partial_batch() {
    for calls in [
        vec![call("first"), call("first")],
        vec![call(&"a".repeat(MAX_NAME_BYTES + 1))],
        vec![call("first"), call("bad\0id")],
        (0..=MAX_PENDING_OUTPUTS).map(|i| call(&i.to_string())).collect(),
    ] {
        let session = Session::new("invalid".into(), "voice".into());
        let mut host = FakeHost::default();
        start(&session, &mut host);
        let outcome = ResponseOutcome { calls, ..unit(Turn::Continues) };
        session.response_finish(&outcome, &mut |e| host.send_event(e)).unwrap();
        assert_eq!(event_types(&host), ["response.created", "response.done"]);
        assert!(host.events[1].contains(r#""status":"failed""#));
        assert!(session.state.lock().unwrap().pending_calls.is_empty());
    }
}

#[test]
fn interrupted_failed_and_incomplete_units_are_terminal() {
    for (status, mut outcome) in [
        ("cancelled", ResponseOutcome { cancelled: true, ..unit(Turn::Continues) }),
        ("incomplete", ResponseOutcome { incomplete: true, ..unit(Turn::Continues) }),
        ("failed", ResponseOutcome { ok: false, ..unit(Turn::Continues) }),
    ] {
        let session = Session::new("finish".into(), "voice".into());
        let mut host = FakeHost::default();
        start(&session, &mut host);
        outcome.calls.push(call("suppressed"));
        session.response_finish(&outcome, &mut |e| host.send_event(e)).unwrap();
        assert_eq!(event_types(&host), ["response.created", "response.done"]);
        assert!(host.events[1].contains(&format!(r#""status":"{status}""#)));
        assert!(!session.has_response());
    }
}

#[test]
fn turn_based_responses_always_close_even_with_a_continuation_flag() {
    let session = Session::new("legacy".into(), "voice".into());
    let mut host = FakeHost::default();
    for turn in [Turn::Continues, Turn::Yielded] {
        let create = br#"{"type":"response.create"}"#;
        assert_eq!(session.handle_client_event(create, false, &mut host), Ok(true));
        let mut send = |e: &str| host.send_event(e);
        session.response_start(&mut send).unwrap();
        session.response_finish(&unit(turn), &mut send).unwrap();
        assert_eq!(event_types(&host), ["response.created", "response.done"]);
        assert!(host.events[1].contains(r#""status":"completed""#));
        assert!(!session.has_response());
        host.events.clear();
    }
}

#[test]
fn append_failure_closes_the_turn_and_reports_the_rejected_input() {
    let session = Session::new("fail".into(), "voice".into());
    let mut host = FakeHost::default();
    start(&session, &mut host);
    session.response_finish(&unit(Turn::Continues), &mut |e| host.send_event(e)).unwrap();
    host.refuse_append = true;
    host.interrupts = 0;
    let event = br#"{"type":"input_audio_buffer.append","event_id":"frame","audio":"AAA="}"#;
    assert_eq!(session.handle_client_event(event, true, &mut host), Ok(false));
    assert_eq!(event_types(&host), ["response.created", "response.done", "error"]);
    assert!(host.events[1].contains(r#""status":"failed""#));
    assert!(host.events[2].contains(r#""event_id":"frame""#));
    assert!(!session.has_response());
    // The provider must not resume the sentence under a new response.
    assert_eq!(host.interrupts, 1);
}

#[test]
fn instructions_can_change_but_a_turn_keeps_its_announced_modality() {
    let session = Session::new("updates".into(), "voice".into());
    let mut host = FakeHost::default();
    let id = start(&session, &mut host);
    session.response_finish(&unit(Turn::Continues), &mut |e| host.send_event(e)).unwrap();
    let text = br#"{"type":"session.update","session":{"output_modalities":["text"]}}"#;
    let instructions = br#"{"type":"session.update","session":{"instructions":"Short."}}"#;
    assert_eq!(session.handle_client_event(text, true, &mut host), Ok(false));
    assert_eq!(session.handle_client_event(instructions, true, &mut host), Ok(false));
    assert_eq!(event_types(&host), ["response.created", "error", "session.updated"]);
    assert_eq!(
        session.handle_client_event(append_event(960).as_bytes(), true, &mut host),
        Ok(true)
    );
    let (settings, same) = session.response_start(&mut |e| host.send_event(e)).unwrap();
    assert_eq!(same, id);
    assert_eq!(settings.instructions, "Short.");
    assert!(settings.audio_output);
    session.response_finish(&unit(Turn::Continues), &mut |e| host.send_event(e)).unwrap();
    let system = br#"{"type":"conversation.item.create","item":{"type":"message","role":"system","content":[{"type":"input_text","text":"Be kind."}]}}"#;
    assert_eq!(session.handle_client_event(system, true, &mut host), Ok(false));
    start(&session, &mut host);
    let (settings, same) = session.response_start(&mut |e| host.send_event(e)).unwrap();
    assert_eq!(same, id);
    assert!(settings.instructions.contains("Be kind."));
    session.response_finish(&unit(Turn::Ended), &mut |e| host.send_event(e)).unwrap();
    assert_eq!(session.handle_client_event(text, true, &mut host), Ok(false));
    assert_eq!(event_type(host.events.last().unwrap()), "session.updated");
}
