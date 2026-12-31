use super::*;

fn streaming() -> (Session, FakeHost) {
    let session = Session::new("live".into(), "voice".into());
    let host = FakeHost { duplex_ready: Some(false), ..FakeHost::default() };
    session.configure_duplex(&host);
    (session, host)
}

fn send(session: &Session, host: &mut FakeHost, event: &str) {
    assert_eq!(session.handle_client_event(event.as_bytes(), true, host), Ok(false));
}

fn start(session: &Session, host: &mut FakeHost) -> String {
    host.duplex_ready = Some(true);
    assert_eq!(session.handle_client_event(append_event(1920).as_bytes(), true, host), Ok(true));
    session.response_start(&mut |event| host.send_event(event)).unwrap().1
}

#[test]
fn duplex_accepts_updates_and_text_across_partial_units_without_committing_audio() {
    let (session, mut host) = streaming();
    let append = append_event(1920);
    send(&session, &mut host, &append);
    send(
        &session,
        &mut host,
        r#"{"type":"session.update","session":{"instructions":"Be brief."}}"#,
    );
    send(
        &session,
        &mut host,
        r#"{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Here."}]}}"#,
    );
    send(
        &session,
        &mut host,
        r#"{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_audio","audio":"AAA="}]}}"#,
    );
    assert_eq!(event_types(&host), ["session.updated", "conversation.item.created", "error"]);
    assert_eq!(host.configured[0].instructions, "Be brief.");
    assert_eq!(host.user_texts, ["Here."]);
    send(&session, &mut host, &append);
    assert_eq!(host.committed_calls, 0);
    assert_eq!(host.cleared_calls, 0);
    assert_eq!(host.audio_bytes, 3840);
}

#[test]
fn duplex_delivers_results_by_id_in_arrival_order_even_between_audio_packets() {
    let (session, mut host) = streaming();
    start(&session, &mut host);
    let call = |id: &str| FunctionCall {
        call_id: id.into(),
        name: "forecast".into(),
        arguments: "{}".into(),
    };
    session
        .response_finish(
            &ResponseOutcome {
                ok: true,
                turn: Turn::Continues,
                cancelled: false,
                incomplete: false,
                input_tokens: 1,
                output_tokens: 1,
                calls: vec![call("first"), call("second")],
                failure: String::new(),
            },
            &mut |event| host.send_event(event),
        )
        .unwrap();
    assert!(host.events.iter().any(|e| e.contains(r#""call_id":"second""#)));
    host.duplex_ready = Some(false);
    host.events.clear();
    send(&session, &mut host, &append_event(1920));
    let first = r#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"first","output":"sunny"}}"#;
    let second = r#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"second","output":"cloudy"}}"#;
    send(&session, &mut host, &first.replace("first", "unknown"));
    host.refuse_controls = true;
    send(&session, &mut host, second);
    assert!(host.events[1].contains("result refused"));
    host.refuse_controls = false;
    send(&session, &mut host, second);
    send(&session, &mut host, second);
    send(&session, &mut host, first);
    assert_eq!(
        event_types(&host),
        ["error", "error", "conversation.item.created", "error", "conversation.item.created"]
    );
    assert_eq!(
        host.duplex_results,
        [("second".to_string(), "cloudy".to_string()), ("first".to_string(), "sunny".to_string()),]
    );
    send(&session, &mut host, &append_event(1920));
    assert!(host.tool_outputs.is_empty());
    assert_eq!(host.audio_bytes, 5760);
}

#[test]
fn duplex_cancel_queues_during_input_and_reaches_the_provider_between_replies() {
    let (session, mut host) = streaming();
    let cancel = r#"{"type":"response.cancel","event_id":"stop"}"#;
    {
        // AppendAudio holds this lock. The reader need not wait for it.
        let _appending = session.state.lock().unwrap();
        for responding in [false, true] {
            assert_eq!(
                session.classify_client_event(cancel.as_bytes(), false, responding),
                ClientDecision::Interrupt { response_id: None }
            );
        }
    }
    send(&session, &mut host, cancel);
    assert_eq!(host.interrupts, 1);
    assert!(host.events.is_empty());
    let id = start(&session, &mut host);
    let targeted =
        format!(r#"{{"type":"response.cancel","response_id":"{id}","event_id":"target"}}"#);
    assert_eq!(
        session.classify_client_event(targeted.as_bytes(), false, true),
        ClientDecision::Interrupt { response_id: Some(id.clone()) }
    );
    send(&session, &mut host, &targeted.replace(&id, "stale"));
    assert!(host.events.last().unwrap().contains("target"));
    assert!(host.events.last().unwrap().contains("response_cancel_not_active"));
    let any = r#"{"type":"response.cancel","response_id":null}"#;
    assert_eq!(
        session.classify_client_event(any.as_bytes(), false, true),
        ClientDecision::Interrupt { response_id: None }
    );
    host.refuse_controls = true;
    send(&session, &mut host, &targeted);
    assert!(host.events.last().unwrap().contains("interrupt refused"));
    assert_eq!(host.interrupts, 1);
    assert!(session.has_response());
    host.refuse_controls = false;
    send(&session, &mut host, &targeted);
    assert!(!session.has_response());
    assert!(host.events.last().unwrap().contains(r#""status":"cancelled""#));
    send(&session, &mut host, &targeted);
    assert_eq!(
        event_types(&host),
        ["response.created", "error", "error", "response.done", "error"]
    );
    assert_eq!(host.interrupts, 2);
    send(&session, &mut host, &append_event(1920));
    assert_eq!(host.audio_bytes, 3840);
    assert_eq!(host.cleared_calls, 0);
}

#[test]
fn cancel_after_last_provider_poll_still_publishes_calls_and_usage() {
    let (session, mut host) = streaming();
    let id = start(&session, &mut host);
    session.response_text("Wait", &mut |event| host.send_event(event)).unwrap();
    // Respond has returned a tool call. The worker has not published it.
    let mut outcome = ResponseOutcome {
        ok: true,
        input_tokens: 7,
        output_tokens: 2,
        calls: vec![FunctionCall {
            name: "forecast".into(),
            arguments: "{}".into(),
            call_id: "late".into(),
        }],
        ..Default::default()
    };
    let cancel = format!(r#"{{"type":"response.cancel","response_id":"{id}"}}"#);
    session
        .cancel_before_finish(cancel.replace(&id, "stale").as_bytes(), &mut host, &mut outcome)
        .unwrap();
    assert_eq!(outcome.turn, Turn::Ended);
    assert_eq!(host.interrupts, 0);
    session.cancel_before_finish(cancel.as_bytes(), &mut host, &mut outcome).unwrap();
    assert_eq!(outcome.turn, Turn::Interrupted);
    assert!(session.has_response());
    assert_eq!(host.interrupts, 1);
    session.response_finish(&outcome, &mut |event| host.send_event(event)).unwrap();
    assert_eq!(event_types(&host).iter().filter(|e| *e == "response.done").count(), 1);
    let done = host.events.last().unwrap();
    assert!(done.contains(r#""status":"cancelled""#));
    assert!(done.contains(r#""reason":"client_cancelled""#));
    assert!(done.contains(r#""total_tokens":9"#));
    assert!(done.contains(r#""call_id":"late""#));
    assert_eq!(session.state.lock().unwrap().pending_calls, ["late"]);
    host.events.clear();
    let result = r#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"late","output":"ok"}}"#;
    send(&session, &mut host, result);
    assert_eq!(event_types(&host), ["conversation.item.created"]);
    assert_eq!(host.duplex_results, [("late".to_string(), "ok".to_string())]);
}

#[test]
fn a_cancel_the_provider_reported_drops_its_calls_even_when_applied_again() {
    let (session, mut host) = streaming();
    start(&session, &mut host);
    let mut outcome = ResponseOutcome {
        ok: true,
        cancelled: true,
        calls: vec![FunctionCall {
            name: "forecast".into(),
            arguments: "{}".into(),
            call_id: "dropped".into(),
        }],
        ..Default::default()
    };
    // The cancel Respond polled is still queued when it returns.
    let cancel = br#"{"type":"response.cancel"}"#;
    session.cancel_before_finish(cancel, &mut host, &mut outcome).unwrap();
    session.response_finish(&outcome, &mut |event| host.send_event(event)).unwrap();
    assert_eq!(event_types(&host), ["response.created", "response.done"]);
    assert!(host.events[1].contains(r#""reason":"client_cancelled""#));
    assert!(host.events[1].contains(r#""output":[]"#));
    assert!(session.state.lock().unwrap().pending_calls.is_empty());
}
