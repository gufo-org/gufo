use super::*;

#[test]
fn duplex_is_advertised_on_open_and_persists_across_updates() {
    let session = Session::new("info".into(), "voice".into());
    let mut host = FakeHost::default();
    session.configure_duplex(&host);
    assert!(!session.is_duplex());
    assert!(!session.session_created().contains("\"duplex\""));

    let session = Session::new("stream".into(), "voice".into());
    host.duplex_ready = Some(false);
    session.configure_duplex(&host);
    assert!(session.is_duplex());
    let expected = r#""duplex":{"unit_samples":1920}"#;
    assert!(session.session_created().contains(expected));
    let update = br#"{"type":"session.update","session":{"instructions":"hello"}}"#;
    assert_eq!(session.handle_client_event(update, true, &mut host), Ok(false));
    assert!(host.events.last().unwrap().contains(expected));
}
