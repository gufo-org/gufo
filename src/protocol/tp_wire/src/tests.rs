//! Handshake, framing and codec tests. Every refusal a decoder makes has a
//! case here, so removing a check fails a test.

use crate::abi::*;
use crate::command::{
    self, Command, ConstraintSource, Instruction, KIND_GOODBYE, KIND_INSTRUCTION, KIND_REQUEST,
    Tool, op,
};
use crate::error::Error;
use crate::frame::{HEADER_BYTES, Kind, Opener, Sealer};
use crate::handshake::{Channel, HELLO_BYTES, Handshake, MIN_TOKEN_BYTES, VERSION};
use crate::response::{self, KIND_ACKNOWLEDGEMENT, KIND_RESULT, Response};
use crate::wire::Writer;
use crate::{bulk, config, link};
use std::borrow::Cow;

const TOKEN: &[u8] = b"0123456789abcdef0123456789abcdef";

fn paired(channel: Channel) -> ((Sealer, Opener), (Sealer, Opener)) {
    let mut zero = Handshake::new(channel, 0, TOKEN, [1; 32]).unwrap();
    let mut one = Handshake::new(channel, 1, TOKEN, [2; 32]).unwrap();
    one.peer_hello(&zero.hello()).unwrap();
    zero.peer_hello(&one.hello()).unwrap();
    zero.check_proof(&one.proof().unwrap()).unwrap();
    one.check_proof(&zero.proof().unwrap()).unwrap();
    (zero.finish().unwrap(), one.finish().unwrap())
}

fn invalid(result: Result<impl std::fmt::Debug, Error>, message: &str) {
    match result {
        Err(Error::Invalid(text)) => assert!(text.contains(message), "{text:?} lacks {message:?}"),
        other => panic!("expected refusal {message:?}, got {other:?}"),
    }
}

// ---- Handshake ----

#[test]
fn token_length_is_bounded() {
    invalid(
        Handshake::new(Channel::Control, 0, &TOKEN[..MIN_TOKEN_BYTES - 1], [0; 32]).map(|_| ()),
        "token",
    );
    invalid(Handshake::new(Channel::Control, 0, &vec![b'a'; 4097], [0; 32]).map(|_| ()), "token");
    invalid(Handshake::new(Channel::Control, 2, TOKEN, [0; 32]).map(|_| ()), "rank");
    assert!(Handshake::new(Channel::Control, 0, &TOKEN[..MIN_TOKEN_BYTES], [0; 32]).is_ok());
}

#[test]
fn hello_mismatches_are_named() {
    let zero = Handshake::new(Channel::Control, 0, TOKEN, [1; 32]).unwrap();
    let hello = zero.hello();
    let check = |mutate: &dyn Fn(&mut [u8; HELLO_BYTES]), message: &str| {
        let mut one = Handshake::new(Channel::Control, 1, TOKEN, [2; 32]).unwrap();
        let mut bytes = hello;
        mutate(&mut bytes);
        invalid(one.peer_hello(&bytes), message);
    };
    check(&|bytes| bytes[0] ^= 1, "not a Gufo TP rank");
    check(&|bytes| bytes[4] = (VERSION + 1) as u8, "protocol version");
    check(&|bytes| bytes[6] = Channel::Bulk as u8, "bulk channel");
    check(&|bytes| bytes[7] = 1, "rank 1");
    let mut one = Handshake::new(Channel::Control, 1, TOKEN, [2; 32]).unwrap();
    invalid(one.peer_hello(&hello[..HELLO_BYTES - 1]), "not a Gufo TP rank");
    one.peer_hello(&hello).unwrap();
    assert!(matches!(one.peer_hello(&hello), Err(Error::State(_))));
}

#[test]
fn rank_zero_proves_only_to_a_proven_peer() {
    let mut zero = Handshake::new(Channel::Control, 0, TOKEN, [1; 32]).unwrap();
    let mut one =
        Handshake::new(Channel::Control, 1, b"another token of thirty-two bytes", [2; 32]).unwrap();
    zero.peer_hello(&one.hello()).unwrap();
    one.peer_hello(&zero.hello()).unwrap();
    assert!(matches!(zero.proof(), Err(Error::State(_))));
    assert!(matches!(zero.check_proof(&one.proof().unwrap()), Err(Error::Authentication(_))));
    assert!(matches!(zero.proof(), Err(Error::State(_))));
    assert!(matches!(zero.finish(), Err(Error::State(_))));
}

#[test]
fn proofs_cannot_be_reflected_or_moved() {
    let mut zero = Handshake::new(Channel::Control, 0, TOKEN, [1; 32]).unwrap();
    let mut one = Handshake::new(Channel::Control, 1, TOKEN, [2; 32]).unwrap();
    zero.peer_hello(&one.hello()).unwrap();
    one.peer_hello(&zero.hello()).unwrap();
    let proof = one.proof().unwrap();
    // Rank 1 cannot be answered with its own proof.
    assert!(matches!(one.check_proof(&proof), Err(Error::Authentication(_))));
    // Nor is a control proof valid on the bulk channel with the same nonces.
    let mut bulk = Handshake::new(Channel::Bulk, 0, TOKEN, [1; 32]).unwrap();
    bulk.peer_hello(&Handshake::new(Channel::Bulk, 1, TOKEN, [2; 32]).unwrap().hello()).unwrap();
    assert!(matches!(bulk.check_proof(&proof), Err(Error::Authentication(_))));
    // Fresh nonces make an old proof useless.
    let mut later = Handshake::new(Channel::Control, 0, TOKEN, [3; 32]).unwrap();
    later.peer_hello(&one.hello()).unwrap();
    assert!(matches!(later.check_proof(&proof), Err(Error::Authentication(_))));
    zero.check_proof(&proof).unwrap();
}

// ---- Frames ----

fn seal(sealer: &mut Sealer, kind: Kind, sequence: u64, payload: &[u8]) -> Vec<u8> {
    sealer
        .seal(kind, sequence, |out| {
            out.bytes(payload);
            Ok(())
        })
        .unwrap()
}

fn open<'a>(opener: &mut Opener, frame: &'a [u8], kind: Kind) -> Result<(u64, &'a [u8]), Error> {
    let (_, body) = opener.header(&frame[..HEADER_BYTES], kind)?;
    assert_eq!(body, frame.len() - HEADER_BYTES);
    let (header, payload) = opener.body(&frame[HEADER_BYTES..])?;
    Ok((header.sequence, payload))
}

#[test]
fn frames_round_trip_in_both_directions() {
    let ((mut seal0, mut open0), (mut seal1, mut open1)) = paired(Channel::Control);
    for at in 0..3u64 {
        let frame = seal(&mut seal0, Kind::Command, at + 7, &[at as u8; 5]);
        assert_eq!(open(&mut open1, &frame, Kind::Command).unwrap(), (at + 7, &[at as u8; 5][..]));
        let frame = seal(&mut seal1, Kind::Response, at, b"");
        assert_eq!(open(&mut open0, &frame, Kind::Response).unwrap(), (at, &b""[..]));
    }
}

#[test]
fn changed_frames_fail_their_tag_and_end_the_channel() {
    let ((mut seal0, _), (_, _)) = paired(Channel::Control);
    let frame = seal(&mut seal0, Kind::Command, 3, b"payload");
    for at in [HEADER_BYTES + 1, frame.len() - 1, 16] {
        let (_, (_, mut open1)) = paired(Channel::Control);
        let mut changed = frame.clone();
        changed[at] ^= 0x40;
        assert!(
            matches!(open(&mut open1, &changed, Kind::Command), Err(Error::Authentication(_))),
            "byte {at}"
        );
        // Even the original frame is refused afterwards.
        assert!(matches!(open(&mut open1, &frame, Kind::Command), Err(Error::State(_))));
    }
}

#[test]
fn replayed_reordered_and_dropped_frames_fail() {
    let ((mut seal0, _), (_, mut open1)) = paired(Channel::Control);
    let first = seal(&mut seal0, Kind::Command, 1, b"a");
    let second = seal(&mut seal0, Kind::Command, 2, b"b");
    open(&mut open1, &first, Kind::Command).unwrap();
    assert!(matches!(open(&mut open1, &first, Kind::Command), Err(Error::Authentication(_))));
    let ((mut seal0, _), (_, mut open1)) = paired(Channel::Control);
    let _dropped = seal(&mut seal0, Kind::Command, 1, b"a");
    let second_only = seal(&mut seal0, Kind::Command, 2, b"b");
    assert!(matches!(open(&mut open1, &second_only, Kind::Command), Err(Error::Authentication(_))));
    // A frame from another session (other nonces) fails too.
    let (_, (_, mut other)) = paired(Channel::Bulk);
    assert!(matches!(
        open(&mut other, &second, Kind::Command),
        Err(Error::Invalid(_)) | Err(Error::Authentication(_))
    ));
}

#[test]
fn a_rank_cannot_accept_its_own_frames() {
    let ((mut seal0, mut open0), _) = paired(Channel::Control);
    let frame = seal(&mut seal0, Kind::Response, 0, b"x");
    assert!(matches!(open(&mut open0, &frame, Kind::Response), Err(Error::Authentication(_))));
}

#[test]
fn headers_are_checked_before_the_body_is_read() {
    let ((mut seal0, _), _) = paired(Channel::Control);
    let frame = seal(&mut seal0, Kind::Command, 1, b"x");
    let header = |mutate: &dyn Fn(&mut Vec<u8>), kind: Kind, message: &str| {
        let (_, (_, mut open1)) = paired(Channel::Control);
        let mut bytes = frame[..HEADER_BYTES].to_vec();
        mutate(&mut bytes);
        invalid(open1.header(&bytes, kind).map(|_| ()), message);
        assert!(matches!(
            open1.header(&frame[..HEADER_BYTES], Kind::Command),
            Err(Error::State(_))
        ));
    };
    header(&|bytes| bytes[0] ^= 1, Kind::Command, "header is invalid");
    header(&|bytes| bytes[6] = 1, Kind::Command, "header is invalid");
    header(&|bytes| bytes[12] = 1, Kind::Command, "header is invalid");
    header(&|_| (), Kind::Response, "not of the kind");
    header(&|bytes| bytes[4] = 9, Kind::Command, "not of the kind");
    header(
        &|bytes| bytes[8..12].copy_from_slice(&257u32.to_le_bytes()),
        Kind::Hello,
        "not of the kind",
    );
    let mut hello =
        seal(&mut paired(Channel::Control).0.0, Kind::Hello, 0, b"")[..HEADER_BYTES].to_vec();
    hello[8..12].copy_from_slice(&257u32.to_le_bytes());
    invalid(
        paired(Channel::Control).1.1.header(&hello, Kind::Hello).map(|_| ()),
        "length is invalid",
    );
    // A body that does not match its header's length.
    let (_, (_, mut open1)) = paired(Channel::Control);
    open1.header(&frame[..HEADER_BYTES], Kind::Command).unwrap();
    assert!(matches!(open1.body(&frame[HEADER_BYTES..frame.len() - 1]), Err(Error::State(_))));
}

#[test]
fn oversize_payloads_are_refused_when_sealed() {
    let ((mut seal0, _), _) = paired(Channel::Control);
    let oversize = seal0.seal(Kind::Hello, 0, |out| {
        out.bytes(&[0; 257]);
        Ok(())
    });
    invalid(oversize, "too large");
}

// ---- Commands ----

fn request<'a>() -> Command<'a> {
    Command {
        sequence: 9,
        kind: KIND_REQUEST,
        max_tokens: 16,
        cache_prompt: true,
        cache_prefix_tokens: 2,
        prompt_tokens: Cow::Owned(vec![1, 2, 3]),
        lora: Cow::Borrowed(&[]),
        client_id: b"client",
        prompt_context: b"\x00\x01images",
        sampling: GufoTpSampling { temperature: 0.7, seed: 42, logprobs: 4, ..Default::default() },
        constrained: true,
        stop_at_eos: false,
        constraint_source: Some(ConstraintSource {
            response_format_json: b"{\"type\":\"json_object\"}",
            response_format_responses: true,
            parallel_tool_calls: false,
            initial_output_state: 3,
            history_tool_calls: true,
            tool_choice: 2,
            tools: vec![Tool {
                name: b"f",
                description: b"d",
                parameters_json: b"{}",
                definition_json: b"{\"name\":\"f\"}",
            }],
        }),
        reasoning_budget: Some(512),
        reasoning_initial: 1,
        instruction: Instruction::default(),
    }
}

fn instruction<'a>(sequence: u64, instruction: Instruction<'a>) -> Command<'a> {
    Command { sequence, kind: KIND_INSTRUCTION, instruction, ..Command::default() }
}

fn encoded(command: &Command) -> Vec<u8> {
    let mut out = Writer(Vec::new());
    command::encode(command, &mut out).unwrap();
    out.0
}

fn instructions() -> Vec<Command<'static>> {
    let member =
        |sequence: u64, state: u32| GufoTpBatchMember { sequence, state, ..Default::default() };
    let decode = |sequence: u64, state: u32| GufoTpBatchMember {
        sequence,
        state,
        count: 3,
        rng: 5,
        ..Default::default()
    };
    let positions: &'static [GufoTpPosition] = &[GufoTpPosition { component: 1, rows: 9 }];
    vec![
        instruction(
            1,
            Instruction {
                op: op::PREFILL,
                offset: 0,
                count: 4,
                prompt_size: 8,
                lookahead: 2,
                prompt_end: 10,
                prefill_plan: 4,
                index: 1,
                ..Default::default()
            },
        ),
        instruction(
            1,
            Instruction {
                op: op::PREFILL,
                count: 8,
                prompt_size: 8,
                positions: Cow::Borrowed(&[
                    GufoTpPosition { component: 0, rows: 2 },
                    GufoTpPosition { component: 0, rows: 6 },
                ]),
                ..Default::default()
            },
        ),
        instruction(
            0,
            Instruction {
                op: op::STASH,
                component: 1,
                count: 2,
                end: 4,
                key: 7,
                ..Default::default()
            },
        ),
        instruction(1, Instruction { op: op::ADVANCE, token: 7, index: 2, ..Default::default() }),
        instruction(
            1,
            Instruction {
                op: op::DECODE,
                count: 4,
                rng: 99,
                pending: 3,
                drafts: 2,
                ..Default::default()
            },
        ),
        instruction(1, Instruction { op: op::END, count: 6, digest: 0xabc, ..Default::default() }),
        instruction(1, Instruction { op: op::REUSE, prompt_size: 5, ..Default::default() }),
        instruction(1, Instruction { op: op::CANCEL_PREPARE, ..Default::default() }),
        instruction(0, Instruction { op: op::INVALIDATE, state: 2, ..Default::default() }),
        instruction(0, Instruction { op: op::PROMPT_CONTEXT, ..Default::default() }),
        instruction(0, Instruction { op: op::INSTALL_LORA, ..Default::default() }),
        instruction(1, Instruction { op: op::INSTALL_LORA, state: 2, ..Default::default() }),
        instruction(
            0,
            Instruction {
                op: op::BEGIN_RESTORE,
                positions: Cow::Borrowed(positions),
                ..Default::default()
            },
        ),
        instruction(
            0,
            Instruction {
                op: op::VALIDATE,
                positions: Cow::Borrowed(positions),
                ..Default::default()
            },
        ),
        instruction(0, Instruction { op: op::RECONCILE, first: 3, ..Default::default() }),
        instruction(
            0,
            Instruction {
                op: op::STASH,
                component: 1,
                first: 0,
                end: 4,
                key: 77,
                ..Default::default()
            },
        ),
        instruction(
            0,
            Instruction {
                op: op::LOAD_STASHED,
                is_private: 1,
                first: 2,
                end: 4,
                key: 77,
                key_first: 1,
                ..Default::default()
            },
        ),
        instruction(
            0,
            Instruction {
                op: op::ADVANCE_BATCH,
                batch: Cow::Owned(vec![
                    GufoTpBatchMember { token: 4, ..member(1, 1) },
                    member(1, 2),
                ]),
                ..Default::default()
            },
        ),
        instruction(
            0,
            Instruction {
                op: op::DECODE_BATCH,
                batch_drafts: 0,
                batch: Cow::Owned(vec![
                    GufoTpBatchMember { drafts: 2, ..decode(1, 1) },
                    decode(2, 2),
                ]),
                ..Default::default()
            },
        ),
    ]
}

#[test]
fn commands_round_trip() {
    let mut all = instructions();
    all.push(request());
    all.push(Command {
        lora: Cow::Owned(vec![
            GufoTpLora { id: 0, scale: 0.5 },
            GufoTpLora { id: 2, scale: -1.25 },
        ]),
        ..request()
    });
    all.push(Command {
        constraint_source: None,
        reasoning_budget: None,
        reasoning_initial: 0,
        constrained: false,
        ..request()
    });
    for command in all {
        let payload = encoded(&command);
        assert_eq!(command::decode(&payload, command.sequence).unwrap(), command);
    }
}

#[test]
fn a_goodbye_carries_nothing() {
    let goodbye = Command { sequence: 0, kind: KIND_GOODBYE, ..Command::default() };
    let payload = encoded(&goodbye);
    assert_eq!(payload.len(), 12, "the sequence and the kind only");
    assert_eq!(command::decode(&payload, 0).unwrap(), goodbye);
    let mut trailing = payload.clone();
    trailing.push(0);
    invalid(command::decode(&trailing, 0), "trailing bytes");
    for broken in [
        Command { sequence: 4, ..goodbye.clone() },
        Command { max_tokens: 1, ..goodbye.clone() },
        Command { prompt_tokens: vec![1].into(), ..goodbye.clone() },
        Command { lora: Cow::Owned(vec![GufoTpLora { id: 0, scale: 1.0 }]), ..goodbye.clone() },
        Command {
            instruction: Instruction { op: op::INVALIDATE, ..Instruction::default() },
            ..goodbye.clone()
        },
    ] {
        invalid(command::validate(&broken), "TP goodbye carries");
    }
}

#[test]
fn a_constraint_source_implies_constrained_decoding() {
    let command = Command { constrained: false, ..request() };
    assert!(command::decode(&encoded(&command), 9).unwrap().constrained);
}

#[test]
fn command_validation_refuses_each_broken_rule() {
    let r = request;
    let cases: Vec<(Command, &str)> = vec![
        (Command { kind: 4, ..r() }, "kind is invalid"),
        (
            Command { instruction: Instruction { op: op::ADVANCE, ..Default::default() }, ..r() },
            "carries an instruction",
        ),
        (Command { max_tokens: 0, ..r() }, "request is invalid"),
        (Command { prompt_tokens: Cow::Owned(vec![]), ..r() }, "request is invalid"),
        (
            Command { prompt_tokens: Cow::Owned(vec![0; (1 << 20) + 1]), ..r() },
            "request is invalid",
        ),
        (Command { cache_prefix_tokens: 4, ..r() }, "request is invalid"),
        (Command { reasoning_initial: 4, ..r() }, "request is invalid"),
        (Command { reasoning_budget: None, ..r() }, "request is invalid"),
        (Command { client_id: &[b'c'; 4097], ..r() }, "request is invalid"),
        (
            Command { prompt_tokens: Cow::Owned(vec![1, -1]), cache_prefix_tokens: 0, ..r() },
            "request is invalid",
        ),
        (
            Command { sampling: GufoTpSampling { logprobs: 22, ..Default::default() }, ..r() },
            "request is invalid",
        ),
        (
            Command { lora: Cow::Owned(vec![GufoTpLora { id: 0, scale: f32::NAN }]), ..r() },
            "request is invalid",
        ),
        (
            Command { lora: Cow::Owned(vec![GufoTpLora { id: 0, scale: f32::INFINITY }]), ..r() },
            "request is invalid",
        ),
        (
            Command { lora: Cow::Owned(vec![GufoTpLora { id: 0, scale: 0.0 }]), ..r() },
            "request is invalid",
        ),
        (
            Command {
                lora: Cow::Owned(vec![
                    GufoTpLora { id: 1, scale: 0.5 },
                    GufoTpLora { id: 1, scale: 1.0 },
                ]),
                ..r()
            },
            "request is invalid",
        ),
        (
            Command {
                lora: Cow::Owned(vec![
                    GufoTpLora { id: 2, scale: 0.5 },
                    GufoTpLora { id: 1, scale: 1.0 },
                ]),
                ..r()
            },
            "request is invalid",
        ),
        (
            Command {
                lora: Cow::Owned((0..4097).map(|id| GufoTpLora { id, scale: 1.0 }).collect()),
                ..r()
            },
            "request is invalid",
        ),
        (
            instruction(1, Instruction { op: op::ADVANCE, ..Default::default() })
                .with(|c| c.lora = Cow::Owned(vec![GufoTpLora { id: 0, scale: 1.0 }])),
            "request fields",
        ),
        (
            instruction(1, Instruction { op: op::ADVANCE, ..Default::default() })
                .with(|c| c.max_tokens = 1),
            "request fields",
        ),
        (
            instruction(1, Instruction { op: op::ADVANCE, ..Default::default() })
                .with(|c| c.sampling.top_k = 1),
            "request fields",
        ),
        (
            instruction(1, Instruction { op: op::ADVANCE, ..Default::default() })
                .with(|c| c.stop_at_eos = false),
            "request fields",
        ),
        (
            instruction(1, Instruction { op: op::ADVANCE, ..Default::default() })
                .with(|c| c.reasoning_budget = Some(1)),
            "request fields",
        ),
        (
            instruction(1, Instruction { op: op::ADVANCE, ..Default::default() })
                .with(|c| c.reasoning_initial = 2),
            "request fields",
        ),
    ];
    for (command, message) in cases {
        invalid(command::validate(&command), message);
        let mut out = Writer(Vec::new());
        invalid(command::encode(&command, &mut out), message);
    }
}

trait With: Sized {
    fn with(mut self, change: impl FnOnce(&mut Self)) -> Self {
        change(&mut self);
        self
    }
}
impl With for Command<'_> {}

#[test]
fn instruction_validation_refuses_each_broken_rule() {
    let i =
        |sequence: u64, instruction: Instruction<'static>| self::instruction(sequence, instruction);
    let member =
        |sequence: u64, state: u32| GufoTpBatchMember { sequence, state, ..Default::default() };
    let decode = |sequence: u64, state: u32| GufoTpBatchMember {
        sequence,
        state,
        count: 2,
        ..Default::default()
    };
    let position: &'static [GufoTpPosition] = &[GufoTpPosition { component: 0, rows: 1 }];
    let kept = |at: &[(u32, u64)]| {
        let at = at.iter().map(|&(component, rows)| GufoTpPosition { component, rows }).collect();
        i(
            1,
            Instruction {
                op: op::PREFILL,
                count: 8,
                prompt_size: 8,
                positions: Cow::Owned(at),
                ..Default::default()
            },
        )
    };
    let cases: Vec<(Command, &str)> = vec![
        (i(1, Instruction { op: op::ADVANCE, rng: 1, ..Default::default() }), "draw state"),
        (i(1, Instruction { op: op::ADVANCE, pending: 0, ..Default::default() }), "draw state"),
        (i(1, Instruction { op: op::ADVANCE, drafts: 1, ..Default::default() }), "draft count"),
        (i(0, Instruction { op: op::STASH, end: 1, ..Default::default() }), "stash arguments"),
        (i(0, Instruction { op: op::RECONCILE, key: 1, ..Default::default() }), "stash arguments"),
        (
            i(0, Instruction { op: op::STASH, key: 1, key_first: 1, end: 1, ..Default::default() }),
            "stash arguments",
        ),
        (
            i(0, Instruction { op: op::RECONCILE, component: 1, ..Default::default() }),
            "transfer arguments",
        ),
        (
            i(
                0,
                Instruction { op: op::STASH, key: 1, is_private: 2, end: 1, ..Default::default() },
            ),
            "transfer arguments",
        ),
        (
            i(0, Instruction { op: op::INVALIDATE, end: 1, ..Default::default() }),
            "transfer arguments",
        ),
        (i(0, Instruction { op: op::BEGIN_RESTORE, ..Default::default() }), "component positions"),
        (kept(&[(0, 6), (0, 2)]), "component positions"),
        (kept(&[(0, 8)]), "component positions"),
        (kept(&[(0, 0)]), "component positions"),
        (kept(&[(1, 2)]), "component positions"),
        (
            i(
                0,
                Instruction {
                    op: op::INVALIDATE,
                    positions: Cow::Borrowed(position),
                    ..Default::default()
                },
            ),
            "component positions",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::VALIDATE,
                    positions: Cow::Owned(vec![GufoTpPosition::default(); 4097]),
                    ..Default::default()
                },
            ),
            "component positions",
        ),
        (i(0, Instruction { op: op::ADVANCE_BATCH, ..Default::default() }), "batch does not match"),
        (
            i(
                0,
                Instruction {
                    op: op::INVALIDATE,
                    batch: Cow::Owned(vec![member(1, 1)]),
                    ..Default::default()
                },
            ),
            "batch does not match",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch_drafts: 1,
                    batch: Cow::Owned(vec![member(1, 1), member(1, 2)]),
                    ..Default::default()
                },
            ),
            "batch does not match",
        ),
        (i(1, Instruction { op: op::ADVANCE, lookahead: 1, ..Default::default() }), "lookahead"),
        (i(1, Instruction { op: op::ADVANCE, prompt_end: 1, ..Default::default() }), "lookahead"),
        (
            i(
                1,
                Instruction {
                    op: op::DECODE,
                    count: 2,
                    drafts: 1,
                    prefill_plan: 1,
                    ..Default::default()
                },
            ),
            "prefill plan",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![member(1, 1)]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(
                        vec![member(1, 1); 9]
                            .into_iter()
                            .enumerate()
                            .map(|(at, m)| GufoTpBatchMember { state: at as u32, ..m })
                            .collect(),
                    ),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                1,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![member(1, 1), member(1, 2)]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    state: 1,
                    batch: Cow::Owned(vec![member(1, 1), member(1, 2)]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![member(1, 1), member(1, 1)]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![member(0, 1), member(1, 2)]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { token: -1, ..member(1, 1) },
                        member(1, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { count: 1, ..member(1, 1) },
                        member(1, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::ADVANCE_BATCH,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { drafts: 1, ..member(1, 1) },
                        member(1, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::DECODE_BATCH,
                    batch: Cow::Owned(vec![decode(1, 1), decode(1, 2)]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::DECODE_BATCH,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { count: 0, ..decode(1, 1) },
                        decode(2, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::DECODE_BATCH,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { token: 1, ..decode(1, 1) },
                        decode(2, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::DECODE_BATCH,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { pending: -2, ..decode(1, 1) },
                        decode(2, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                0,
                Instruction {
                    op: op::DECODE_BATCH,
                    batch_drafts: 1,
                    batch: Cow::Owned(vec![
                        GufoTpBatchMember { drafts: 1, ..decode(1, 1) },
                        decode(2, 2),
                    ]),
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(1, Instruction { op: op::REUSE, prompt_size: (1 << 20) + 1, ..Default::default() }),
            "invalid arguments",
        ),
        (i(1, Instruction { op: op::REUSE, token: 1, ..Default::default() }), "invalid arguments"),
        (
            i(1, Instruction { op: op::CANCEL_PREPARE, count: 1, ..Default::default() }),
            "invalid arguments",
        ),
        (
            i(0, Instruction { op: op::STASH, key: 1, first: 2, end: 2, ..Default::default() }),
            "invalid arguments",
        ),
        (
            i(1, Instruction { op: op::PREFILL, count: 0, prompt_size: 2, ..Default::default() }),
            "invalid arguments",
        ),
        (
            i(
                1,
                Instruction {
                    op: op::PREFILL,
                    count: 1,
                    offset: 2,
                    prompt_size: 2,
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                1,
                Instruction {
                    op: op::PREFILL,
                    count: 1,
                    prompt_size: (1 << 20) + 1,
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                1,
                Instruction {
                    op: op::PREFILL,
                    count: 1,
                    prompt_size: 1 << 20,
                    lookahead: 1,
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(
                1,
                Instruction {
                    op: op::PREFILL,
                    count: 1,
                    prompt_size: 2,
                    digest: 1,
                    ..Default::default()
                },
            ),
            "invalid arguments",
        ),
        (
            i(1, Instruction { op: op::ADVANCE, token: -1, ..Default::default() }),
            "invalid arguments",
        ),
        (
            i(1, Instruction { op: op::ADVANCE, offset: 1, ..Default::default() }),
            "invalid arguments",
        ),
        (i(1, Instruction { op: op::DECODE, count: 1, ..Default::default() }), "invalid arguments"),
        (
            i(1, Instruction { op: op::DECODE, count: 2, pending: -2, ..Default::default() }),
            "invalid arguments",
        ),
        (i(1, Instruction { op: op::END, token: 1, ..Default::default() }), "invalid arguments"),
        (i(1, Instruction { op: op::NONE, ..Default::default() }), "invalid arguments"),
        (i(1, Instruction { op: 6, ..Default::default() }), "invalid arguments"),
        (
            i(0, Instruction { op: op::ADVANCE, token: 1, ..Default::default() }),
            "outside a request",
        ),
        (i(0, Instruction { op: op::END, ..Default::default() }), "outside a request"),
    ];
    for (command, message) in cases {
        invalid(command::validate(&command), message);
    }
    for command in instructions() {
        command::validate(&command).unwrap();
    }
}

/// Replaces the u32 at `at` in a valid payload and expects a refusal.
fn refused_u32(payload: &[u8], sequence: u64, at: usize, value: u32, message: &str) {
    let mut bytes = payload.to_vec();
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    invalid(command::decode(&bytes, sequence), message);
}

#[test]
fn command_decoder_refuses_each_malformed_request() {
    let command = request();
    let payload = encoded(&command);
    // Every proper prefix is refused.
    for len in 0..payload.len() {
        assert!(command::decode(&payload[..len], 9).is_err(), "prefix {len}");
    }
    invalid(command::decode(&[payload.as_slice(), b"x"].concat(), 9), "trailing bytes");
    invalid(command::decode(&payload, 8), "header is invalid");
    refused_u32(&payload, 9, 8, 4, "kind is invalid");
    // Request header: max_tokens 12, cache_prompt 16, prefix 20, prompt 24,
    // client 28, context 32.
    refused_u32(&payload, 9, 16, 2, "request is invalid");
    refused_u32(&payload, 9, 24, 0, "request is invalid");
    refused_u32(&payload, 9, 24, (1 << 20) + 1, "request is invalid");
    refused_u32(&payload, 9, 28, 4097, "request is invalid");
    refused_u32(&payload, 9, 32, (1 << 30) - (64 << 20) + 1, "request is invalid");
    refused_u32(&payload, 9, 32, 1000, "request is invalid");
    refused_u32(&payload, 9, 36, u32::MAX, "request is invalid");
    // Sampling starts after 3 tokens, the client id and the context.
    let sampling = 36 + 12 + command.client_id.len() + command.prompt_context.len();
    let logprobs = sampling + 52;
    refused_u32(&payload, 9, logprobs, 22, "logprobs is invalid");
    refused_u32(&payload, 9, logprobs + 4, 32, "flags are invalid");
    refused_u32(&payload, 9, logprobs + 4, 4, "flags are invalid");
    let source = logprobs + 8;
    let source_flags =
        source + 4 + command.constraint_source.as_ref().unwrap().response_format_json.len();
    refused_u32(&payload, 9, source_flags, 4, "constraint is invalid");
    refused_u32(&payload, 9, source_flags, 64, "constraint is invalid");
    refused_u32(&payload, 9, source_flags + 4, 256, "constraint is invalid");
    refused_u32(&payload, 9, source_flags + 8, 1 << 20, "constraint is invalid");
    // The reasoning budget's initial output state ends the request.
    refused_u32(&payload, 9, payload.len() - 4, 4, "reasoning budget is invalid");
    // A request carrying LoRA selections refuses truncated or malformed lists.
    let adapted = Command {
        lora: Cow::Owned(vec![GufoTpLora { id: 0, scale: 0.5 }, GufoTpLora { id: 2, scale: 1.0 }]),
        ..command
    };
    let adapted_payload = encoded(&adapted);
    let lora_at = adapted_payload.len() - (4 + 2 * 8);
    for len in lora_at..adapted_payload.len() {
        assert!(command::decode(&adapted_payload[..len], 9).is_err(), "lora prefix {len}");
    }
    refused_u32(&adapted_payload, 9, lora_at, 0, "lora is invalid");
    refused_u32(&adapted_payload, 9, lora_at, 4097, "lora is invalid");
    refused_u32(&adapted_payload, 9, lora_at, 100, "lora is invalid");
    refused_u32(&adapted_payload, 9, lora_at + 8, 0.0f32.to_bits(), "request is invalid");
    refused_u32(&adapted_payload, 9, lora_at + 8, f32::NAN.to_bits(), "request is invalid");
    refused_u32(&adapted_payload, 9, lora_at + 12, 0, "request is invalid");
}

#[test]
fn command_decoder_refuses_each_malformed_instruction() {
    let positions: &[GufoTpPosition] = &[GufoTpPosition { component: 1, rows: 9 }];
    let command = instruction(
        0,
        Instruction {
            op: op::BEGIN_RESTORE,
            positions: Cow::Borrowed(positions),
            ..Default::default()
        },
    );
    let payload = encoded(&command);
    for len in 0..payload.len() {
        assert!(command::decode(&payload[..len], 0).is_err(), "prefix {len}");
    }
    // op 12, position count 104, batch size after the position and 5 words.
    refused_u32(&payload, 0, 12, 22, "instruction is invalid");
    refused_u32(&payload, 0, 104, 4097, "instruction is invalid");
    refused_u32(&payload, 0, 108 + 12 + 20, 9, "instruction is invalid");
    refused_u32(&payload, 0, 12, u32::from(op::VALIDATE) + 100, "instruction is invalid");
    // A valid layout whose values break the rules is refused by validation.
    refused_u32(&payload, 0, 12, u32::from(op::ADVANCE), "component positions");
    let batch = instructions().into_iter().find(|c| c.instruction.op == op::DECODE_BATCH).unwrap();
    let payload = encoded(&batch);
    for len in 0..payload.len() {
        assert!(command::decode(&payload[..len], 0).is_err(), "prefix {len}");
    }
}

// ---- Responses ----

fn result<'a>() -> Response<'a> {
    Response {
        sequence: 4,
        kind: KIND_RESULT,
        tokens: Cow::Owned(vec![5, 6]),
        draft_tokens: 3,
        draft_accepted_tokens: 2,
        cached_prompt_tokens: 7,
        cache_snapshot_bytes: 1 << 33,
        error: b"",
        instruction_index: 0,
    }
}

fn encoded_response(response: &Response) -> Vec<u8> {
    let mut out = Writer(Vec::new());
    response::encode(response, &mut out).unwrap();
    out.0
}

#[test]
fn responses_round_trip_and_refuse_malformed_payloads() {
    let ack = Response {
        kind: KIND_ACKNOWLEDGEMENT,
        instruction_index: 11,
        error: b"refused",
        ..Response::default()
    };
    for response in [result(), ack.clone()] {
        let payload = encoded_response(&response);
        assert_eq!(response::decode(&payload, response.sequence).unwrap(), response);
        for len in 0..payload.len() {
            assert!(response::decode(&payload[..len], response.sequence).is_err(), "prefix {len}");
        }
        invalid(
            response::decode(&[payload.as_slice(), b"x"].concat(), response.sequence),
            "error payload",
        );
    }
    let payload = encoded_response(&result());
    let replace = |at: usize, value: u32| {
        let mut bytes = payload.clone();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        bytes
    };
    invalid(response::decode(&payload, 5), "header is invalid");
    invalid(response::decode(&replace(8, 3), 4), "kind is invalid");
    invalid(response::decode(&replace(12, (1 << 20) + 1), 4), "response is invalid");
    invalid(response::decode(&replace(12, 3), 4), "error payload is invalid");
    invalid(response::decode(&replace(32, (1 << 20) + 1), 4), "too large");
    let tail = payload.len() - 4;
    invalid(response::decode(&replace(tail, (1 << 20) + 1), 4), "error payload is invalid");
    // Validation of what a rank sends.
    let mut out = Writer(Vec::new());
    invalid(
        response::encode(&Response { instruction_index: 1, ..result() }, &mut out),
        "instruction index",
    );
    invalid(
        response::encode(&Response { draft_tokens: 1, ..ack.clone() }, &mut out),
        "acknowledgement is invalid",
    );
    invalid(response::encode(&Response { kind: 0, ..result() }, &mut out), "kind is invalid");
    invalid(
        response::encode(&Response { error: &vec![b'e'; (1 << 20) + 1], ..result() }, &mut out),
        "error is too large",
    );
    invalid(
        response::encode(
            &Response { tokens: Cow::Owned(vec![0; (1 << 20) + 1]), ..result() },
            &mut out,
        ),
        "too large",
    );
}

// ---- Configuration, bulk and link frames ----

#[test]
fn configurations_round_trip_and_refuse_malformed_payloads() {
    let value = GufoTpConfig {
        disk_cache_bytes: 0x0102_0304_0506_0708,
        rank: 1,
        world_size: 2,
        max_context: 4096,
        prefill_chunk_tokens: 512,
        max_draft_tokens: 7,
        sessions: 3,
        model_identity: core::array::from_fn(|at| at as u8),
        use_mtp: 1,
        vision: 0,
        yarn: 1,
        decode_rows: 64,
        lora_count: 2,
        lora_identity: core::array::from_fn(|at| (at as u8) ^ 0x5a),
    };
    let mut out = Writer(Vec::new());
    config::encode(&value, &mut out).unwrap();
    assert_eq!(config::decode(&out.0).unwrap(), value);
    for len in 0..out.0.len() {
        invalid(config::decode(&out.0[..len]), "hello payload");
    }
    invalid(config::decode(&[out.0.as_slice(), b"x"].concat()), "hello payload");
    for at in [20, 28, 32] {
        let mut bytes = out.0.clone();
        bytes[at] = 2;
        invalid(config::decode(&bytes), "hello payload");
    }
    invalid(
        config::encode(&GufoTpConfig { vision: 2, ..value }, &mut out),
        "configuration is invalid",
    );
}

#[test]
fn bulk_frames_round_trip_and_refuse_malformed_payloads() {
    let header =
        GufoTpBulkHeader { kind: 5, is_private: 1, transfer: 3, bytes: 4, ..Default::default() };
    let mut out = Writer(Vec::new());
    bulk::encode(&header, b"keys", &mut out).unwrap();
    assert_eq!(bulk::decode(&out.0).unwrap(), (header, &b"keys"[..]));
    for len in 0..bulk::HEADER_BYTES {
        invalid(bulk::decode(&out.0[..len]), "truncated");
    }
    invalid(bulk::decode(&out.0[..out.0.len() - 1]), "invalid");
    for (at, value) in [(0usize, 2u32), (0, 11), (12, 2)] {
        let mut bytes = out.0.clone();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        invalid(bulk::decode(&bytes), "invalid");
    }
    let mut more = Writer(Vec::new());
    invalid(bulk::encode(&header, b"key", &mut more), "invalid");
    invalid(bulk::encode(&GufoTpBulkHeader { kind: 2, ..header }, b"keys", &mut more), "invalid");
    // Rank 0's cache budget: a header without a payload.
    let budget = GufoTpBulkHeader { kind: 8, first: 1 << 30, ..Default::default() };
    let mut sealed = Writer(Vec::new());
    bulk::encode(&budget, b"", &mut sealed).unwrap();
    assert_eq!(bulk::decode(&sealed.0).unwrap(), (budget, &b""[..]));
    // Rank 1's cache ceiling: a header without a payload too.
    let ceiling = GufoTpBulkHeader { kind: 9, first: 1 << 29, ..Default::default() };
    let mut sealed = Writer(Vec::new());
    bulk::encode(&ceiling, b"", &mut sealed).unwrap();
    assert_eq!(bulk::decode(&sealed.0).unwrap(), (ceiling, &b""[..]));
    // Rank 1's ready notice: only a kind.
    let ready = GufoTpBulkHeader { kind: 10, ..Default::default() };
    let mut sealed = Writer(Vec::new());
    bulk::encode(&ready, b"", &mut sealed).unwrap();
    assert_eq!(bulk::decode(&sealed.0).unwrap(), (ready, &b""[..]));
}

#[test]
fn link_descriptions_round_trip_and_refuse_malformed_payloads() {
    let info = GufoTpLinkInfo {
        gid: [7; 16],
        qp_number: 0x902,
        packet_sequence: 0xe96d8c,
        slots: 64,
        slot_bytes: 1 << 20,
        mtu: 5,
        credit_address: 0x7f00_0000_1000,
        credit_key: 0x1234,
    };
    let mut out = Writer(Vec::new());
    link::encode(&info, &mut out).unwrap();
    assert_eq!(link::decode(&out.0).unwrap(), info);
    for len in 0..out.0.len() {
        invalid(link::decode(&out.0[..len]), "invalid");
    }
    for broken in [
        GufoTpLinkInfo { qp_number: 1 << 24, ..info },
        GufoTpLinkInfo { packet_sequence: 1 << 24, ..info },
        GufoTpLinkInfo { slots: 1, ..info },
        GufoTpLinkInfo { slots: 1025, ..info },
        GufoTpLinkInfo { slot_bytes: 2048, ..info },
        GufoTpLinkInfo { slot_bytes: (1 << 20) + 4096, ..info },
        GufoTpLinkInfo { slot_bytes: 32 << 20, ..info },
        GufoTpLinkInfo { mtu: 0, ..info },
        GufoTpLinkInfo { mtu: 6, ..info },
        GufoTpLinkInfo { credit_address: 0, ..info },
        GufoTpLinkInfo { credit_address: 0x1004, ..info },
    ] {
        invalid(link::validate(&broken), "invalid");
    }
}

#[test]
fn the_smallest_payloads_are_what_receivers_ask_for() {
    let mut out = crate::wire::Writer(Vec::new());
    let goodbye = Command { kind: command::KIND_GOODBYE, ..Command::default() };
    command::encode(&goodbye, &mut out).expect("goodbye");
    assert_eq!(out.0.len(), command::SMALLEST_BYTES);
    out.0.clear();
    let acknowledgement = Response { kind: response::KIND_ACKNOWLEDGEMENT, ..Response::default() };
    response::encode(&acknowledgement, &mut out).expect("acknowledgement");
    assert_eq!(out.0.len(), response::SMALLEST_BYTES);
}

#[test]
fn a_panic_while_decoding_ends_the_channel() {
    let ((mut sealer, _), (_, mut opener)) = paired(Channel::Control);
    let mut frame = || {
        let sealed = sealer.seal(Kind::Command, 0, |out| {
            out.bytes(b"payload");
            Ok(())
        });
        sealed.expect("frame")
    };
    let (first, second) = (frame(), frame());
    opener.header(&first[..HEADER_BYTES], Kind::Command).expect("header");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        opener.open(&first[HEADER_BYTES..], |_, _| -> crate::error::Result<()> {
            panic!("decoder bug")
        })
    }));
    assert!(caught.is_err());
    assert!(matches!(opener.header(&second[..HEADER_BYTES], Kind::Command), Err(Error::State(_))));
}
