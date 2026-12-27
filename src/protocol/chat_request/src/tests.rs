//! Decoder tests through a recording host. tests/serving/text/chat_request_test.cpp
//! checks every API through the C++ caller.

use super::*;
use crate::draft::{Message, Role};
use crate::error::{Outcome, Rejection};
use crate::host::{HostField, Op};
use crate::sampling;

#[derive(Default)]
struct Fake {
    images: Vec<Vec<u8>>,
    fail_url: Option<&'static str>,
    reject_field: Option<HostField>,
    fields: Vec<(HostField, i32, Option<String>)>,
    sampling: Vec<(i32, GufoChatSampling)>,
    schemas: Vec<String>,
    events: Vec<(Op, u32, i64, Vec<u8>)>,
}

impl Host for Fake {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok(name == "m")
    }
    fn read_image(&mut self, url: &[u8]) -> Outcome<u32> {
        if self.fail_url.is_some_and(|fail| fail.as_bytes() == url) {
            return Err(Failure::Invalid("bad image".into()));
        }
        self.images.push(url.to_vec());
        Ok(u32::try_from(self.images.len() - 1).unwrap())
    }
    fn compile_schema(&mut self, json: &[u8]) -> Outcome<()> {
        self.schemas.push(String::from_utf8(json.to_vec()).unwrap());
        Ok(())
    }
    fn field(&mut self, field: HostField, argument: i32, json: Option<&[u8]>) -> Outcome<()> {
        let json = json.map(|json| String::from_utf8(json.to_vec()).unwrap());
        self.fields.push((field, argument, json));
        if self.reject_field == Some(field) {
            return Err(Failure::HostRejected);
        }
        Ok(())
    }
    fn sampling(&mut self, thinking: i32, options: &GufoChatSampling) -> Outcome<()> {
        self.sampling.push((thinking, *options));
        Ok(())
    }
    fn emit(&mut self, op: Op, index: u32, integer: i64, text: &[u8]) -> Outcome<()> {
        self.events.push((op, index, integer, text.to_vec()));
        Ok(())
    }
}

fn run_api(api: Api, body: &str, host: &mut Fake) -> Result<Draft, Failure> {
    decode(api, body.as_bytes(), &Defaults::default(), host)
}

fn rejected(status: i32, code: &'static str, message: &str) -> Failure {
    Failure::Rejected(Rejection { status, code, message: message.into() })
}

#[test]
fn chat_decodes_in_order_and_calls_the_helpers() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Chat,
        r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"u","detail":"low"}},
            {"type":"text","text":"b"}]}],
            "tools":[{"type":"function","function":{"name":"f","strict":true}}],
            "tool_choice":{"type":"function","function":{"name":"f"}},"max_tokens":2.0,
            "temperature":1.50,"input":[1]}"#,
        &mut host,
    )
    .unwrap();
    assert_eq!(draft.model.as_deref(), Some("m"));
    assert_eq!(draft.max_tokens, Some(2));
    let message = &draft.messages[0];
    assert_eq!(message.content, "ab");
    assert_eq!(message.images[0].offset, 1);
    assert!(message.images[0].low);
    assert_eq!(draft.tools.selected, Some(0));
    assert_eq!(draft.tools.parallel, Some(false));
    assert_eq!(
        draft.tools.added[0].parameters,
        r#"{"type":"object","properties":{},"required":[],"additionalProperties":false}"#
    );
    assert_eq!(
        draft.tools.added[0].definition,
        r#"{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}}}"#
    );
    assert_eq!(host.schemas.len(), 1);
    let fields: Vec<_> = host.fields.iter().map(|(field, _, _)| *field).collect();
    assert_eq!(fields, [HostField::ResponseFormat]);
    assert_eq!(host.fields[0].2, None);
    let options =
        GufoChatSampling { set: sampling::SET_TEMPERATURE, temperature: 1.5, ..Default::default() };
    assert_eq!(host.sampling, [(-1, options)]);
    assert_eq!(draft.logprobs, Some(None));
}

#[test]
fn chat_answers_a_missing_or_empty_model_under_the_primary_name() {
    let defaults = Defaults { model_id: "m".into(), ..Defaults::default() };
    for body in [
        r#"{"messages":[{"role":"user","content":"a"}]}"#,
        r#"{"model":null,"messages":[{"role":"user","content":"a"}]}"#,
        r#"{"model":"","messages":[{"role":"user","content":"a"}]}"#,
    ] {
        let draft = decode(Api::Chat, body.as_bytes(), &defaults, &mut Fake::default()).unwrap();
        assert_eq!(draft.model.as_deref(), Some("m"), "{body}");
    }
}

#[test]
fn chat_rejections_keep_their_messages() {
    let mut host = Fake::default();
    let cases = [
        ("[", rejected(400, "parse_error", "JSON parse error: unexpected end of input")),
        ("[]", rejected(400, "invalid_body", "request body must be a JSON object")),
        (
            r#"{"model":"x","messages":[]}"#,
            rejected(404, "model_not_found", "model 'x' is not served by this process"),
        ),
        (
            r#"{"model":"m","messages":[]}"#,
            rejected(400, "missing_messages", "'messages' must be a non-empty array"),
        ),
        (
            r#"{"model":"m","messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"u"}}]}]}"#,
            rejected(
                400,
                "invalid_messages",
                "image_url requires a user or tool message and a string URL",
            ),
        ),
        (
            r#"{"model":"m","messages":[{"role":"user"}],"max_tokens":0}"#,
            rejected(400, "invalid_max_tokens", "'max_tokens' must be a positive integer"),
        ),
        (
            r#"{"model":"m","messages":[{"role":"user"}],"tool_choice":"required"}"#,
            rejected(400, "invalid_tool_choice", "'tool_choice' cannot be required without tools"),
        ),
    ];
    for (body, expected) in cases {
        match run_api(Api::Chat, body, &mut host) {
            Err(Failure::Rejected(rejection)) if matches!(&expected, Failure::Rejected(e) if e.code == "parse_error") =>
            {
                assert_eq!(rejection.code, "parse_error");
                assert!(rejection.message.starts_with("JSON parse error: "));
            }
            other => assert_eq!(other.err(), Some(expected), "{body}"),
        }
    }
    host.fail_url = Some("u");
    let failed = run_api(
        Api::Chat,
        r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"u"}}]}]}"#,
        &mut host,
    );
    assert_eq!(failed.err(), Some(rejected(400, "invalid_messages", "bad image")));
}

#[test]
fn responses_defer_system_items_and_merge_turns() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Responses,
        r#"{"instructions":"sys","input":[
            {"type":"reasoning","summary":[{"type":"summary_text","text":"t"}]},
            {"role":"developer","content":"d"},
            {"role":"assistant","content":[{"type":"output_text","text":"answer"}]},
            {"type":"function_call","call_id":"c","name":"f","arguments":"{}"},
            {"type":"function_call_output","call_id":"c","output":[{"type":"input_image","image_url":"u"}]}],
            "stream":true,"model":"m"}"#,
        &mut host,
    )
    .unwrap();
    let roles: Vec<Role> = draft.messages.iter().map(|m: &Message| m.role).collect();
    assert_eq!(roles, [Role::System, Role::Assistant, Role::Developer, Role::Tool]);
    assert_eq!(draft.messages[1].content, "answer");
    assert_eq!(draft.messages[1].calls[0].name, "f");
    assert_eq!(draft.messages[3].images.len(), 1);
    assert_eq!(draft.stream, Some(true));
    assert_eq!(
        run_api(Api::Responses, r#"{"input":""}"#, &mut host).err(),
        Some(rejected(
            400,
            "invalid_request",
            "'input' must contain text, message items with text/images, reasoning items, function calls or function outputs"
        ))
    );
    host.reject_field = Some(HostField::TextFormat);
    assert_eq!(
        run_api(Api::Responses, r#"{"input":"x","text":{"format":{}}}"#, &mut host).err(),
        Some(Failure::HostRejected)
    );
}

#[test]
fn responses_and_messages_refuse_options_they_do_not_support() {
    let refused = |api, body: &str, code, message: &str| {
        let mut host = Fake::default();
        assert_eq!(
            run_api(api, body, &mut host).err(),
            Some(rejected(400, code, message)),
            "{body}"
        );
        assert!(host.sampling.is_empty(), "{body}");
    };
    let unsupported =
        |option| format!("request field '{option}' is not supported on this endpoint");
    let every = [
        "stream_options",
        "ignore_eos",
        "stop",
        "logprobs",
        "suffix",
        "response_format",
        "reasoning_effort",
        "chat_template_kwargs",
        "previous_response_id",
        "conversation",
        "truncation",
        "modalities",
        "audio",
    ];
    for option in every {
        for api in [Api::Responses, Api::Messages] {
            let body = format!(r#"{{"input":"x","messages":[],"{option}":null}}"#);
            refused(api, &body, "invalid_request", &unsupported(option));
        }
    }
    for (api, option) in [
        (Api::Responses, "stop_sequences"),
        (Api::Responses, "thinking"),
        (Api::Responses, "output_config"),
        (Api::Messages, "include"),
        (Api::Messages, "top_logprobs"),
        (Api::Messages, "parallel_tool_calls"),
        (Api::Messages, "text"),
        (Api::Messages, "reasoning"),
    ] {
        refused(api, &format!(r#"{{"{option}":null}}"#), "invalid_request", &unsupported(option));
    }
    for (option, message) in [
        (r#""model":1"#, "'model' must be a string"),
        (r#""stream":1"#, "'stream' must be a boolean"),
        (r#""echo":true"#, "'echo' must be false"),
        (r#""store":0"#, "'store' must be false"),
        (r#""background":true"#, "'background' must be false"),
        (r#""n":true"#, "only 'n=1' is supported"),
        (r#""best_of":2"#, "only 'best_of=1' is supported"),
    ] {
        for api in [Api::Responses, Api::Messages] {
            refused(
                api,
                &format!(r#"{{"input":"x","messages":[],{option}}}"#),
                "invalid_request",
                message,
            );
        }
    }
    for api in [Api::Responses, Api::Messages] {
        let body = r#"{"input":"x","messages":[],"model":"x","stop":1}"#;
        let missing = rejected(404, "model_not_found", "requested model is not loaded");
        assert_eq!(run_api(api, body, &mut Fake::default()).err(), Some(missing));
    }
    // Of several, the first check decides: the model, the flags, the counts,
    // the options, the name of the limit, the limit.
    let message = "'store' must be false";
    refused(
        Api::Responses,
        r#"{"max_tokens":0,"stop":1,"n":2,"store":true}"#,
        "invalid_request",
        message,
    );
    let message = "only 'n=1' is supported";
    refused(Api::Responses, r#"{"max_tokens":0,"stop":1,"n":2}"#, "invalid_request", message);
    refused(
        Api::Responses,
        r#"{"max_tokens":0,"stop":1}"#,
        "invalid_request",
        &unsupported("stop"),
    );
    let message = "use 'max_output_tokens' on this endpoint";
    refused(
        Api::Responses,
        r#"{"max_tokens":0,"max_output_tokens":0}"#,
        "invalid_request",
        message,
    );
    let message = "'max_tokens' must be an integer between 1 and 4294967295";
    refused(Api::Messages, r#"{"max_tokens":0,"top_p":2}"#, "invalid_request", message);
    let message = "'top_p' must be between 0.000000 and 1.000000";
    refused(Api::Messages, r#"{"max_tokens":1,"top_p":2}"#, "invalid_top_p", message);
}

#[test]
fn responses_and_messages_read_the_limit_and_the_logprobs() {
    let defaults = Defaults { max_tokens: 7, ..Defaults::default() };
    let read = |api, body: &str| {
        let mut host = Fake::default();
        let draft = decode(api, body.as_bytes(), &defaults, &mut host).unwrap();
        assert_eq!(host.sampling.len(), 1);
        (draft.max_tokens, draft.logprobs)
    };
    assert_eq!(
        read(Api::Messages, r#"{"messages":[{"role":"user","content":"a"}]}"#),
        (Some(7), None)
    );
    assert_eq!(
        read(Api::Responses, r#"{"input":"x","max_output_tokens":2}"#),
        (Some(2), Some(None))
    );
    // What each endpoint reads, and flags with their default value.
    let flags = r#""model":"","stream":true,"echo":false,"store":null,"background":false,"n":1.0,"best_of":1"#;
    let body = format!(
        r#"{{"input":"x","text":{{}},"reasoning":{{}},"tools":[],"tool_choice":"auto","parallel_tool_calls":true,{flags}}}"#
    );
    assert_eq!(read(Api::Responses, &body), (Some(7), Some(None)));
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"a"}}],"max_tokens":4294967295,"stop_sequences":["a"],"thinking":{{"type":"disabled"}},"output_config":{{}},"tools":[],"tool_choice":{{"type":"auto"}},{flags}}}"#
    );
    assert_eq!(read(Api::Messages, &body), (Some(4294967295), None));
    for (options, logprobs) in [
        (r#""include":null,"top_logprobs":20"#, None),
        (r#""include":["reasoning.encrypted_content"]"#, None),
        (r#""include":["message.output_text.logprobs"],"top_logprobs":null"#, Some(0)),
        (r#""include":["a","message.output_text.logprobs"],"top_logprobs":20"#, Some(20)),
    ] {
        let body = format!(r#"{{"input":"x",{options}}}"#);
        assert_eq!(read(Api::Responses, &body), (Some(7), Some(logprobs)), "{options}");
    }
    for (options, code) in [
        (r#""include":"message.output_text.logprobs""#, "invalid_include"),
        (r#""include":[null]"#, "invalid_include"),
        (r#""include":["message.output_text.logprobs",false]"#, "invalid_include"),
        (r#""top_logprobs":-1"#, "invalid_top_logprobs"),
        (r#""top_logprobs":21"#, "invalid_top_logprobs"),
        (r#""top_logprobs":1.5"#, "invalid_top_logprobs"),
        (r#""top_logprobs":true"#, "invalid_top_logprobs"),
        (r#""top_logprobs":"3""#, "invalid_top_logprobs"),
    ] {
        let body = format!(r#"{{"input":"x",{options}}}"#);
        let failure = decode(Api::Responses, body.as_bytes(), &defaults, &mut Fake::default());
        let Err(Failure::Rejected(rejection)) = failure else { panic!("{options}") };
        assert_eq!((rejection.status, rejection.code), (400, code), "{options}");
    }
}

#[test]
fn messages_split_tool_turns() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Messages,
        r#"{"system":[{"type":"text","text":"s"}],"thinking":{"type":"enabled","budget_tokens":9},
            "tools":[{"name":"f","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"any","disable_parallel_tool_use":true},
            "messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"t"},
            {"type":"tool_use","id":"c","name":"f","input":{"x":1.0}}]},
            {"role":"user","content":[{"type":"text","text":"before"},
            {"type":"tool_result","tool_use_id":"c","content":"r"},{"type":"text","text":"after"}]}]}"#,
        &mut host,
    )
    .unwrap();
    let roles: Vec<Role> = draft.messages.iter().map(|m| m.role).collect();
    assert_eq!(roles, [Role::System, Role::Assistant, Role::User, Role::Tool, Role::User]);
    // Inputs are written canonically before they are read back.
    assert_eq!(draft.messages[1].calls[0].arguments[0].value, "1");
    assert_eq!(draft.reasoning.enabled, Some(true));
    assert_eq!(draft.reasoning.budget_tokens, Some(9));
    assert_eq!(draft.tools.parallel, Some(false));
    assert_eq!(
        run_api(Api::Messages, r#"{"output_config":{"x\u0000y":1}}"#, &mut host).err(),
        Some(rejected(400, "invalid_request", "unsupported output_config member: x"))
    );
}

#[test]
fn messages_apply_tool_changes_and_references() {
    let mut host = Fake::default();
    let tool = |name: &str| format!(r#"{{"name":"{name}","input_schema":{{"type":"object"}}}}"#);
    let body = format!(
        r#"{{"tools":[{},{}],"messages":[{{"role":"user","content":"find"}},
            {{"role":"assistant","content":[{{"type":"tool_use","id":"c","name":"a","input":{{}}}}]}},
            {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"c","content":[
              {{"type":"text","text":"found"}},{{"type":"tool_reference","tool_name":"b"}}]}}]}},
            {{"role":"system","content":[{{"type":"tool_removal","tool":{{"type":"tool_reference","name":"a"}}}},
              {{"type":"tool_addition","tool":{{"type":"tool_definition","definition":{}}}}}]}},
            {{"role":"system","content":[{{"type":"text","text":"note"}},
              {{"type":"tool_addition","tool":{{"type":"tool_reference","name":"a"}}}}]}},
            {{"role":"user","content":"go"}}]}}"#,
        tool("a"),
        tool("b"),
        tool("c")
    );
    let draft = run_api(Api::Messages, &body, &mut host).unwrap();
    let names: Vec<&str> = draft.tools.added.iter().map(|t| t.name.as_str()).collect();
    // A removed tool added back keeps its place; a defined tool follows.
    assert_eq!(names, ["a", "b", "c"]);
    assert_eq!(draft.messages[2].role, Role::Tool);
    assert_eq!(draft.messages[2].content, "found\nTool loaded: b\n");
    // The turn that held only changes adds no message; the other keeps its text.
    let roles: Vec<Role> = draft.messages.iter().map(|m| m.role).collect();
    assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool, Role::System, Role::User]);
    assert_eq!(draft.messages[3].content, "note");

    let removed = format!(
        r#"{{"tools":[{},{}],"messages":[{{"role":"system","content":[
            {{"type":"tool_removal","tool":{{"type":"tool_reference","name":"b"}}}}]}},
            {{"role":"user","content":"go"}}]}}"#,
        tool("a"),
        tool("b")
    );
    let draft = run_api(Api::Messages, &removed, &mut host).unwrap();
    let names: Vec<&str> = draft.tools.added.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a"]);
    // Removed, then defined again: declared, with the new definition.
    let redefined = format!(
        r#"{{"tools":[{}],"messages":[{{"role":"system","content":[
            {{"type":"tool_removal","tool":{{"type":"tool_reference","name":"a"}}}}]}},
            {{"role":"system","content":[{{"type":"tool_addition","tool":{{"type":"tool_definition",
              "definition":{{"name":"a","description":"new","input_schema":{{"type":"object"}}}}}}}}]}},
            {{"role":"user","content":"go"}}]}}"#,
        tool("a")
    );
    let draft = run_api(Api::Messages, &redefined, &mut host).unwrap();
    assert_eq!(draft.tools.added.len(), 1);
    assert_eq!(draft.tools.added[0].name, "a");
    assert_eq!(draft.tools.added[0].description, "new");

    for (body, message) in [
        (
            r#"{"messages":[{"role":"system","content":[{"type":"tool_removal","tool":{"type":"tool_reference","name":"x"}}]},{"role":"user","content":"go"}]}"#,
            "tool change references tool 'x', which is not declared in tools",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"x"}}]}]}"#,
            "tool_addition and tool_removal blocks are only allowed in messages with role \"system\"",
        ),
        (
            r#"{"messages":[{"role":"system","content":[{"type":"tool_removal","tool":{"type":"tool_reference","name":""}}]}]}"#,
            "a tool change needs a tool_reference with a name, or (tool_addition only) a tool_definition",
        ),
        (
            r#"{"messages":[{"role":"system","content":[{"type":"tool_removal","tool":{"type":"tool_definition","definition":{}}}]}]}"#,
            "a tool change needs a tool_reference with a name, or (tool_addition only) a tool_definition",
        ),
    ] {
        assert_eq!(
            run_api(Api::Messages, body, &mut host).err(),
            Some(rejected(400, "invalid_tools", message))
        );
    }
    let missing = r#"{"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"c","name":"a","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[{"type":"tool_reference"}]}]}]}"#;
    assert!(matches!(
        run_api(Api::Messages, missing, &mut host).err(),
        Some(Failure::Rejected(Rejection { status: 400, ref message, .. }))
            if message == "tool_reference blocks require a tool_name"
    ));
}

#[test]
fn accepted_drafts_emit_their_steps() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Responses,
        r#"{"input":[{"role":"user","content":"hi","name":"n"}]}"#,
        &mut host,
    )
    .unwrap();
    draft.emit(&mut host).unwrap();
    let ops: Vec<Op> = host.events.iter().map(|event| event.0).collect();
    assert_eq!(
        ops,
        [
            Op::MaxTokens,
            Op::Logprobs,
            Op::Stream,
            Op::ReasoningEnabled,
            Op::ReasoningEffort,
            Op::PreserveThinking,
            Op::BudgetTokens,
            Op::ConstrainedTools,
            Op::Message,
            Op::Content,
            Op::Name
        ]
    );
    assert_eq!(host.events[8].2, Role::User as i64);
}

#[test]
#[allow(unsafe_code)]
fn caller_errors_are_internal() {
    let defaults = GufoChatDefaults {
        model_id: GufoChatBytes { data: std::ptr::null(), len: 0 },
        reasoning: GufoChatReasoning {
            enabled: -1,
            effort: -1,
            preserve_thinking: -1,
            has_budget: 0,
            budget_tokens: 0,
        },
        lora_count: 0,
        max_tokens: 0,
    };
    let empty = GufoChatHost {
        serves_model: None,
        read_image: None,
        compile_schema: None,
        host_field: None,
        sampling: None,
        emit: None,
        reject: None,
    };
    let body = b"{}";
    // SAFETY: every pointer is valid or null; no callback runs.
    unsafe {
        let host: *const GufoChatHost = &empty;
        let context = std::ptr::null_mut();
        let call = |api, data: *const u8, len, defaults: *const GufoChatDefaults, host| {
            gufo_chat_decode(api, data, len, defaults, host, context)
        };
        assert_eq!(call(0, body.as_ptr(), 2, &defaults, host), GufoChatDecode::Internal);
        assert_eq!(call(9, body.as_ptr(), 2, &defaults, host), GufoChatDecode::Internal);
        assert_eq!(call(0, std::ptr::null(), 2, &defaults, host), GufoChatDecode::Internal);
        assert_eq!(call(0, body.as_ptr(), 2, std::ptr::null(), host), GufoChatDecode::Internal);
        let reasoning = GufoChatReasoning { effort: 99, ..defaults.reasoning };
        let bad = GufoChatDefaults { reasoning, ..defaults };
        assert_eq!(call(0, body.as_ptr(), 2, &bad, host), GufoChatDecode::Internal);
    }
}

/// The text and thought parts a message emits, as (thought, end).
fn parts_of(host: &Fake) -> Vec<(bool, i64)> {
    host.events
        .iter()
        .filter(|event| event.0 == Op::Part)
        .map(|event| (event.1 != 0, event.2))
        .collect()
}

// A turn written as blocks (Inkling 2) replays its thoughts in place: a Chat
// assistant message takes `thinking` parts among its text parts, after its
// `reasoning_content`, as the reference renderer reads them.
#[test]
fn chat_assistant_thinking_parts_keep_their_order() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Chat,
        r#"{"model":"m","messages":[{"role":"user","content":"q"},
            {"role":"assistant","reasoning_content":"R","content":[
            {"type":"text","text":"ab"},{"type":"thinking","thinking":"T"},
            {"type":"text","text":"c"}]}]}"#,
        &mut host,
    )
    .unwrap();
    let message = &draft.messages[1];
    assert_eq!((message.thought.as_str(), message.content.as_str()), ("RT", "abc"));
    draft.emit(&mut host).unwrap();
    assert_eq!(parts_of(&host), [(true, 1), (false, 2), (true, 2), (false, 3)]);

    let mut host = Fake::default();
    let refused = run_api(
        Api::Chat,
        r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"thinking","thinking":"T"}]}]}"#,
        &mut host,
    );
    assert!(
        format!("{refused:?}").contains("thinking content parts require an assistant message"),
        "{refused:?}"
    );
}

// Text parts keep their boundaries; the legacy shape (a thought, then one
// text) emits none.
#[test]
fn parts_emit_only_when_their_order_says_more() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Chat,
        r#"{"model":"m","messages":[
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"bc"}]},
            {"role":"assistant","reasoning_content":"R","content":[{"type":"text","text":"x"}]},
            {"role":"user","content":[{"type":"text","text":"only"}]}]}"#,
        &mut host,
    )
    .unwrap();
    draft.emit(&mut host).unwrap();
    assert_eq!(parts_of(&host), [(false, 1), (false, 3)]);
}

#[test]
fn messages_thinking_blocks_keep_their_order() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Messages,
        r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"q"},
            {"role":"assistant","content":[{"type":"text","text":"A"},
            {"type":"thinking","thinking":"T","signature":""},{"type":"text","text":"B"}]}]}"#,
        &mut host,
    )
    .unwrap();
    draft.emit(&mut host).unwrap();
    assert_eq!(parts_of(&host), [(false, 1), (true, 1), (false, 2)]);
}

// The Responses output of such a turn (reasoning, message, reasoning,
// message) replays as one assistant turn with its blocks in order.
#[test]
fn responses_later_thoughts_join_their_turn() {
    let mut host = Fake::default();
    let draft = run_api(
        Api::Responses,
        r#"{"model":"m","input":[{"role":"user","content":"q"},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"R"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"A"}]},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"T"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"B"}]},
            {"role":"user","content":"next"}]}"#,
        &mut host,
    )
    .unwrap();
    assert_eq!(draft.messages.len(), 3);
    let turn = &draft.messages[1];
    assert_eq!((turn.thought.as_str(), turn.content.as_str()), ("RT", "AB"));
    draft.emit(&mut host).unwrap();
    assert_eq!(parts_of(&host), [(true, 1), (false, 1), (true, 2), (false, 2)]);

    // An answer item that brings its own `reasoning_content` starts a turn,
    // as before parts existed, instead of slicing its text by thought ends.
    let mut host = Fake::default();
    let draft = run_api(
        Api::Responses,
        r#"{"model":"m","input":[{"role":"user","content":"q"},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"R"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"A"}]},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"T"}]},
            {"type":"message","role":"assistant","reasoning_content":"long thought",
             "content":[{"type":"output_text","text":"B"}]},
            {"role":"user","content":"next"}]}"#,
        &mut host,
    )
    .unwrap();
    assert_eq!(draft.messages.len(), 4);
    let turn = &draft.messages[1];
    assert_eq!((turn.thought.as_str(), turn.content.as_str()), ("RT", "A"));
    assert_eq!(
        (draft.messages[2].thought.as_str(), draft.messages[2].content.as_str()),
        ("long thought", "B")
    );
    draft.emit(&mut host).unwrap();
}
