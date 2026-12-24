//! Anthropic Messages API (`/v1/messages`) streaming and buffered output state machine.

use gufo_json::{Limits, Numbers, Object, Value, ValueError, dump, parse_value};

use crate::chat::{FinishReason, ToolDelta};
use crate::format::*;
use crate::metrics::Metrics;

pub struct AnthropicOutput {
    streaming: bool,
    message: Object,
    tool: Option<Object>,
    tool_arguments: String,
    text: String,
    held: String,
    index: usize,
    active: bool,
    reasoning: bool,
    tool_use: bool,
    connected: bool,
    /// Why the arguments of a complete call are not JSON.
    invalid_arguments: Option<String>,
    scratch: String,
}

impl AnthropicOutput {
    pub fn new(id: String, model: String, streaming: bool) -> Made<Self> {
        let mut usage = Object::new();
        push_member(&mut usage, "input_tokens", num_usize(0))?;
        push_member(&mut usage, "output_tokens", num_usize(0))?;

        let mut message = Object::new();
        push_member(&mut message, "id", Value::String(id))?;
        push_member(&mut message, "type", string("message")?)?;
        push_member(&mut message, "role", string("assistant")?)?;
        push_member(&mut message, "model", Value::String(model))?;
        push_member(&mut message, "content", Value::Array(Vec::new()))?;
        push_member(&mut message, "stop_reason", Value::Null)?;
        push_member(&mut message, "stop_sequence", Value::Null)?;
        push_member(&mut message, "usage", Value::Object(usage))?;

        Ok(Self {
            streaming,
            message,
            tool: None,
            tool_arguments: String::new(),
            text: String::new(),
            held: String::new(),
            index: 0,
            active: false,
            reasoning: false,
            tool_use: false,
            connected: true,
            invalid_arguments: None,
            scratch: String::with_capacity(256),
        })
    }

    pub fn begin(&mut self, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        let mut event = Self::event("message_start")?;
        push_member(&mut event, "message", Value::Object(copy_object(&self.message)?))?;
        self.emit(event, write)
    }

    pub fn append(
        &mut self,
        text: &str,
        reasoning: bool,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<bool> {
        if !text.is_empty() && !self.close_tool(false, write)? {
            return Ok(false);
        }
        if (!self.active || self.reasoning != reasoning) && !self.close_block(write)? {
            return Ok(false);
        }
        let owned_piece;
        let text: &str = if reasoning {
            let trimmed = if !self.active || !self.reasoning {
                trim_leading_ascii_whitespace(text)
            } else {
                text
            };
            let body = trim_trailing_ascii_whitespace(trimmed);
            if body.is_empty() {
                push(&mut self.held, trimmed)?;
                return Ok(true);
            }
            let trailing = &trimmed[body.len()..];
            let mut piece = std::mem::replace(&mut self.held, copy_text(trailing)?);
            push(&mut piece, body)?;
            owned_piece = piece;
            &owned_piece
        } else {
            text
        };
        if text.is_empty() {
            return Ok(true);
        }
        if !self.active || self.reasoning != reasoning {
            self.reasoning = reasoning;
            self.active = true;
            self.text.clear();
            let block = self.block()?;
            if !self.emit(self.block_start(block)?, write)? {
                return Ok(false);
            }
        }
        push(&mut self.text, text)?;
        if !self.streaming {
            return Ok(true);
        }
        if !self.connected {
            return Ok(false);
        }
        let (delta_type, field) =
            if reasoning { ("thinking_delta", "thinking") } else { ("text_delta", "text") };
        self.scratch.clear();
        append(
            &mut self.scratch,
            format_args!(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"{delta_type}\",\"{field}\":\"",
                self.index
            ),
        )?;
        push_json_escaped(&mut self.scratch, text)?;
        push(&mut self.scratch, "\"}}\n\n")?;
        self.connected = write(&self.scratch);
        Ok(self.connected)
    }

    pub fn tool(
        &mut self,
        call: &ToolDelta<'_>,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<bool> {
        if !call.id.is_empty() {
            if !self.close_block(write)? {
                return Ok(false);
            }
            let mut tool = Object::new();
            push_member(&mut tool, "type", string("tool_use")?)?;
            push_member(&mut tool, "id", string(call.id)?)?;
            push_member(&mut tool, "name", string(call.name)?)?;
            push_member(&mut tool, "input", Value::Object(Object::new()))?;
            self.tool_arguments.clear();
            let start = self.block_start(Value::Object(copy_object(&tool)?))?;
            self.tool = Some(tool);
            if !self.emit(start, write)? {
                return Ok(false);
            }
        }
        push(&mut self.tool_arguments, call.arguments)?;
        if !call.arguments.is_empty() && self.streaming {
            if !self.connected {
                return Ok(false);
            }
            self.scratch.clear();
            append(
                &mut self.scratch,
                format_args!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"",
                    self.index
                ),
            )?;
            push_json_escaped(&mut self.scratch, call.arguments)?;
            push(&mut self.scratch, "\"}}\n\n")?;
            self.connected = write(&self.scratch);
            if !self.connected {
                return Ok(false);
            }
        }
        if call.complete { self.close_tool(true, write) } else { Ok(true) }
    }

    /// The parse error of a complete call's arguments, once `tool` failed on it.
    pub fn take_invalid_arguments(&mut self) -> Option<String> {
        self.invalid_arguments.take()
    }

    pub fn complete(
        &mut self,
        finish_reason: FinishReason,
        stop_sequence: &str,
        metrics: &Metrics,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<(String, bool)> {
        self.close_tool(false, write)?;
        self.close_block(write)?;
        let empty_content =
            self.message.get("content").and_then(Value::as_array).is_some_and(<[Value]>::is_empty);
        if empty_content {
            self.text.clear();
            self.reasoning = false;
            self.active = true;
            let block = self.block()?;
            self.emit(self.block_start(block)?, write)?;
            self.close_block(write)?;
        }
        let stop_reason = match finish_reason {
            FinishReason::StopSequence => "stop_sequence",
            FinishReason::Length => "max_tokens",
            FinishReason::Stop => {
                if self.tool_use {
                    "tool_use"
                } else {
                    "end_turn"
                }
            }
        };
        let stop_seq_val = if finish_reason == FinishReason::StopSequence {
            string(stop_sequence)?
        } else {
            Value::Null
        };
        set_member(&mut self.message, "stop_reason", string(stop_reason)?)?;
        set_member(&mut self.message, "stop_sequence", copy_value(&stop_seq_val)?)?;

        let uncached = metrics.prompt_tokens.saturating_sub(metrics.cached_prompt_tokens);
        let mut usage = Object::new();
        push_member(&mut usage, "input_tokens", num_usize(uncached))?;
        push_member(&mut usage, "output_tokens", num_usize(metrics.completion_tokens))?;
        push_member(&mut usage, "cache_creation_input_tokens", num_usize(0))?;
        push_member(
            &mut usage,
            "cache_read_input_tokens",
            num_usize(metrics.cached_prompt_tokens),
        )?;
        set_member(&mut self.message, "usage", Value::Object(copy_object(&usage)?))?;
        set_member(&mut self.message, "timings", metrics.timings_value()?)?;

        let mut delta_inner = Object::new();
        push_member(&mut delta_inner, "stop_reason", string(stop_reason)?)?;
        push_member(&mut delta_inner, "stop_sequence", stop_seq_val)?;
        let mut delta = Self::event("message_delta")?;
        push_member(&mut delta, "delta", Value::Object(delta_inner))?;
        push_member(&mut delta, "usage", Value::Object(usage))?;
        let ok = if self.emit(delta, write)? {
            self.emit(Self::event("message_stop")?, write)?
        } else {
            false
        };
        // A tool's input keeps the digits the model wrote, as the streamed
        // reply does; every other number here is already canonical.
        let body = dump(&Value::Object(std::mem::take(&mut self.message)), Numbers::AsParsed)?;
        Ok((body, ok))
    }

    pub fn fail(&mut self, message: &str, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        let mut err = Object::new();
        push_member(&mut err, "type", string("api_error")?)?;
        push_member(&mut err, "message", string(message)?)?;
        let mut event = Self::event("error")?;
        push_member(&mut event, "error", Value::Object(err))?;
        self.emit(event, write)
    }

    fn close_tool(&mut self, complete: bool, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        let Some(mut tool) = self.tool.take() else {
            return Ok(self.connected);
        };
        if complete {
            match parse_value(self.tool_arguments.as_bytes(), Limits::NONE) {
                Ok(parsed) => set_member(&mut tool, "input", parsed)?,
                Err(error) => {
                    self.invalid_arguments = Some(match error {
                        ValueError::Rejected(reason) => format!("JSON parse error: {reason}"),
                        ValueError::NoMemory => return Err(NoMemory),
                        ValueError::TooLarge => "out of memory".to_string(),
                        ValueError::Internal => "JSON parser failed".to_string(),
                    });
                    return Ok(false);
                }
            }
            self.tool_use = true;
        }
        if let Some(Value::Array(content)) = self.message.get_mut("content") {
            content.try_reserve(1)?;
            content.push(Value::Object(tool));
        }
        self.block_stop(write)
    }

    fn event(kind: &str) -> Made<Object> {
        let mut event = Object::new();
        push_member(&mut event, "type", string(kind)?)?;
        Ok(event)
    }

    fn block(&self) -> Made<Value> {
        let mut block = Object::new();
        push_member(&mut block, "type", string(if self.reasoning { "thinking" } else { "text" })?)?;
        push_member(
            &mut block,
            if self.reasoning { "thinking" } else { "text" },
            string(&self.text)?,
        )?;
        if self.reasoning {
            push_member(&mut block, "signature", Value::String(String::new()))?;
        }
        Ok(Value::Object(block))
    }

    fn block_start(&self, block: Value) -> Made<Object> {
        let mut event = Self::event("content_block_start")?;
        push_member(&mut event, "index", num_usize(self.index))?;
        push_member(&mut event, "content_block", block)?;
        Ok(event)
    }

    fn block_stop(&mut self, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        let mut event = Self::event("content_block_stop")?;
        push_member(&mut event, "index", num_usize(self.index))?;
        self.index += 1;
        self.emit(event, write)
    }

    fn close_block(&mut self, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        self.held.clear();
        if !self.active {
            return Ok(self.connected);
        }
        let block = self.block()?;
        if let Some(Value::Array(content)) = self.message.get_mut("content") {
            content.try_reserve(1)?;
            content.push(block);
        }
        self.active = false;
        self.block_stop(write)
    }

    fn emit(&mut self, event: Object, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        if !self.streaming {
            return Ok(true);
        }
        if !self.connected {
            return Ok(false);
        }
        let kind = copy_text(event.get("type").and_then(Value::as_str).unwrap_or(""))?;
        let frame = named_sse_frame(&kind, &Value::Object(event))?;
        self.connected = write(&frame);
        Ok(self.connected)
    }
}

fn is_c_space(b: u8) -> bool {
    b.is_ascii_whitespace() || b == 0x0b
}

fn trim_leading_ascii_whitespace(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    &s[i..]
}

fn trim_trailing_ascii_whitespace(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 && is_c_space(bytes[end - 1]) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_thinking_whitespace_and_text_blocks() {
        let mut out = AnthropicOutput::new("msg_1".into(), "qwen".into(), true).unwrap();
        let mut frames = Vec::new();
        let mut collect = |s: &str| {
            frames.push(s.to_string());
            true
        };
        assert!(out.begin(&mut collect).unwrap());
        assert!(out.append("  think ", true, &mut collect).unwrap());
        assert!(out.append("more  ", true, &mut collect).unwrap());
        assert!(out.append("Hi", false, &mut collect).unwrap());
        let (body, ok) =
            out.complete(FinishReason::Stop, "", &Metrics::default(), &mut collect).unwrap();
        assert!(ok);
        assert!(body.contains(r#""thinking":"think more""#));
        assert!(body.contains(r#""text":"Hi""#));
        assert!(frames.last().unwrap().starts_with("event: message_stop\n"));
    }

    fn call<'a>(id: &'a str, arguments: &'a str, complete: bool) -> ToolDelta<'a> {
        ToolDelta { index: 0, begin: !id.is_empty(), id, name: "f", arguments, complete }
    }

    #[test]
    fn anthropic_tool_input_keeps_number_digits() {
        let mut out = AnthropicOutput::new("msg_1".into(), "qwen".into(), false).unwrap();
        let mut ignore = |_: &str| true;
        assert!(out.tool(&call("toolu_1", r#"{"x":1.50,"#, false), &mut ignore).unwrap());
        let rest = r#""y":[1234567890123456789012345,{"z":-0}],"w":1E5}"#;
        assert!(out.tool(&call("", rest, true), &mut ignore).unwrap());
        let (body, _) =
            out.complete(FinishReason::Stop, "", &Metrics::default(), &mut ignore).unwrap();
        assert!(
            body.contains(r#""input":{"x":1.50,"y":[1234567890123456789012345,{"z":-0}],"w":1E5}"#),
            "{body}"
        );
        assert!(body.contains(r#""stop_reason":"tool_use""#));
    }

    /// Only the digits of a tool's input follow the model: the rest of the
    /// reply keeps its key order, escapes, spacing and number format.
    #[test]
    fn anthropic_reply_is_otherwise_canonical() {
        let mut out = AnthropicOutput::new("msg_1".into(), "qwen".into(), false).unwrap();
        let mut ignore = |_: &str| true;
        assert!(out.append("a\"b\\\n\u{1}\u{e9}/", false, &mut ignore).unwrap());
        let arguments = r#"{ "z" : "\u00e9\/\n" , "a" : [ 1 , true , null ] }"#;
        assert!(out.tool(&call("toolu_1", arguments, true), &mut ignore).unwrap());
        let metrics = Metrics {
            prompt_tokens: 7,
            cached_prompt_tokens: 2,
            completion_tokens: 3,
            timings_json: r#"{"prompt_ms":1.5,"predicted_n":3}"#.into(),
            ..Metrics::default()
        };
        let (body, _) = out.complete(FinishReason::Stop, "", &metrics, &mut ignore).unwrap();
        assert_eq!(
            body,
            concat!(
                r#"{"id":"msg_1","type":"message","role":"assistant","model":"qwen","content":["#,
                r#"{"type":"text","text":"a\"b\\\n\u0001"#,
                "\u{e9}",
                r#"/"},{"type":"tool_use","id":"toolu_1","name":"f","input":{"z":""#,
                "\u{e9}",
                r#"/\n","a":[1,true,null]}}],"stop_reason":"tool_use","stop_sequence":null,"#,
                r#""usage":{"input_tokens":5,"output_tokens":3,"cache_creation_input_tokens":0,"#,
                r#""cache_read_input_tokens":2},"timings":{"prompt_ms":1.5,"predicted_n":3}}"#
            )
        );
    }

    #[test]
    fn anthropic_invalid_complete_arguments_fail() {
        let mut out = AnthropicOutput::new("msg_1".into(), "qwen".into(), false).unwrap();
        let mut ignore = |_: &str| true;
        assert!(!out.tool(&call("toolu_1", r#"{"x":"#, true), &mut ignore).unwrap());
        let reason = out.take_invalid_arguments().expect("parse error");
        assert!(reason.starts_with("JSON parse error: "), "{reason}");
        assert!(out.take_invalid_arguments().is_none());
    }
}
