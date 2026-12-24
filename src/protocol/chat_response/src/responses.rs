//! OpenAI Responses API (`/v1/responses`) streaming and buffered output state machine.

use std::collections::BTreeMap;

use gufo_json::access::member_str;
use gufo_json::{Object, Value};

use crate::chat::{FinishReason, ToolDelta};
use crate::format::*;
use crate::metrics::Metrics;

pub struct ResponsesConfig {
    pub id: String,
    pub created_at: i64,
    pub model: String,
    pub parallel_tool_calls: bool,
    pub tool_choice: String,
    pub forced_tool_name: String,
    pub tool_definitions_json: Vec<String>,
    pub namespaces: BTreeMap<String, String>,
    pub cache_persist: bool,
    pub top_logprobs: Option<u32>,
}

pub struct ResponsesOutput {
    streaming: bool,
    namespaces: BTreeMap<String, String>,
    cache_persist: bool,
    response: Object,
    item: Object,
    tool: Option<Object>,
    tool_arguments: String,
    text: String,
    logprobs: Vec<Value>,
    stream_logprobs: Vec<Value>,
    sequence: usize,
    output_index: usize,
    active: bool,
    reasoning: bool,
    connected: bool,
    unfinished_tool: bool,
    scratch: String,
}

impl ResponsesOutput {
    pub fn new(config: ResponsesConfig, streaming: bool) -> Made<Self> {
        let mut response = Object::new();
        push_member(&mut response, "id", Value::String(config.id))?;
        push_member(&mut response, "object", string("response")?)?;
        push_member(&mut response, "created_at", num_i64(config.created_at))?;
        push_member(&mut response, "model", Value::String(config.model))?;
        push_member(&mut response, "status", string("in_progress")?)?;
        push_member(&mut response, "error", Value::Null)?;
        push_member(&mut response, "incomplete_details", Value::Null)?;
        push_member(&mut response, "usage", Value::Null)?;
        push_member(&mut response, "output", Value::Array(Vec::new()))?;
        push_member(&mut response, "store", Value::Bool(false))?;
        push_member(&mut response, "parallel_tool_calls", Value::Bool(config.parallel_tool_calls))?;
        if !config.forced_tool_name.is_empty() {
            let mut tc = Object::new();
            push_member(&mut tc, "type", string("function")?)?;
            push_member(&mut tc, "name", Value::String(config.forced_tool_name))?;
            push_member(&mut response, "tool_choice", Value::Object(tc))?;
        } else {
            push_member(&mut response, "tool_choice", Value::String(config.tool_choice))?;
        }
        let mut tools = Vec::new();
        tools.try_reserve_exact(config.tool_definitions_json.len())?;
        for def_json in &config.tool_definitions_json {
            if let Some(Value::Object(def)) = parse_json(def_json)?
                && let Some(Value::Object(func)) = def.get("function")
            {
                let mut func = copy_object(func)?;
                set_member(&mut func, "type", string("function")?)?;
                tools.push(Value::Object(func));
            }
        }
        push_member(&mut response, "tools", Value::Array(tools))?;
        if let Some(count) = config.top_logprobs {
            push_member(&mut response, "top_logprobs", num_usize(count as usize))?;
        }

        Ok(Self {
            streaming,
            namespaces: config.namespaces,
            cache_persist: config.cache_persist,
            response,
            item: Object::new(),
            tool: None,
            tool_arguments: String::new(),
            text: String::new(),
            logprobs: Vec::new(),
            stream_logprobs: Vec::new(),
            sequence: 0,
            output_index: 0,
            active: false,
            reasoning: false,
            connected: true,
            unfinished_tool: false,
            scratch: String::with_capacity(256),
        })
    }

    pub fn begin(&mut self, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        Ok(self.lifecycle("response.created", write)?
            && self.lifecycle("response.in_progress", write)?)
    }

    pub fn progress(
        &mut self,
        prompt_progress_json: &str,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<bool> {
        let mut event = Object::new();
        push_member(&mut event, "type", string("response.in_progress")?)?;
        push_member(&mut event, "response", Value::Object(copy_object(&self.response)?))?;
        if let Some(progress) = parse_json(prompt_progress_json)? {
            push_member(&mut event, "prompt_progress", progress)?;
        }
        self.emit(event, write)
    }

    pub fn append(
        &mut self,
        text: &str,
        reasoning: bool,
        item_id: &str,
        logprobs_json: &str,
        stream_logprobs_json: &str,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<bool> {
        if text.is_empty() {
            return Ok(true);
        }
        if !self.close_tool("incomplete", write)? {
            return Ok(false);
        }
        if !self.active || self.reasoning != reasoning {
            if !self.close_item("completed", write)? {
                return Ok(false);
            }
            self.reasoning = reasoning;
            self.active = true;
            let mut item = Object::new();
            push_member(&mut item, "id", string(item_id)?)?;
            push_member(
                &mut item,
                "type",
                string(if reasoning { "reasoning" } else { "message" })?,
            )?;
            push_member(&mut item, "status", string("in_progress")?)?;
            push_member(
                &mut item,
                if reasoning { "summary" } else { "content" },
                Value::Array(Vec::new()),
            )?;
            if !reasoning {
                push_member(&mut item, "role", string("assistant")?)?;
            }
            self.item = item;
            let mut added = self.indexed_event("response.output_item.added")?;
            push_member(&mut added, "item", Value::Object(copy_object(&self.item)?))?;
            if !self.emit(added, write)? {
                return Ok(false);
            }
            self.text.clear();
            self.logprobs.clear();
            self.stream_logprobs.clear();
            let mut part = self.part_event(if reasoning {
                "response.reasoning_summary_part.added"
            } else {
                "response.content_part.added"
            })?;
            push_member(&mut part, "part", self.part()?)?;
            if !self.emit(part, write)? {
                return Ok(false);
            }
        }
        push(&mut self.text, text)?;
        if !reasoning && !logprobs_json.is_empty() {
            if let Some(Value::Array(entries)) = parse_json(logprobs_json)? {
                self.logprobs.try_reserve(entries.len())?;
                self.logprobs.extend(entries);
            }
            if !stream_logprobs_json.is_empty()
                && stream_logprobs_json != "[]"
                && let Some(Value::Array(entries)) = parse_json(stream_logprobs_json)?
            {
                self.stream_logprobs.try_reserve(entries.len())?;
                self.stream_logprobs.extend(entries);
            }
        }
        if !self.streaming {
            return Ok(true);
        }
        if !self.connected {
            return Ok(false);
        }
        let seq = self.sequence;
        self.sequence += 1;
        let kind = if reasoning {
            "response.reasoning_summary_text.delta"
        } else {
            "response.output_text.delta"
        };
        let idx_field = if reasoning { "summary_index" } else { "content_index" };
        let item_id = member_str(&self.item, "id");
        self.scratch.clear();
        append(
            &mut self.scratch,
            format_args!(
                "event: {kind}\ndata: {{\"type\":\"{kind}\",\"output_index\":{},\"item_id\":\"",
                self.output_index
            ),
        )?;
        push_json_escaped(&mut self.scratch, item_id)?;
        append(&mut self.scratch, format_args!("\",\"{idx_field}\":0,\"delta\":\""))?;
        push_json_escaped(&mut self.scratch, text)?;
        push(&mut self.scratch, "\"")?;
        if !reasoning {
            push(&mut self.scratch, ",\"logprobs\":")?;
            if stream_logprobs_json.is_empty() {
                push(&mut self.scratch, "[]")?;
            } else {
                push(&mut self.scratch, stream_logprobs_json)?;
            }
        }
        append(&mut self.scratch, format_args!(",\"sequence_number\":{seq}}}\n\n"))?;
        self.connected = write(&self.scratch);
        Ok(self.connected)
    }

    pub fn tool(
        &mut self,
        call: &ToolDelta<'_>,
        fc_id: &str,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<bool> {
        if !call.id.is_empty() {
            if !self.close_item("completed", write)? {
                return Ok(false);
            }
            let mut tool = Object::new();
            push_member(&mut tool, "id", string(fc_id)?)?;
            push_member(&mut tool, "type", string("function_call")?)?;
            push_member(&mut tool, "call_id", string(call.id)?)?;
            push_member(&mut tool, "name", string(call.name)?)?;
            if let Some(ns) = self.namespaces.get(call.name) {
                push_member(&mut tool, "namespace", string(ns)?)?;
            }
            push_member(&mut tool, "arguments", Value::String(String::new()))?;
            push_member(&mut tool, "status", string("in_progress")?)?;
            self.tool_arguments.clear();
            let mut added = self.indexed_event("response.output_item.added")?;
            push_member(&mut added, "item", Value::Object(copy_object(&tool)?))?;
            self.tool = Some(tool);
            if !self.emit(added, write)? {
                return Ok(false);
            }
        }
        push(&mut self.tool_arguments, call.arguments)?;
        if !call.arguments.is_empty()
            && let Some(tool) = &self.tool
            && self.streaming
        {
            if !self.connected {
                return Ok(false);
            }
            let seq = self.sequence;
            self.sequence += 1;
            let item_id = member_str(tool, "id");
            self.scratch.clear();
            append(
                &mut self.scratch,
                format_args!(
                    "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"output_index\":{},\"item_id\":\"",
                    self.output_index
                ),
            )?;
            push_json_escaped(&mut self.scratch, item_id)?;
            push(&mut self.scratch, "\",\"delta\":\"")?;
            push_json_escaped(&mut self.scratch, call.arguments)?;
            append(&mut self.scratch, format_args!("\",\"sequence_number\":{seq}}}\n\n"))?;
            self.connected = write(&self.scratch);
            if !self.connected {
                return Ok(false);
            }
        }
        if call.complete { self.close_tool("completed", write) } else { Ok(true) }
    }

    pub fn complete(
        &mut self,
        finish_reason: FinishReason,
        metrics: &Metrics,
        write: &mut dyn FnMut(&str) -> bool,
    ) -> Made<(String, bool)> {
        let limited = finish_reason == FinishReason::Length;
        self.close_tool("incomplete", write)?;
        self.close_item(if limited { "incomplete" } else { "completed" }, write)?;
        let status = if limited || self.unfinished_tool { "incomplete" } else { "completed" };
        set_member(&mut self.response, "status", string(status)?)?;
        if limited {
            let mut details = Object::new();
            push_member(&mut details, "reason", string("max_output_tokens")?)?;
            set_member(&mut self.response, "incomplete_details", Value::Object(details))?;
        } else if self.unfinished_tool {
            set_member(&mut self.response, "incomplete_details", Value::Object(Object::new()))?;
        }
        let mut in_details = Object::new();
        push_member(&mut in_details, "cached_tokens", num_usize(metrics.cached_prompt_tokens))?;
        push_member(&mut in_details, "cache_write_tokens", num_usize(metrics.prefill_tokens))?;
        let mut out_details = Object::new();
        push_member(&mut out_details, "reasoning_tokens", num_usize(metrics.reasoning_tokens))?;
        let mut usage = Object::new();
        push_member(&mut usage, "input_tokens", num_usize(metrics.prompt_tokens))?;
        push_member(&mut usage, "input_tokens_details", Value::Object(in_details))?;
        push_member(&mut usage, "output_tokens", num_usize(metrics.completion_tokens))?;
        push_member(&mut usage, "output_tokens_details", Value::Object(out_details))?;
        push_member(
            &mut usage,
            "total_tokens",
            num_usize(metrics.prompt_tokens.saturating_add(metrics.completion_tokens)),
        )?;
        set_member(&mut self.response, "usage", Value::Object(usage))?;
        set_member(&mut self.response, "timings", metrics.timings_value()?)?;
        set_member(&mut self.response, "cache_persist", Value::Bool(self.cache_persist))?;
        let ok = self.lifecycle(
            if limited || self.unfinished_tool {
                "response.incomplete"
            } else {
                "response.completed"
            },
            write,
        )?;
        let body = dump_json(&Value::Object(std::mem::take(&mut self.response)))?;
        Ok((body, ok))
    }

    pub fn fail(&mut self, message: &str, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        set_member(&mut self.response, "status", string("failed")?)?;
        let mut err = Object::new();
        push_member(&mut err, "code", string("server_error")?)?;
        push_member(&mut err, "message", string(message)?)?;
        set_member(&mut self.response, "error", Value::Object(err))?;
        self.lifecycle("response.failed", write)
    }

    fn close_tool(&mut self, status: &str, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        let Some(mut tool) = self.tool.take() else {
            return Ok(self.connected);
        };
        if status == "incomplete" {
            self.unfinished_tool = true;
        }
        let mut done = self.indexed_event("response.function_call_arguments.done")?;
        push_member(&mut done, "item_id", string(member_str(&tool, "id"))?)?;
        push_member(&mut done, "name", string(member_str(&tool, "name"))?)?;
        push_member(&mut done, "arguments", string(&self.tool_arguments)?)?;
        if !self.emit(done, write)? {
            return Ok(false);
        }
        set_member(&mut tool, "arguments", string(&self.tool_arguments)?)?;
        set_member(&mut tool, "status", string(status)?)?;
        let mut closed = self.indexed_event("response.output_item.done")?;
        push_member(&mut closed, "item", Value::Object(copy_object(&tool)?))?;
        if let Some(Value::Array(output)) = self.response.get_mut("output") {
            output.try_reserve(1)?;
            output.push(Value::Object(tool));
        }
        self.output_index += 1;
        self.emit(closed, write)
    }

    fn close_item(&mut self, status: &str, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        if !self.active {
            return Ok(self.connected);
        }
        let mut done = self.part_event(if self.reasoning {
            "response.reasoning_summary_text.done"
        } else {
            "response.output_text.done"
        })?;
        push_member(&mut done, "text", string(&self.text)?)?;
        if !self.reasoning {
            push_member(&mut done, "logprobs", Value::Array(copy_values(&self.stream_logprobs)?))?;
        }
        if !self.emit(done, write)? {
            return Ok(false);
        }
        let part = self.part()?;
        let mut part_done = self.part_event(if self.reasoning {
            "response.reasoning_summary_part.done"
        } else {
            "response.content_part.done"
        })?;
        push_member(&mut part_done, "part", copy_value(&part)?)?;
        if !self.emit(part_done, write)? {
            return Ok(false);
        }
        let key = if self.reasoning { "summary" } else { "content" };
        if let Some(Value::Array(arr)) = self.item.get_mut(key) {
            arr.try_reserve(1)?;
            arr.push(part);
        }
        set_member(&mut self.item, "status", string(status)?)?;
        let mut item_done = self.indexed_event("response.output_item.done")?;
        push_member(&mut item_done, "item", Value::Object(copy_object(&self.item)?))?;
        if let Some(Value::Array(output)) = self.response.get_mut("output") {
            output.try_reserve(1)?;
            output.push(Value::Object(copy_object(&self.item)?));
        }
        self.active = false;
        self.output_index += 1;
        self.emit(item_done, write)
    }

    fn indexed_event(&self, kind: &str) -> Made<Object> {
        let mut event = Object::new();
        push_member(&mut event, "type", string(kind)?)?;
        push_member(&mut event, "output_index", num_usize(self.output_index))?;
        Ok(event)
    }

    fn part_event(&self, kind: &str) -> Made<Object> {
        let mut event = self.indexed_event(kind)?;
        push_member(&mut event, "item_id", string(member_str(&self.item, "id"))?)?;
        push_member(
            &mut event,
            if self.reasoning { "summary_index" } else { "content_index" },
            num_usize(0),
        )?;
        Ok(event)
    }

    fn part(&self) -> Made<Value> {
        let mut part = Object::new();
        push_member(
            &mut part,
            "type",
            string(if self.reasoning { "summary_text" } else { "output_text" })?,
        )?;
        push_member(&mut part, "text", string(&self.text)?)?;
        if !self.reasoning {
            push_member(&mut part, "annotations", Value::Array(Vec::new()))?;
            push_member(&mut part, "logprobs", Value::Array(copy_values(&self.logprobs)?))?;
        }
        Ok(Value::Object(part))
    }

    fn lifecycle(&mut self, kind: &str, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        if !self.streaming {
            return Ok(true);
        }
        if !self.connected {
            return Ok(false);
        }
        let seq = self.sequence;
        self.sequence += 1;
        self.scratch.clear();
        append(
            &mut self.scratch,
            format_args!("event: {kind}\ndata: {{\"type\":\"{kind}\",\"response\":"),
        )?;
        // Lent to a value and taken back, which spares a copy of the response.
        let response = Value::Object(std::mem::take(&mut self.response));
        let written = write_json(&response, &mut self.scratch);
        if let Value::Object(response) = response {
            self.response = response;
        }
        written?;
        append(&mut self.scratch, format_args!(",\"sequence_number\":{seq}}}\n\n"))?;
        self.connected = write(&self.scratch);
        Ok(self.connected)
    }

    fn emit(&mut self, mut event: Object, write: &mut dyn FnMut(&str) -> bool) -> Made<bool> {
        if !self.streaming {
            return Ok(true);
        }
        if !self.connected {
            return Ok(false);
        }
        let seq = self.sequence;
        self.sequence += 1;
        push_member(&mut event, "sequence_number", num_usize(seq))?;
        let kind = copy_text(member_str(&event, "type"))?;
        let frame = named_sse_frame(&kind, &Value::Object(event))?;
        self.connected = write(&frame);
        Ok(self.connected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_stream_and_complete() {
        let cfg = ResponsesConfig {
            id: "resp_1".into(),
            created_at: 100,
            model: "qwen".into(),
            parallel_tool_calls: false,
            tool_choice: "none".into(),
            forced_tool_name: String::new(),
            tool_definitions_json: Vec::new(),
            namespaces: BTreeMap::new(),
            cache_persist: true,
            top_logprobs: None,
        };
        let mut out = ResponsesOutput::new(cfg, true).unwrap();
        let mut frames = Vec::new();
        let mut collect = |s: &str| {
            frames.push(s.to_string());
            true
        };
        assert!(out.begin(&mut collect).unwrap());
        assert!(out.append("Hello", false, "msg_1", "", "", &mut collect).unwrap());
        let (body, ok) =
            out.complete(FinishReason::Stop, &Metrics::default(), &mut collect).unwrap();
        assert!(ok);
        assert!(body.contains(r#""status":"completed""#));
        assert!(frames[0].starts_with("event: response.created\n"));
        assert!(frames.last().unwrap().starts_with("event: response.completed\n"));
    }
}
