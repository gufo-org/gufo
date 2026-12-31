//! One response can span several continuous audio units.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexState {
    TurnBased,
    Listening,
    ReplyReady,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Turn {
    #[default]
    Ended,
    Continues,
    Yielded,
    /// The client cancelled after Respond had already returned.
    Interrupted,
}

type PreparedCall<'a> = (String, String, &'a FunctionCall);

impl Session {
    pub fn has_response(&self) -> bool {
        self.state.lock().expect("session lock").active_response.is_some()
    }

    pub(super) fn cancel_duplex_response(
        &self,
        state: &mut State,
        host: &mut dyn Host,
    ) -> Result<(), DispatchError> {
        if state.active_response.is_none() {
            return Ok(());
        }
        let outcome = ResponseOutcome { ok: true, cancelled: true, ..Default::default() };
        self.finish_unit(state, &outcome, &mut |event| host.send_event(event))
            .map_err(|Closed| DispatchError::Closed)
    }

    // Validate the entire batch before making any calls visible on the wire.
    fn prepare_calls<'a>(
        &self,
        state: &State,
        active: &ActiveResponse,
        calls: &'a [FunctionCall],
    ) -> Result<Vec<PreparedCall<'a>>, &'static str> {
        if active.duplex
            && calls.len() > MAX_PENDING_OUTPUTS.saturating_sub(state.pending_calls.len())
        {
            return Err("too many pending duplex calls");
        }
        let mut batch: Vec<PreparedCall<'a>> = Vec::new();
        for call in calls {
            let item = self.shared.next_item_id();
            let id = if active.duplex && !call.call_id.is_empty() {
                call.call_id.clone()
            } else {
                format!("call_{item}")
            };
            if active.duplex
                && (id.len() > MAX_NAME_BYTES
                    || id.contains('\0')
                    || state.pending_calls.contains(&id)
                    || batch.iter().any(|(_, other, _)| other == &id))
            {
                return Err("invalid or duplicate duplex call ID");
            }
            batch.push((item, id, call));
        }
        Ok(batch)
    }

    fn emit_calls(
        &self,
        state: &mut State,
        active: &mut ActiveResponse,
        calls: Vec<PreparedCall<'_>>,
        send: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(), Closed> {
        for (call_item, call_id, call) in calls {
            let index = active.output.len() as i64;
            if active.duplex {
                state.pending_calls.push(call_id.clone());
            }
            let mut entry = Object::new();
            push_member(&mut entry, "id", Value::String(call_item.clone()));
            push_member(&mut entry, "object", Value::String("realtime.item".to_string()));
            push_member(&mut entry, "type", Value::String("function_call".to_string()));
            push_member(&mut entry, "status", Value::String("in_progress".to_string()));
            push_member(&mut entry, "call_id", Value::String(call_id.clone()));
            push_member(&mut entry, "name", Value::String(call.name.clone()));
            push_member(&mut entry, "arguments", Value::String(String::new()));

            let mut added = Object::new();
            push_member(
                &mut added,
                "type",
                Value::String("response.output_item.added".to_string()),
            );
            push_member(&mut added, "response_id", Value::String(active.response_id.clone()));
            push_member(&mut added, "output_index", num_i64(index));
            push_member(&mut added, "item", Value::Object(entry.clone()));
            if !send(&self.shared.format_event(added)) {
                return Err(Closed);
            }

            let mut arguments = Object::new();
            push_member(
                &mut arguments,
                "type",
                Value::String("response.function_call_arguments.done".to_string()),
            );
            push_member(&mut arguments, "response_id", Value::String(active.response_id.clone()));
            push_member(&mut arguments, "item_id", Value::String(call_item.clone()));
            push_member(&mut arguments, "output_index", num_i64(index));
            push_member(&mut arguments, "call_id", Value::String(call_id));
            push_member(&mut arguments, "name", Value::String(call.name.clone()));
            push_member(&mut arguments, "arguments", Value::String(call.arguments.clone()));
            if !send(&self.shared.format_event(arguments)) {
                return Err(Closed);
            }

            set_member(&mut entry, "status", Value::String("completed".to_string()));
            set_member(&mut entry, "arguments", Value::String(call.arguments.clone()));
            let entry_val = Value::Object(entry);
            let mut done = Object::new();
            push_member(&mut done, "type", Value::String("response.output_item.done".to_string()));
            push_member(&mut done, "response_id", Value::String(active.response_id.clone()));
            push_member(&mut done, "output_index", num_i64(index));
            push_member(&mut done, "item", entry_val.clone());
            if !send(&self.shared.format_event(done)) {
                return Err(Closed);
            }
            if !active.settings.out_of_band {
                state.previous_item = call_item;
                state.deletable = None;
            }
            active.output.push(entry_val);
        }

        Ok(())
    }

    pub fn response_finish(
        &self,
        outcome: &ResponseOutcome,
        send: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(), Closed> {
        let mut state = self.state.lock().expect("session lock");
        self.finish_unit(&mut state, outcome, send)
    }

    pub(super) fn finish_unit(
        &self,
        state: &mut State,
        outcome: &ResponseOutcome,
        send: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(), Closed> {
        let Some(mut active) = state.active_response.take() else {
            return Err(Closed);
        };
        active.input_tokens = active.input_tokens.saturating_add(outcome.input_tokens);
        active.output_tokens = active.output_tokens.saturating_add(outcome.output_tokens);
        let stopped = matches!(outcome.turn, Turn::Yielded | Turn::Interrupted);
        let cancelled = outcome.cancelled || (active.duplex && stopped);
        let mut failure = (!outcome.ok).then_some(outcome.failure.as_str());
        // A yield or a late cancel ends the speech, not the work. The provider
        // already waits for these results. It knows they are dropped when it
        // reported the cancel itself.
        let dropped = outcome.cancelled || failure.is_some() || outcome.incomplete;
        let calls = if active.duplex && dropped {
            Vec::new()
        } else {
            self.prepare_calls(state, &active, &outcome.calls).unwrap_or_else(|err| {
                failure = Some(err);
                Vec::new()
            })
        };
        let status = if failure.is_some() {
            "failed"
        } else if cancelled {
            "cancelled"
        } else if outcome.incomplete {
            "incomplete"
        } else {
            "completed"
        };
        if active.duplex && status == "completed" && outcome.turn == Turn::Continues {
            self.emit_calls(state, &mut active, calls, send)?;
            state.active_response = Some(active);
            return Ok(());
        }
        if !active.item.is_empty() {
            let kind = if active.settings.audio_output { "audio" } else { "text" };
            if active.settings.audio_output {
                let mut done = Object::new();
                push_member(
                    &mut done,
                    "type",
                    Value::String("response.output_audio.done".to_string()),
                );
                push_member(&mut done, "response_id", Value::String(active.response_id.clone()));
                push_member(&mut done, "item_id", Value::String(active.item.clone()));
                push_member(&mut done, "output_index", num_i64(active.message_index as i64));
                push_member(&mut done, "content_index", num_i64(0));
                if !send(&self.shared.format_event(done)) {
                    return Err(Closed);
                }
            }
            let mut text_done = Object::new();
            push_member(
                &mut text_done,
                "type",
                Value::String(
                    if active.settings.audio_output {
                        "response.output_audio_transcript.done"
                    } else {
                        "response.output_text.done"
                    }
                    .to_string(),
                ),
            );
            push_member(&mut text_done, "response_id", Value::String(active.response_id.clone()));
            push_member(&mut text_done, "item_id", Value::String(active.item.clone()));
            push_member(&mut text_done, "output_index", num_i64(active.message_index as i64));
            push_member(&mut text_done, "content_index", num_i64(0));
            push_member(
                &mut text_done,
                if active.settings.audio_output { "transcript" } else { "text" },
                Value::String(active.transcript.clone()),
            );
            if !send(&self.shared.format_event(text_done)) {
                return Err(Closed);
            }

            let mut part = Object::new();
            push_member(&mut part, "type", Value::String(kind.to_string()));
            push_member(
                &mut part,
                if active.settings.audio_output { "transcript" } else { "text" },
                Value::String(active.transcript.clone()),
            );
            let part_val = Value::Object(part);

            let mut part_done = Object::new();
            push_member(
                &mut part_done,
                "type",
                Value::String("response.content_part.done".to_string()),
            );
            push_member(&mut part_done, "response_id", Value::String(active.response_id.clone()));
            push_member(&mut part_done, "item_id", Value::String(active.item.clone()));
            push_member(&mut part_done, "output_index", num_i64(active.message_index as i64));
            push_member(&mut part_done, "content_index", num_i64(0));
            push_member(&mut part_done, "part", part_val.clone());
            if !send(&self.shared.format_event(part_done)) {
                return Err(Closed);
            }

            let mut message = Object::new();
            push_member(&mut message, "object", Value::String("realtime.item".to_string()));
            push_member(&mut message, "type", Value::String("message".to_string()));
            push_member(&mut message, "role", Value::String("assistant".to_string()));
            push_member(&mut message, "id", Value::String(active.item.clone()));
            push_member(
                &mut message,
                "status",
                Value::String(
                    if status == "completed" { "completed" } else { "incomplete" }.to_string(),
                ),
            );
            push_member(&mut message, "content", Value::Array(vec![part_val]));
            let message_val = Value::Object(message);

            let mut item_done = Object::new();
            push_member(
                &mut item_done,
                "type",
                Value::String("response.output_item.done".to_string()),
            );
            push_member(&mut item_done, "response_id", Value::String(active.response_id.clone()));
            push_member(&mut item_done, "output_index", num_i64(active.message_index as i64));
            push_member(&mut item_done, "item", message_val.clone());
            if !send(&self.shared.format_event(item_done)) {
                return Err(Closed);
            }
            if !active.settings.out_of_band {
                if !active.duplex {
                    state.previous_item = active.item.clone();
                }
                state.last_reply_item = active.item.clone();
            }
            active.output[active.message_index] = message_val;
        }

        self.emit_calls(state, &mut active, calls, send)?;
        if !active.settings.out_of_band && active.output.is_empty() && active.deletable.is_some() {
            state.deletable = active.deletable;
        }
        set_member(&mut active.response, "status", Value::String(status.to_string()));
        set_member(&mut active.response, "output", Value::Array(active.output));
        if let Some(failure) = failure {
            let mut err = Object::new();
            push_member(&mut err, "type", Value::String("server_error".to_string()));
            push_member(&mut err, "message", Value::String(failure.to_string()));
            let mut details = Object::new();
            push_member(&mut details, "type", Value::String("failed".to_string()));
            push_member(&mut details, "error", Value::Object(err));
            set_member(&mut active.response, "status_details", Value::Object(details));
        } else {
            if active.duplex && cancelled {
                let yielded = !outcome.cancelled && outcome.turn == Turn::Yielded;
                let reason = if yielded { "turn_detected" } else { "client_cancelled" };
                let mut details = Object::new();
                push_member(&mut details, "type", Value::String("cancelled".to_string()));
                push_member(&mut details, "reason", Value::String(reason.to_string()));
                set_member(&mut active.response, "status_details", Value::Object(details));
            }
            let mut usage = Object::new();
            push_member(&mut usage, "input_tokens", num_i64(active.input_tokens));
            push_member(&mut usage, "output_tokens", num_i64(active.output_tokens));
            push_member(
                &mut usage,
                "total_tokens",
                num_i64(active.input_tokens.saturating_add(active.output_tokens)),
            );
            set_member(&mut active.response, "usage", Value::Object(usage));
            if !active.reasoning.is_empty() {
                set_member(&mut active.response, "reasoning", Value::String(active.reasoning));
            }
        }
        let ev = self
            .shared
            .simple_event("response.done", Some(("response", Value::Object(active.response))));
        if send(&ev) { Ok(()) } else { Err(Closed) }
    }
}
