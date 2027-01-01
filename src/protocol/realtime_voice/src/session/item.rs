//! Conversation items the provider takes one by one, and the events that say
//! it has read them.
use super::*;

/// What the pictures of one message hold together, as far as a 4 MiB
/// WebSocket message can carry them in base64.
pub(super) const MAX_PICTURE_BYTES: usize = 3 << 20;

/// What a conversation takes and reports beyond text and tool results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ItemFeatures {
    pub images: bool,
    pub system_messages: bool,
    pub consumed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    System,
    Tool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageDetail {
    Auto,
    Low,
    High,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    Text(String),
    /// An encoded PNG, JPEG or WebP file.
    Image {
        file: Vec<u8>,
        detail: ImageDetail,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub id: String,
    pub role: Role,
    /// Of a tool result.
    pub call_id: String,
    pub parts: Vec<Part>,
}

pub(super) fn is_picture(part: &Value) -> bool {
    part.as_object().is_some_and(|part| member_str(part, "type") == "input_image")
}

/// Reads an `input_image` part and takes its bytes from `budget`. The model
/// decodes the file.
pub(super) fn parse_picture(part: &Value, budget: &mut usize) -> Result<Part, String> {
    let part = check_object_members(part, &["type", "image_url", "detail"], "content part")?;
    let detail = match part.get("detail") {
        None | Some(Value::Null) => ImageDetail::Auto,
        Some(detail) => match detail.as_str() {
            Some("auto") => ImageDetail::Auto,
            Some("low") => ImageDetail::Low,
            Some("high" | "original") => ImageDetail::High,
            _ => return Err("detail must be low, high, auto or original".to_string()),
        },
    };
    let (header, data) = part
        .get("image_url")
        .and_then(Value::as_str)
        .and_then(|url| url.strip_prefix("data:"))
        .and_then(|url| url.split_once(','))
        .ok_or("image_url must be a base64 data URL; other URLs are not fetched")?;
    let header = header.to_ascii_lowercase();
    let header = header.strip_suffix(";base64").ok_or("image_url must be base64-encoded")?;
    // Parameters such as a file name may follow the type.
    let media = header.split(';').next().unwrap_or_default();
    if !["image/png", "image/jpeg", "image/jpg", "image/webp"].contains(&media) {
        return Err("image_url must hold a PNG, JPEG or WebP file".to_string());
    }
    let file = decode_base64(data, *budget)
        .filter(|file| !file.is_empty())
        .ok_or("image_url needs valid base64, at most 3 MiB for all pictures of a message")?;
    *budget -= file.len();
    Ok(Part::Image { file, detail })
}

impl Session {
    /// Called once on the new conversation, as `configure_duplex`.
    pub fn configure_items(&self, host: &dyn Host) {
        let features = host.item_features();
        if features == ItemFeatures::default() {
            return;
        }
        let mut info = Object::new();
        push_member(&mut info, "images", Value::Bool(features.images));
        push_member(&mut info, "system_messages", Value::Bool(features.system_messages));
        push_member(&mut info, "consumed", Value::Bool(features.consumed));
        let mut state = self.state.lock().expect("session lock");
        state.item_features = features;
        if let Value::Object(config) = &mut state.config {
            set_member(config, "item_features", Value::Object(info));
        }
    }

    /// Gives the provider `item`, which may refuse it, then emits `echo`.
    pub(super) fn add_item(
        &self,
        state: &mut State,
        item: Item,
        mut echo: Object,
        host: &mut dyn Host,
    ) -> Result<(), DispatchError> {
        let consumed = state.item_features.consumed;
        if consumed && state.unread.contains(&item.id) {
            return Err(DispatchError::Protocol(format!("item {} already exists", item.id)));
        }
        host.add_item(&item)?;
        if consumed {
            state.unread.push(item.id);
        }
        // The client has the pictures; sending them back can exceed what it
        // takes in one message.
        if state.item_features.images
            && let Some(Value::Array(content)) = echo.get_mut("content")
        {
            for part in content.iter_mut().filter(|part| is_picture(part)) {
                if let Value::Object(part) = part {
                    part.remove("image_url");
                }
            }
        }
        if item.role == Role::User {
            self.emit_user_item(state, Value::Object(echo), host)
        } else {
            self.emit_item_created(state, Value::Object(echo), host)
        }
    }

    /// Tells the client which items the provider has read since the last call.
    /// The worker calls this after each event, before it starts a reply, and
    /// after each Respond.
    pub fn report_consumed(&self, host: &mut dyn Host) -> Result<(), Closed> {
        let mut state = self.state.lock().expect("session lock");
        if state.unread.is_empty() {
            return Ok(());
        }
        let ids = match host.take_consumed_items() {
            Ok(ids) => ids,
            Err(message) => {
                let err = self.shared.error_event(&message, "", "invalid_request");
                return if host.send_event(&err) { Ok(()) } else { Err(Closed) };
            }
        };
        for id in ids {
            // One event per item, whatever the provider repeats.
            let Some(index) = state.unread.iter().position(|unread| *unread == id) else {
                continue;
            };
            state.unread.remove(index);
            let event = self
                .shared
                .simple_event("conversation.item.consumed", Some(("item_id", Value::String(id))));
            if !host.send_event(&event) {
                return Err(Closed);
            }
        }
        Ok(())
    }
}
