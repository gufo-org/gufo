use super::{DuplexState, Item, ItemFeatures, Settings, Transcription, VadSettings};

pub trait Host {
    fn send_event(&mut self, json: &str) -> bool;
    /// Turn-based, or the state after the last continuous append.
    fn duplex_state(&self) -> DuplexState {
        DuplexState::TurnBased
    }
    /// Mono samples at the wire rate. Zero means no fixed unit size.
    fn duplex_unit_samples(&self) -> usize {
        0
    }
    /// Serialized with appends, including when no Respond is running.
    fn interrupt(&mut self) -> Result<(), String> {
        Err("this conversation cannot be interrupted".into())
    }
    fn item_features(&self) -> ItemFeatures {
        ItemFeatures::default()
    }
    /// A user message, a system message with `system_messages`, or one
    /// asynchronous duplex result. The only place to refuse it.
    fn add_item(&mut self, item: &Item) -> Result<(), String>;
    /// IDs of accepted items the model has read since the last call.
    fn take_consumed_items(&mut self) -> Result<Vec<String>, String> {
        Ok(Vec::new())
    }
    fn configure(&mut self, settings: &Settings) -> Result<(), String>;
    fn on_vad_settings(&mut self, vad: Option<VadSettings>);
    /// `record`: the host keeps the turn's audio for `transcribe_turn`.
    fn append_audio(&mut self, pcm: &[u8], record: bool) -> Result<(), String>;
    fn commit_audio(&mut self) -> Result<bool, String>;
    fn clear_audio(&mut self) -> Result<(), String>;
    fn truncate_reply(&mut self, samples: usize) -> Result<(), String>;
    /// Turn-based results, in order.
    fn add_tool_outputs(&mut self, outputs: &[String]) -> Result<(), String>;
    /// Whether `name` names the served model (`audio.input.transcription.model`).
    fn serves_model(&mut self, name: &str) -> bool;
    /// Transcribes the recorded audio of the user turn committed last.
    fn transcribe_turn(&mut self, transcription: &Transcription) -> Result<String, String>;
    /// Removes the latest user turn, which nothing has followed.
    fn delete_user_turn(&mut self) -> Result<(), String>;
    /// Whether replies honour `response_instructions`, `out_of_band` and
    /// `call_tools`.
    fn supports_response_options(&mut self) -> bool;
}
