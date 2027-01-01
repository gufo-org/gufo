//! The server's side of the request decoders.
use gufo_chat_request::completion::Server;
use gufo_embedding_request as embedding;
use gufo_image_request as image;
use gufo_realtime_voice::session as realtime;
use gufo_speech_request as speech;
use gufo_video_request as video;

/// Accepts what a server accepts and does nothing with it.
pub struct Host;

impl Server for Host {
    fn serves_model(&mut self, name: &str) -> gufo_chat_request::Outcome<bool> {
        Ok(name != "other")
    }
    fn check_sampling(
        &mut self,
        _: &gufo_chat_request::GufoChatSampling,
    ) -> gufo_chat_request::Outcome<()> {
        Ok(())
    }
    fn lora_count(&self) -> usize {
        2
    }
}

impl embedding::Host for Host {
    fn serves_model(&mut self, name: &str) -> embedding::Outcome<bool> {
        Ok(name != "other")
    }
    fn prompt(&mut self, name: &[u8]) -> embedding::Outcome<Option<Vec<u8>>> {
        Ok((name == b"query").then(|| b"task: ".to_vec()))
    }
    fn input(&mut self) -> embedding::Outcome<()> {
        Ok(())
    }
    fn part(&mut self, _: embedding::GufoEmbeddingPart, _: &[u8]) -> embedding::Outcome<()> {
        Ok(())
    }
}

impl image::Host for Host {
    fn serves_model(&mut self, name: &[u8]) -> image::Outcome<bool> {
        Ok(name != b"other")
    }
    fn load_image(
        &mut self,
        _: image::Source,
        bytes: &[u8],
    ) -> image::Outcome<Option<(i32, i32)>> {
        Ok((!bytes.is_empty()).then_some((64, 64)))
    }
    fn accept(&mut self, _: &[u8], _: &[u8], _: &[image::ImageLora]) -> image::Outcome<()> {
        Ok(())
    }
}

impl video::Host for Host {
    fn is_alias(&mut self, name: &[u8]) -> video::Outcome<bool> {
        Ok(name != b"other")
    }
    fn duration_frames(&mut self, _: &[u8]) -> video::Outcome<Result<i32, Vec<u8>>> {
        Ok(Ok(49))
    }
    fn accept(&mut self, _: &video::Accepted<'_>) -> video::Outcome<()> {
        Ok(())
    }
}

impl speech::Host for Host {
    fn serves_model(&mut self, name: &str) -> speech::Outcome<bool> {
        Ok(name != "other")
    }
    fn preset(&mut self, voice: &[u8]) -> speech::Outcome<bool> {
        Ok(voice == b"alloy")
    }
    fn reference_audio(&mut self, _: &str) -> speech::Outcome<Result<(), Vec<u8>>> {
        Ok(Ok(()))
    }
    fn accept(&mut self, _: &speech::Strings<'_>) -> speech::Outcome<()> {
        Ok(())
    }
}

impl realtime::Host for Host {
    fn send_event(&mut self, _: &str) -> bool {
        true
    }
    fn configure(&mut self, _: &realtime::Settings) -> Result<(), String> {
        Ok(())
    }
    fn on_vad_settings(&mut self, _: Option<realtime::VadSettings>) {}
    fn append_audio(&mut self, _: &[u8], _: bool) -> Result<(), String> {
        Ok(())
    }
    fn commit_audio(&mut self) -> Result<bool, String> {
        Ok(true)
    }
    fn clear_audio(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn truncate_reply(&mut self, _: usize) -> Result<(), String> {
        Ok(())
    }
    fn item_features(&self) -> realtime::ItemFeatures {
        realtime::ItemFeatures { images: true, system_messages: true, consumed: true }
    }
    fn add_item(&mut self, _: &realtime::Item) -> Result<(), String> {
        Ok(())
    }
    fn add_tool_outputs(&mut self, _: &[String]) -> Result<(), String> {
        Ok(())
    }
    fn serves_model(&mut self, name: &str) -> bool {
        name != "other"
    }
    fn transcribe_turn(&mut self, _: &realtime::Transcription) -> Result<String, String> {
        Ok("text".to_owned())
    }
    fn delete_user_turn(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn supports_response_options(&mut self) -> bool {
        true
    }
}
