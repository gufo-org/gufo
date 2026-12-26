//! The model capabilities of `gufo::ext::Capability`: their numbers, their
//! names in reports, and the one whose providers each command reads options
//! of.

use gufo_program_model::GufoCliCapability;
pub(crate) const TEXT_GENERATION_CAPABILITY: GufoCliCapability = 0;
pub(crate) const EMBEDDINGS_CAPABILITY: GufoCliCapability = 1;
pub(crate) const SPEECH_RECOGNITION_CAPABILITY: GufoCliCapability = 2;
pub(crate) const SPEECH_SYNTHESIS_CAPABILITY: GufoCliCapability = 3;
pub(crate) const IMAGE_GENERATION_CAPABILITY: GufoCliCapability = 4;
pub(crate) const VIDEO_GENERATION_CAPABILITY: GufoCliCapability = 5;
pub(crate) const DECISION_CAPABILITY: GufoCliCapability = 6;
pub(crate) const RERANK_CAPABILITY: GufoCliCapability = 7;
pub(crate) const AUDIO_GENERATION_CAPABILITY: GufoCliCapability = 8;
pub(crate) const FRAME_POSTPROCESS_CAPABILITY: GufoCliCapability = 9;
pub(crate) const OBJECT_GENERATION_CAPABILITY: GufoCliCapability = 10;

/// The name in the extension reports.
pub(crate) fn name(capability: GufoCliCapability) -> &'static [u8] {
    match capability {
        TEXT_GENERATION_CAPABILITY => b"text_generation",
        EMBEDDINGS_CAPABILITY => b"embeddings",
        SPEECH_RECOGNITION_CAPABILITY => b"speech_recognition",
        SPEECH_SYNTHESIS_CAPABILITY => b"speech_synthesis",
        IMAGE_GENERATION_CAPABILITY => b"image_generation",
        VIDEO_GENERATION_CAPABILITY => b"video_generation",
        DECISION_CAPABILITY => b"decision",
        RERANK_CAPABILITY => b"rerank",
        AUDIO_GENERATION_CAPABILITY => b"audio_generation",
        FRAME_POSTPROCESS_CAPABILITY => b"frame_postprocess",
        OBJECT_GENERATION_CAPABILITY => b"object_generation",
        _ => b"unknown",
    }
}

/// The capability whose providers declare the options of `command`.
pub(crate) fn of_command(command: &[u8]) -> GufoCliCapability {
    match command {
        b"serve" | b"prompt" | b"chat" | b"bench" => TEXT_GENERATION_CAPABILITY,
        b"decide" | b"serve decision" => DECISION_CAPABILITY,
        b"serve rerank" => RERANK_CAPABILITY,
        b"serve embedding" => EMBEDDINGS_CAPABILITY,
        b"serve image" => IMAGE_GENERATION_CAPABILITY,
        b"serve tts" => SPEECH_SYNTHESIS_CAPABILITY,
        b"serve audio-generation" => AUDIO_GENERATION_CAPABILITY,
        b"serve frame-postprocess" => FRAME_POSTPROCESS_CAPABILITY,
        b"serve object-generation" => OBJECT_GENERATION_CAPABILITY,
        // `transcribe` and `serve asr`.
        _ => SPEECH_RECOGNITION_CAPABILITY,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_every_capability() {
        let names: Vec<_> =
            (0..12).map(|number| std::str::from_utf8(name(number)).unwrap()).collect();
        assert_eq!(
            names,
            [
                "text_generation",
                "embeddings",
                "speech_recognition",
                "speech_synthesis",
                "image_generation",
                "video_generation",
                "decision",
                "rerank",
                "audio_generation",
                "frame_postprocess",
                "object_generation",
                "unknown"
            ]
        );
    }

    #[test]
    fn each_command_reads_the_options_of_its_capability() {
        let commands: [(&[u8], &[u8]); 14] = [
            (b"serve", b"text_generation"),
            (b"prompt", b"text_generation"),
            (b"chat", b"text_generation"),
            (b"bench", b"text_generation"),
            (b"decide", b"decision"),
            (b"serve decision", b"decision"),
            (b"serve rerank", b"rerank"),
            (b"serve embedding", b"embeddings"),
            (b"serve image", b"image_generation"),
            (b"serve tts", b"speech_synthesis"),
            (b"serve audio-generation", b"audio_generation"),
            (b"serve frame-postprocess", b"frame_postprocess"),
            (b"serve object-generation", b"object_generation"),
            (b"serve asr", b"speech_recognition"),
        ];
        for (command, capability) in commands {
            assert_eq!(name(of_command(command)), capability, "{command:?}");
        }
        assert_eq!(of_command(b"transcribe"), SPEECH_RECOGNITION_CAPABILITY);
    }
}
