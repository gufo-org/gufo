# Provider-driven duplex conversations

VoiceConversation::duplex_reply_ready() defaults to nullopt, retaining
turn-based operation. An engaged value selects continuous audio input for
the lifetime of this conversation. The provider consumes every append,
including silence, and returns true when Respond should stream output.
The host invokes Respond before the next append and keeps reading the
socket during inference. A reply is one unit of model output.

The client sends mono PCM16 at 24 kHz with input_audio_buffer.append.
Server VAD, transcription, manual commits and response.create are incompatible
with provider-driven timing. The client can clear partial input and cancel
an active response. Providers must be rebuilt against the new header.
