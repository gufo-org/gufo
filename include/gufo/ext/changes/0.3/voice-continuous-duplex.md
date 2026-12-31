# Provider-driven duplex conversations

VoiceConversation::duplex_state() defaults to kTurnBased. Continuous
providers return kListening or kReplyReady after each AppendAudio and
report their step size at 24 kHz through duplex_unit_samples(). Zero
means unspecified. The client sees session.duplex on connection.

Respond sets Reply::turn to kContinues, kEnded (the default) or kYielded.
The host groups units in one response and signals cancellation on yield.
Interrupt runs on the worker between provider calls. Calls returned by a
Respond that reported neither cancelled nor incomplete still reach the
client. Supply a unique ToolCall::call_id to match asynchronous results in
AddToolOutput.

Rebuild providers against the new header. See docs/server/audio.md for
client events and docs/internal/server.md for worker behavior.
