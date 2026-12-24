# Protocol

`src/protocol/` is where wire formats stop: Rust crates that parse and write
the OpenAI-compatible HTTP, WebSocket, realtime-voice and speech-stream
protocols, and the HTTP server and client. Each turns wire JSON or frames into
plain values behind a small C ABI; serving code sees C++ values, never JSON.

| Directory | Holds |
| --- | --- |
| `http/`, `http_server/`, `http_client/` | HTTP parsing, the server and the HTTP client |
| `websocket/`, `realtime_voice/`, `speech_stream/` | WebSocket framing and the streaming audio protocols |
| `*_request/`, `chat_response/` | Request parsers and the chat response writer for chat, embeddings, images, video and speech |

Most crates have no C++ facade: serving calls their C ABI and builds its own
types (`serving/text/chat_request.*` over `chat_request`). The Rust routes in
`serving/api/router/` use `chat_response` directly. `websocket/cpp/` wraps a session and the handshake key;
the HTTP upgrade itself is `serving/api/websocket_upgrade.*`. `speech_stream/` and
`realtime_voice/` have no C ABI: the Rust sessions in `serving/audio/src/` use them
directly.

## Boundaries

`protocol` and `formats` are leaves: they include only each other and
`src/platform/` (rule `protocol-and-formats-are-leaves` in
`tools/ci/layers.json`, CTest `extension_layer_rules_gate`). Rust crates follow
[src/platform/ffi/rust_bundle/AGENTS.md](../platform/ffi/rust_bundle/AGENTS.md).

```sh
cargo test -p gufo-chat-request -p gufo-http-server
python3 tools/ci/check-rust-abi.py
ctest --preset cpu-test -R '^(chat_request_test|sampling_request_golden_test|http_server_test|http_request_test)([.].+)?$' --output-on-failure
```
