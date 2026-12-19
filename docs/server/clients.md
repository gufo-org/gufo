# Clients

Point any OpenAI-compatible client at Gufo: the SDKs, chat interfaces such as
Open WebUI, and coding agents such as OpenCode, Pi and Codex.

## What every client needs

- **Base URL:** `http://127.0.0.1:8080/v1`, with the host and port you passed
  to `gufo serve`. Anthropic clients take the URL without `/v1`.
- **API key:** any string. Gufo ignores it, but most clients refuse to start
  without one.
- **Model name:** a `--served-model-name` of the server, or the name
  `GET /v1/models` lists. Pick a short one such as `qwen`, because the
  default can contain spaces.
- **Context length:** `GET /v1/models` reports the model's `context_length`.
  Give the client the same number, so it trims or compacts the conversation
  before the server refuses it.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "Hello"}]}'
```

## SDKs

The [server page](README.md#start-a-server) shows the OpenAI Python SDK. The
Anthropic SDK uses [Messages](text.md#messages):

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="unused")
reply = client.messages.create(model="qwen", max_tokens=512,
    messages=[{"role": "user", "content": "Hello"}])
print(reply.content[0].text)
```

## Open WebUI

In **Admin Settings → Connections**, add an OpenAI API connection with the
base URL and any key. When Open WebUI runs in a container, use an address the
container can reach, such as `http://host.docker.internal:8080/v1`, and make
Gufo listen there with `--host`; read [exposure](README.md#exposure) first. The same server can be
Open WebUI's image engine when it runs `gufo serve image`; see
[images](media.md#automatic1111-api).

## Coding agents

Agents send long conversations, call tools and resend the same history on
every turn, which is what the [cache](../cache.md) is built for. Give each one
the model's context length and leave tool calling on.

**OpenCode**, in `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "gufo": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Gufo",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen": { "name": "qwen", "tool_call": true,
                  "limit": { "context": 262144, "output": 16384 } }
      }
    }
  }
}
```

Then run `opencode -m gufo/qwen`.

**Pi**, in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "gufo": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "unused",
      "models": [{ "id": "qwen", "contextWindow": 262144, "maxTokens": 8192 }]
    }
  }
}
```

`"api": "openai-responses"` uses the [Responses](text.md#responses) route
instead.

**Codex** uses Responses. In `~/.codex/config.toml`:

```toml
model = "qwen"
model_provider = "gufo"

[model_providers.gufo]
name = "Gufo"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

With Qwen models, Codex's mid-conversation developer messages make one request
process the conversation again, and Claude Code isn't supported; see
[client notes](../troubleshooting.md#client-notes).

Replace `262144` with your model's context length.
