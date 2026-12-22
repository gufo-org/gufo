# Serving

`gufo serve` runs one model behind an HTTP server. Pick a modality, then add
the server options that every modality shares.

## Modalities

```text
gufo serve [server options] <modality> [model options]
```

| Modality | Serves | Endpoints |
| --- | --- | --- |
| `llm` (default) | Text models | `/v1/chat/completions`, `/v1/responses`, `/v1/completions` |
| `embedding` | Embedding models | `/v1/embeddings` |
| `asr` | Speech recognition | `/v1/audio/transcriptions` |
| `tts` | Speech synthesis | `/v1/audio/speech` |
| `image` | Image generation and editing | `/v1/images/generations`, `/v1/images/edits` |
| `video` | Video generation | `/v1/videos` |
| `decision` | Decision models | `/v1/systemone` |
| `rerank` | Reranking models | `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` |
| `audio-generation` | Music and sound effects (experimental) | `/v1/audio/music`, `/v1/audio/sound-effects` |
| `frame-postprocess` | Upscaling and frame interpolation (experimental) | `/v1/images/upscale`, `/v1/videos/upscale`, `/v1/videos/interpolate` |
| `object-generation` | 3D objects (experimental) | `/v1/3d/generations` |

One process serves one model. To offer several models under one URL, put
them behind [llama-swap](../server/README.md#llama-swap).

## Server options

These options work with every modality:

| Option | Default | Use |
| --- | --- | --- |
| `--host`, `-i` | `127.0.0.1` | Address to listen on. Use `0.0.0.0` inside a container, or `::` for IPv6 and IPv4. |
| `--port`, `-p` | `8080` | Port to listen on. |
| `--max-connections` | 16 | HTTP connections serving a request; more are refused. Idle kept-alive connections are closed to admit new ones. |
| `--max-request-bytes` | 128 MiB | Largest request body. The images of a chat request may read 3/4 of it, at least 20 MiB. |
| `--no-download` | off | Fail when the model given by its ID isn't installed, instead of [downloading it](../models/README.md#model-files). |
| `--log-level` | `info` | `error`, `warn`, `info` or `debug`; `-v` means `debug`. |
| `--served-model-name` | per model | The model ID clients send. Repeat it to accept aliases. |

> **Warning:** Anyone who can reach the port can use the model. Read
> [exposure](../server/README.md#exposure) before listening on anything but localhost.


## Scheduling and limits

| Option | Default | Use |
| --- | --- | --- |
| `--prefill-chunk` | ignored | Deprecated and ignored; it will be removed. A prompt beside decoding requests is split by layers, so they keep decoding. |
| `--max-pending` | 16 | Requests waiting for a session. `0` turns the queue off: when every session is busy, a request gets `429` at once, so a router can fail over. |
| `--max-pending-per-client` | `--max-pending` | Waiting requests per client IP. At most `--max-pending`; `0` lets a client run only on a free session. Behind a reverse proxy on the same host, the client is the address the proxy appends to `X-Forwarded-For`; a local forwarder that passes the header through unchanged, such as `ssh -L` or socat, lets clients choose it. |
| `--request-timeout-ms` | off | Cancel a request after this long, waiting included. |
| `--stall-timeout-ms` | off | Exit as `device_lost` when generation stops progressing, so a supervisor restarts the server. At least 60000. |
| `--max-output-bytes` | 1 MiB | Largest response. |
| `--max-buffered-output-bytes` | 64 KiB | Generated output a streaming request may hold for a client that reads slower than the model writes. Past it, the request fails. |
| `--max-buffered-output-total` | 256 KiB | The same limit across all requests. |

The scheduling and limit options are for `llm`.

## Two machines

The `--tp-` options of `gufo serve llm` split one model across two machines;
see [Two machines](../two-machines/README.md). `--tp-rdma-port N` selects the
port of the `--tp-rdma-device`, 1 by default, from 1 to 255.

## Cache

`--cache-ram-bytes` and `--cache-disk DIR` control how much finished work is
kept for later requests; the [cache page](../cache.md) explains both.

## Diagnostics

`--trace FILE` (server only) writes every request, the prompt as the model saw
it and every reply to a JSON Lines file. Use it to find out why a client got
broken output, then delete the file: it holds whole conversations.
