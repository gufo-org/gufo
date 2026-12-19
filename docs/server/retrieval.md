# Embeddings and reranking

The routes of `gufo serve embedding` and `gufo serve rerank`, in the OpenAI,
llama.cpp, Jina, TEI and Cohere shapes that search tools send.

## Embeddings

`POST /v1/embeddings` follows OpenAI's request and returns one vector per
input, in order:

```json
{"model": "embeddinggemma-2",
 "input": ["task: search result | query: how do I cook rice?",
           "title: none | text: Rinse the rice, then simmer it covered."],
 "dimensions": 256}
```

| Field | Behavior |
| --- | --- |
| `input` | Required: a string, or an array of up to 2,048 strings or `{"content": [...]}` items that mix text, images, audio and video. Token arrays return 400 `unsupported_input`. |
| `model` | Optional; another name than the served one returns 404 `model_not_found`. |
| `encoding_format` | `float` (the default) or `base64` (little-endian float32, as OpenAI's SDKs expect). |
| `dimensions` | A shorter vector, when the model supports it: 128, 256 or 512 of [EmbeddingGemma 2](../models/embeddinggemma-2.md)'s 768, renormalized. |
| `truncate` | `true` keeps the first tokens of a long input instead of returning 400 `context_length_exceeded`. |
| `prompt_name` | A task prefix from the model's list, for clients that can't change their input. |

Vectors are normalized, so the dot product of two is their cosine similarity.
`usage.prompt_tokens` counts every token embedded. Inputs, media parts, task
prefixes and limits are on the model page.

**llama.cpp's route.** `POST /embeddings` (and `/embedding`) serve clients
written for llama-server, such as Frigate's semantic search. They take the
same inputs, plus llama.cpp's `content` and
`{"prompt_string": "...", "multimodal_data": ["<base64>"]}` items, and return
llama.cpp's bare array: `[{"index": 0, "embedding": [[...]]}]`.

## Reranking

`POST /v1/rerank` scores documents against a query and returns them from most
to least relevant. The same handler answers `/v1/reranking`, `/rerank`,
`/reranking` (llama-server's routes) and Cohere's `/v2/rerank`.

```sh
curl -s http://127.0.0.1:8080/v1/rerank -d '{
  "query": "capital of France",
  "documents": ["Paris is the capital of France.", "Bananas are yellow."],
  "top_n": 1}'
```

```json
{"model": "qwen3-reranker-0.6b", "object": "list",
 "usage": {"prompt_tokens": 61, "total_tokens": 61},
 "results": [{"index": 0, "relevance_score": 0.99}]}
```

| Field | Behavior |
| --- | --- |
| `query` | Required: a string, a `{"text", "image"}` object or `{"content": [...]}`. |
| `documents` | Up to 2,048 strings or objects of the same shapes. |
| `top_n` | How many results to return; all by default. |
| `return_documents` | Adds each `document` to its result. |
| `instruction` | Replaces the model's default task description. |
| `truncate` | Cuts a long document instead of returning 400 `context_length_exceeded`. |

A body with `texts` instead of `documents` is TEI's form and gets TEI's
answer: a bare array of `{"index", "score"}`, plus `text` with
`return_text: true`. Results are sorted by score, ties in input order.
`usage` counts the tokens of every document scored, not only those returned.
Scores compare only within one request, unless query and instruction match.

A part the model can't read, such as an image for a text-only model, returns
400 `unsupported_input`. The [Qwen3-Reranker](../models/qwen3-reranker-0.6b.md)
page has the prompt, limits and client setups.
