# Chat request prompt cache key

Additive: `ChatRequest::prompt_cache_key` (`gufo/ext/text.hpp`) holds the
name a client gives the agent or conversation behind a request (OpenAI
`prompt_cache_key`), or is empty. The server sets it from Chat Completions
and Responses bodies and uses it only to choose which idle session serves the
request. Runners may ignore it.

Migration: none.
