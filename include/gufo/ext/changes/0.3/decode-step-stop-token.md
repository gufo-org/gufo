# The token that ended a response

Additive: `TextDecodeStep::stop_token` (`src/ext/text.hpp`) names the token
that ended a response, beside `stop`. The request log records it as
`stop_token`. The default `DecodeStep` fills it from the selection, so a
`SelectNext` that returns `stop` should set `token` to the stop token too; a
runner with its own decode step may leave it unset, and the log then omits it.

Migration: none.
