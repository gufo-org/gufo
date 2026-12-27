# Clef-2 implementation notes

Developer detail behind the [public model page](../../../models/clef-2.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Supported target: `ggml-org/Clef-2-GGUF` revision `0f829642292033e2`, Q8_0 and
Q4_K_M, with the BF16 projector (`models.lock.json`). The GGUF has the
architecture `clef2`: the tensors of `qwen4exp` with its metadata under
`clef2.*`, and the decision head as `dec.blk.*`, `decision.*` and
`token_types`. The behavior follows `joint_schema_model.py` of
`Cloudflare/clef-2` revision `0fe0dd34811ce740`.

## Request path

1. `request.cpp` checks the request, renders the prompt and tokenizes every
   piece on its own, so that each question and each option is a token span.
   Spellings of control tokens in the state become control tokens, as in the
   official tokenizer. The state is cut to fit the context.
2. `runner.cpp` runs the prompt through the Qwen4-35B-A3B engine with
   `qwen4exp::Session::Encode`. It takes the prefill passes of a chat prompt,
   and hands the final hidden state of every row to a sink. No output head, no
   sampling and no continuation state follow.
3. `hip/head.cpp` consumes each pass: it normalizes the rows, projects them to
   the 1024-wide memory and adds them to the sums of the spans they belong to.
   The hidden states themselves are not kept.
4. After the last pass, the options (span mean, mean output embedding of their
   tokens, and their question) read the memory in two routing layers. The
   questions, with a summary of their options, the last token and their type,
   go through four decoder layers that read each other and the memory. Each
   option is scored against its question.
5. `request.cpp` turns the logits into the response.

## Head

All head arithmetic is F32 on the GGUF's Q8_0 matrices (`hip/kernels.hip`).
Every value of a matrix product is one chain of fused products in column order,
so the kernel for many rows and the one for few give the same bits.
Vectors that exist once per question or option (norms before the scorer,
cosines, the option summary) are computed on the host. The output embeddings of
the option tokens are read from the mapped GGUF.

Buffers per context token: 1,024 floats each for the memory, the keys and the
values, which is 192 MiB at 16,384 tokens. The weights take 0.12 GB.

## Engine changes

`Session::Encode` with `HiddenSink` (`hidden_rows.hpp`), an architecture name
for the GGUF weight source, and `ModelOptions::companion_bytes`, which adds the
head to the announced memory need. A chat request never has a sink and takes
the same path as before.

## Tests

- `clef_2.request`: prompt, spans, answers and errors against the official code
  with a byte tokenizer. No model or GPU.
- `clef_2.multiply`: the head's matrix product, bit for bit against the same
  chain on the host and within its rounding bound of F64; needs no model.
- `clef_2.head`: the head on given hidden states against the official head in
  F32. Needs `GUFO_CLEF_2_MODEL`.
- `clef_2.decide`: whole requests against the official implementation in F32.
  Needs `GUFO_CLEF_2_MODEL`.
- `clef_2_hidden_dump` writes the backbone's hidden states, for comparisons
  with `reference/run_official.py`.

## Origin

The code is written for Gufo.
[clef2-gufo-extension](https://github.com/mecattaf/clef2-gufo-extension) by
mecattaf ran Clef-2 on Gufo first. Its findings on the prompt encoding and on
the spread between official BF16 and F32 runs guided the checks here.
