# Inkling 2 Mini implementation notes

Developer detail behind the [public model page](../../../models/inkling-2-mini.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Forward pass](FORWARD.md)

Supported target: `unsloth/Inkling-2-Mini-GGUF` revision `8078d149286e`,
`Inkling-2-Mini-UD-Q4_K_XL.gguf`, in the layout mainline llama.cpp loads
(architecture `inkling2_loop`, 24 physical blocks). Unsloth's earlier layout
of the same tensors (architecture `inkling2`, 48 layer visits; the root file
before `8078d149`, now in `Old_Support/`) is not supported. Optional vision
projector: Unsloth's `mmproj-BF16.gguf`.

## Origin

The engine, kernels, tokenizer, chat template, tool dialect and vision encoder
come from the MIT-licensed `headbouyJB/inkling2-gufo` extension at `8bb6cd5`
(0.1.2), built against Gufo 0.35.0. `src/models/inkling2/LICENSE.inkling2`
and `THIRD_PARTY.md` carry its license and attributions. Changes made here:

- Session state is a `mem::StateDeclaration`: the 16 global-attention K/V
  buffers are demand-mapped context regions charged to the session's state
  account, the 80 window rings, convolution histories and slot table fixed
  buffers. The core allocates them (`mem::SessionState`). Every writer backs
  rows first (`Session::BackRows`, restores `EnsureRows`).
- A K/V row holds the 8 KV heads of one visit and token: 1,088 B as Q8_0
  (`--kv-dtype q8_0`, the default since December 2026: 32 fp16 scales then
  1,024 int8) or 2 KiB as fp16 (`--kv-dtype f16`, the numerical reference). The
  layout is `kv_layout.hpp`; the engine sizes the declared state from it, so
  the runner's admission arithmetic
  follows. The DFlash2 drafter's own context rows stay fp16. The Q8_0 kernels
  dequantize into the same fp16 registers the fp16 path loads, so every
  attention, softmax and reduction order is unchanged; the exactness
  guarantees below hold bit for bit in either storage.
- Checkpoints keep the global K/V pages instead of copying them
  (`BorrowRowsView`; writes call `PrepareWrite`/`SettleRemaps`, restores
  `Region::Restore`).
- Up to eight checkpoints are captured inside one prefill pass
  (`Engine::Forward` with `checkpoints`). The window rings (window + ubatch
  rows) still hold a boundary's last 1,024 rows at the end of its ubatch and
  the global rows are append-only, so each visit copies only its convolution
  history at the boundary as it computes it, the head writes the boundary
  row's logits.
  `CanCaptureInPass` refuses a boundary whose window rows the ubatch would
  overwrite; the host then ends the pass there.
- The runner claims demand-mapped state and exposes the state account, so
  `--sessions` share memory when they do not all fit at full context. The
  default context is the model's native 1,048,576 tokens.
- No environment variables: the tuning, profiling and debug switches were
  removed with the code paths only they reached (MALL prefetch, second decode
  stream, alternative MoE-down kernel, tap printing, slow generic prefill
  paths).
- Prefill and decode read the router and loop-controller weights as exact
  BF16 copies of the file's BF16-valued F32 tensors (the extension rounded
  them to F16, which changes every router value and 99% of the controller
  values). The device checks at load that every value is BF16-exact; a tensor
  that is not stays F32.
- Faster exact prefill and decode kernels; see [Benchmarks](BENCHMARKS.md).

## Speculative decoding

The DFlash2 drafter (next section) proposes, and the target verifies every
proposal exactly.

Gufo used to also run the checkpoint's own DSpark block drafter (Unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf`, written from llama.cpp PR #32218); it was
removed once DFlash2 was faster on nearly every workload (16% on a 14-prompt
mix of code, JSON, SQL and prose; 14 to 26% in [Benchmarks](BENCHMARKS.md#dflash2)).
Only ~10,000-token pasted-code questions were faster with DSpark (5 to 12%).
Its measurements below and in [Benchmarks](BENCHMARKS.md) are history.

- **Context.** After every prefill ubatch, decode step and verification
  commit, the engine copies the target's hidden states at visit slots 5, 29
  and 47 (the inputs of visits 5, 23 and 41) and the final normed output into
  a feature buffer (F16 for prefill ubatches, F32 for decode rows), and the
  drafter injects them into its context K/V rows. Sessions declare the
  drafter's rings with the rest of their state, and checkpoints hold them too
  (the metadata records the context's bounds), so a restored prompt keeps its
  proposals. A context that does not reach the frontier restarts there. The
  checkpoints still carry the removed DSpark drafter's Markov vector
  component (unused), which keeps the cache's component ids.
- **Verification.** `Engine::Verify` evaluates the anchor and up to seven
  proposals of one session in one batched-decode graph (decode steps are 8
  rows wide; batches of sessions stay at 4). On global visits up to five rows
  share one attention launch (15 of its 16 query slots), more run as two
  interleaved groups (adjacent blocks share the K/V tiles through L2). The
  three-input projections (q / gate, k, v) give each block the rows of one
  input, so up to five tokens take one weight pass (six to eight: two).
  Every row has the
  arithmetic of a one-token decode at its position: the conv kernels read the
  history of rows 0..b-1 from the step itself (the stored history before row
  0), write no history, and capture their inputs; `CommitVerify` sets each
  history to the last three inputs of the kept rows. A verification never
  crosses an attention-split bucket (`VerifyRows`).
- **Selection.** `Inkling2Runner::DecodeStep` selects each verified row's
  token exactly as `SelectNext` would after the tokens before it (masks, the
  request's sampler on a working copy; greedy requests take the device
  argmax and leave the logits on the device until something reads them; with
  a grammar, a closed reasoning budget or a required call the argmax is kept
  when the grammar and the runner's masks allow it, else that row's logits
  are read) and
  keeps a proposal while it equals that selection. The first selection that
  differs becomes the next cycle's anchor (`pending`). The emitted tokens and
  draws are therefore those of AR decoding.
- **Coupled proposals.** A request that samples with temperature only (no
  top-k or top-p, the model's default) gets proposals drawn from the
  drafter's own soft-capped distribution with the uniform its sampler will
  use for that row (read in advance from a copy of the request's RNG). The
  sampler's linear draw walks tokens in id order, as the proposal head's rows
  are stored, so the proposal equals the target's draw whenever the two
  distributions agree around the uniform. Other sampled requests (top-k,
  top-p) get greedy proposals and keep a proposal only when the request's own
  draw selects it, so their tokens are those of AR decoding. When every draw
  takes exactly one uniform (temperature 0.1 or more, no min-p, penalties,
  constraint or reasoning budget), the device samples each row with its
  uniform known in advance and the logits stay on the device; with logprobs
  the rows' host samplings run in parallel instead.
- **Copy drafts.** A sampled request whose last generated tokens repeat an
  earlier stretch of its context (`speculative::PromptLookup`: 24 tokens, 5
  where the last accepted copy left off) proposes the tokens that followed
  that stretch instead of the drafter's; a copy that keeps fewer than half
  of its tokens skips the next opportunities. Greedy requests do not copy.
- **Several requests.** `DecodeBatch` (2 to 8 requests) drafts for all of
  them in one drafter pass and verifies their rows in one step of up to 32
  rows; from 6 rows the step groups the MoE pairs by expert, since
  consecutive rows of a session share most of their experts. Without
  proposals it runs one batched one-token step of their anchors. Each next token is selected as the request's next anchor, so a
  request moves between single and batched steps with the same draws. Every
  eight drafted cycles, a batch width whose cycles emitted fewer tokens per
  millisecond than its measured plain steps stops drafting for a while.
- **Selection.** Greedy rows take the device argmax and device-sampled rows
  their device token. Other sampled rows come back through a pinned buffer;
  up to three are selected one after another on the calling thread, more on
  persistent threads.
- **Width.** `draft_policy.hpp`: the drafter's probability for each proposal,
  through a calibration of acceptance per probability bin that keeps learning,
  gives the survival of each prefix; the width maximises expected tokens per
  measured cycle cost (verifying 2/4/8 rows costs about 26/36/55 ms against
  20 ms for one); greedy and coupled proposals keep separate calibrations.
  Drafting stops early once a longer width cannot pay. Every eight drafted
  cycles, a request whose cycles emitted fewer tokens per millisecond than
  its measured plain steps decodes plainly for a while (8 to 64 steps) before
  probing again.

## DFlash2

`dflash2.{hpp,cpp}` and `hip/dflash2.{hpp,hip}` run incoai's
`incoai/Inkling-2-Mini-DFlash2` (revision `4f9088ea66c2`, BF16 safetensors)
behind the `Drafter` interface (`drafter.hpp`); `Open` refuses a DSpark GGUF
with a message naming DFlash2. incoai publishes no GGUF
of it: `tools/models/inkling2/convert_dflash2.py` writes a BF16 one with
llama.cpp's DFlash2 tensor names and keys (the target's tokenizer copied in,
`dflash.target_layers` kept as the checkpoint's `[5, 23, 41, 48]`, the
visit inputs plus final norm the engine captures, and
`dflash.selector_softcap_mode = after_correction`), and llama.cpp's
`llama-quantize ... Q4_K_M` gives incoai's recipe of their other DFlash2
GGUFs (45 Q4_K, 4 Q6_K, norms and convolution bases F32; 300 MB). That file
and the BF16 one are published in `gufo-org/Inkling-2-Mini-DFlash2-GGUF`
(revision `96e03104870e`, Apache-2.0 with a NOTICE); the model's `dflash2`
component pins the Q4_K_M file.

The drafter: five layers (32 query heads, 8 K/V heads, FFN 6,912), every one
a 2,048-position sliding window, with each sublayer wrapped in a two-tap
grouped dynamic convolution over the block rows. Context rows are
`rms_norm(fc · [f5; f23; f41; f48])`, projected per layer by the same K/V
weights as the block. A block `[anchor, mask × 7]` (the mask is the target's
normed embedding of token 200056) runs non-causal attention over the window
and the block. The candidate selector takes each row's top 16 of the target
head and walks them: `score = 30 tanh((logit + <P[pred] ⊙ s, S[cand]>) / 30)`
with the predecessor/successor codebooks; greedy rows take the argmax,
coupled (sampled) rows draw with the target sampler's uniform over the 16 in
token order. One pass gives all seven proposals.

- Its context is part of the checkpoints (`DraftShape`: five window layers of
  2,048 rows); window rings are 2,048 + ubatch rows with it attached, so
  in-pass checkpoints keep the same slack. Without the context in the
  checkpoints, a request that restores a boundary and prefills its tail
  would draft from a few tokens.
- GEMVs: int8 WMMA over activations quantized per 32 values. Q8_0 matrices
  use `q8::Gemv8NQ` (`hip/q8_ops.hip`), Q4_K, Q6_K and Q2_K `d2::GemvK` (nibbles,
  sign-shifted 6-bit values and 2-bit values times their 4-bit scale as int8
  operands; the minimum terms from per-32 or per-16 activation sums, laid out
  so each lane loads its rows' values instead of shuffling them). 8 waves per
  16-row tile; as of November 30, 2026, at 8 rows 215 GB/s on the Q4_K head
  and 190 on gate+up. More rows make the K-quant GEMVs compute bound (64
  rows: Q4_K gate+up 77 GB/s, Q8_0 162). Q6_K waves take 128-value halves of
  a superblock (six 16-byte loads; down 93 → 74 µs at 8 rows). The kernels
  before a K-quant GEMV (convolution, residual norm, attention combine,
  SwiGLU) write its int8 input themselves (`d2::KqOut`), so a proposal runs no
  separate quantization, and the second convolution side and the residual
  norm are one kernel (`ConvAddNorm`), the block embedding of every session is
  one launch, and F16 copies are written only for Q8_0 consumers: with the
  injection before it, 88 kernel launches against 137.
- Head: a draft-only Q2_K copy of the target's Q8_0 head (151 MB, made at
  load, tiled per 16 rows so a wave's load of one half superblock reads 512
  contiguous bytes; up to 8 rows, each block takes two 16-row tiles and the
  scale products use packed 16-bit multiplies: 820 → 715 µs) shortlists 64
  rows per draft row, which are rescored exactly with the
  Q8_0 rows before the top 16. On 448 drafter rows the true top 16 were in the
  2-bit top 64 99.4% of the time. Proposals of more than 32 rows (five or more
  sessions) take the Q8_0 head's top 16 directly: at 64 rows the Q2_K GEMV
  takes 4.2 ms, the Q8_0 one 2.8.
- Width policy: a DFlash2 calibration prior per request kind
  (`DraftCalibration::Dflash2`), measured with every draft verified. The
  former DSpark prior (still the copy drafts' starting point) underrates
  DFlash2's proposals (0.25 against a measured 0.44 at probability 0.4–0.5),
  and the policy never revisited bins its first rejections had lowered.
- Shortlist: the top 64 of each row by an exact radix select (the largest
  value of each 32-column group, the 64th largest of those as a threshold,
  then the values of the groups that reach it), 79 → 35 µs for 7 rows.
- Injection (after each verification, the kept rows): the features are
  quantized straight from F32 for `fc`, its norm writes the int8 input of the
  ten K/V GEMVs, and one kernel stores the five layers' rows.
- A proposal costs 2.37 ms over HTTP at short context (2.64 before the
  fusions above, same setup): layers about 1.6, head 0.72, shortlist and
  selection 0.08; the injection 0.21 ms per cycle.

## Serving

- **Loading.** The target and drafter weights stream to the device through
  `hip::WeightUpload`, which reads the files without faulting their mappings.
  The router, loop controllers, bias tables and padded sink projections are
  converted on the device from their uploaded copies; the mapping's pages are
  released once the engine is built (`platform::ReleaseMappedPages`).
  A loaded server with the former DSpark drafter held 0.38 GB of host memory (18.1 GB before
  on Linux, 17.6 GB on Windows, where a mapping's touched pages stay in the
  working set and the RAM prompt cache, sized from free memory, got 0.53 GB
  against 10.7 GB for Qwen 27B on the same binary).
  Weights and scratch are `hipMalloc`ed only: no managed fallback, which on
  Windows would be host RAM outside the GPU carve-out.
- **Cancellation.** A cancelled request's prefill stops at the next
  cancellation point: the end of a layer visit and, in passes over 2,048
  tokens, also between a visit's attention and expert halves. While a
  cancellation check is set, the pass keeps one point queued ahead of the
  device (an event per point), so the check runs while the device works
  instead of milliseconds after the whole pass was queued. After a client
  disconnects mid-prefill the next request starts within 42 to 64 ms (up to
  1.7 s before; 63 to 103 ms with one point per visit of a 4,096-token pass);
  a 34K-token cold prefill runs at 1,972 tokens/s against 1,978 without the
  waits.
- **Pass width.** A prompt that no other request can join prefills in passes
  of 4,096 tokens (`Engine::kPassStride`), and a remainder of up to 6,144
  tokens (`Engine::kUbatch`) runs as one pass instead of a full pass plus a
  short one (`Engine::NextPass`; the runner and the cache's prefill plan use
  the same rule). While a session is free for an arrival, or another one
  decodes, passes stay at 2,048 tokens (`kSharedPassTokens`, the scheduling
  profile's `pass_tokens`), so an arrival still waits for at most one 0.9 s
  pass. Every pass costs about 115 ms plus 0.38 ms per token: each visit
  dequantises every routed expert once, however few tokens it serves. As of
  December 2, 2026, `inkling2_bench` prefills 4,600 tokens at 2,515
  tokens/s (2,282 as a 4,096-token pass plus a 504-token one) and 9,113 at
  2,466 (2,262). Every session's window rings hold the window plus 6,144
  rows: 2,048 rows more than with 4,096-token passes (an estimated
  0.33 GiB per session), and the pass scratch grows by half, plus 0.3 GiB
  for the blocks' F16 copies. The area a
  pass spills its live rows to while another session prefills in its yield
  is allocated only when the server has more than one session.
- **Layered prefill.** A pass yields to the decoders between up to 16 visit
  groups, and every decoding session steps in each yield
  (`max_yield_decode_width = Engine::kMaxDecodeBatch`): batched decode and
  verification inside a yield equal decoding alone, byte for byte
  (`inkling2_spec_test`, first check).
- **Images.** `ImageCache` keeps decoded images (128 MiB of host memory,
  matched on the uploaded bytes and detail) and encoder rows (256 MiB of
  device memory, matched on the SHA-256 of the pixels), so a conversation
  that sends its images again decodes and encodes each once. `Idle()` frees
  the encoder's workspace, which grows to the largest image seen (up to
  about 1 GiB).

## Reasoning and tool calls

The prompt is the official `chat_template.jinja` (byte-identical to the one
in the GGUF, effort levels none 0, minimal 0.1, low 0.2, medium 0.7, high
0.9 by default, xhigh and max 0.99) followed by the assistant header the
model writes first. The template has no off switch: at level 0 (`none`) the
model thinks for 29 to 345 tokens on short prompts. Gufo renders thinking off
as level 0 like llama.cpp and lets the model think: the runner reports
`InitialOutputState::kAuto` for every request, so the parsers and the grammar
accept a thought that the model opens itself. Forcing it off (an answer block
or an empty thought in the prompt, the thinking token masked) moved the model
off its own distribution: with `tool_choice: "auto"`, after the mask it wrote
the call's arguments as text (`tool-schema-edges` text-only case), where
llama.cpp thinks briefly and calls.
The functional suites ask for thinking off to get short fixed answers;
Inkling's Devlab entry sets `thinking_off_reasons`, so they bound that thought
with a reasoning budget and accept it (`tests/functional/thinking.py`).

A required call (`tool_choice` required or a named function) masks the
tokens after a header to a thought (unless a budget closed one) or one
declared function name and the invoke token, so the generated call is the
tokens the next turn's render writes; the host's grammar constrains the
streamed call (`stream_dialect.hpp`). The template writes call arguments
with sorted keys, so the model emits them alphabetically.

The header's name and the JSON's name can differ: asked to call a tool named
like one of its own actions, the model writes another verb in the header,
`read` before `{"name":"edit"}` (also `Read` before `Edit`, `read_file`
before `edit_file` and `write_file`, `shell` before `apply_patch`), and
sampled runs sometimes write a command, `cat /tmp/app.py` (#1436). The JSON
names the call. With tools callable and no response format, the runner
therefore holds back whatever follows a header until the block shows what it
is, as llama.cpp, vLLM and SGLang read it: the invoke token makes it a call's
header, which is dropped, and so does `<|content_text|>` or
`<|content_thinking|>`; `<|end_message|>`, another header or the end of
generation (the end-of-turn token or the token limit; the scheduler asks
`TextModelRunner::HeldText()`) shows it was the block's text. An invoke token
after a text block's words still starts a call; those words stay content.

The template differs from Thinking Machines' renderer (`tml-renderers`
0.5.0, `renderers.Inkling2()`) in how it spells numbers, and Gufo follows the
renderer, as vLLM and SGLang do. Floats are positional for decimal exponents
in [-5, 16) and otherwise use unpadded exponents: tool declarations write
`1e+20`, call arguments `1e20`, and `1e-5` is `0.00001` in both (Python's
`repr` writes `1e-05`). A numeric effort is rounded to thousandths, then to
hundredths, halves to even (0.125 is "0.12"). The reference refuses integers
over 64 bits; Gufo keeps them, as the template does. The four render goldens
that hold such numbers are marked `"spelling": "tml-renderers"`. As of
November 26, 2026, every other checked prompt matched the renderer's token
IDs, apart from the header Gufo appends. Across 92 agent prompts the model
writes that header first with probability at least 1 - 1.1e-8.

vLLM and SGLang add a `tool_choice` instruction that `tml-renderers` does
not write. The text is the same in both: a required call, a named function
and `parallel_tool_calls: false` each append one sentence to a leading system
message, or else to the effort directive. Gufo keeps `tool_choice` out of the
prompt, so a conversation that switches it stays cached (#619); the grammar
forces the call. Sampled without a grammar, the model called a tool 0 times
in 12 for "Hi" and "17 × 23" without the sentence and 12 times in 12 with it.
Under the grammar alone, its thought decided against a call, and 3 of 6
forced calls on the arithmetic question asked for the weather in some city.
With the sentence, every forced call was a search, but thoughts before a
required call grew (greeting 41-151 tokens without it, 324-757 with it).

A turn is a list of blocks, and the model can think again after an answer
block: text, then a thought, then text. A block-boundary probe over 184 agent
replies found this only where the model doubted a finished answer, at 21% in
that context and about 0 elsewhere. After a call, only further calls followed.
The reasoning markup sets `repeats`: the parsers move each later thought to
the reasoning in order, as llama.cpp, vLLM and SGLang return it, so Chat
Completions joins the thoughts and the text. Responses and Messages stream
the blocks as separate items. `ChatMessage::parts` replays them in place,
from Chat `thinking` parts, Messages blocks or consecutive Responses items,
and each text part renders as its own block, as in the reference.
`tml-renderers` itself refuses to write a thought after text in OpenAI Chat
form ("a thinking part after content has no OpenAI Chat form"); its
`bridge_to_next_turn` keeps the sampled tokens.

The prompt context declares itself independent of the tokenization when it
holds no images. The host then aligns a replayed answer to the frontier's
sampled tokens (#1154). The model sometimes samples splits that differ from
the tokenizer's own, for example " cha", "î", "nes" for "chaînes".

## Numerical contract

Every optimisation kept the per-output arithmetic: the same dequantisation,
WMMA operands and ascending-k accumulation, and the same rounding steps (the
fused MoE tail turns off FMA contraction where the kernels it replaced could
not contract). Five prefill changes since December 2, 2026 are not exact:

- Each (token, slot) MoE down row is written as F16 without its routing
  weight; the MoE tail weights and adds the 8 slots in F32 (Loom's layout:
  half the bytes the down GEMM writes and the tail reads).
- The loop controllers (gate, gain and forget products, then the input RMS
  norm) run in one BF16 WMMA kernel. Activations enter as BF16 hi + lo pairs
  and the weights are the exact BF16 copies, so outputs move by about 1e-6
  relative.
- The controllers' inputs (their visit's mixes and the messages) are stored
  as F16 rows, and the sink and dynamic conv-tap products read the F16 copies
  the projections already read.
- The SITU activation and the controllers' tanh take one hardware exp each
  (tanh(x) = (1 − e^−2|x|) / (1 + e^−2|x|), with a 4-term series for
  1 − e^−x near 0) instead of the library's tanhf, sigmoid and exp.
- The attention-residual mixes read F16 copies of the finished blocks and
  of the message bank (written once when a block is finished); the
  partial block they end with stays F32. The mixes then move half the
  bytes.

Against llama.cpp's CPU reference over 9,300 tokens the mean KL is 1.601e-3
(1.598e-3 before; per token, +2e-6 ± 3.4e-5) with 98.10% top-1 agreement
(97.95% before). The one-token decode path scores 1.618e-3 (1.639e-3
before) with 97.92% top-1 (98.05%). The router reading h's F16 copy was rejected: 1.625e-3 and 11
fewer top-1 tokens. Every prefill size takes the same paths, so chunk
invariance holds bit for bit. The last physical layer runs past its K/V
write only for the rows the head and the convolution histories read (every
kernel is per row, so those rows are bit-identical). The checks are byte comparisons of `inkling2_oracle` dumps
(logsumexp and top-64 of all 9,300 positions) against the pre-optimisation
build, for the batched prefill path and the one-token decode path, and
`inkling2_bench --verify`, which compares batched decode of 2 to 8 sessions with
single-session decode.

## Tests and tools

| Target | What it checks |
| --- | --- |
| `inkling2_probe_test` | Probe on synthetic GGUFs (CPU, CTest `inkling2.probe`) |
| `inkling2_text_test [--model GGUF]` | Chat-template text and error goldens from `transformers`, JSON, tool dialect and reasoning controls (CPU, CTest `inkling2.text`); with a model also the tokenizer goldens from the HF tokenizer and the template's tokens |
| `inkling2_cache_test --model GGUF --ids IDS [--chunk-prompt P] [--chunks-only] [--draft DRAFT] [--kv-dtype f16\|q8_0]` | GPU (`DRAFT`: the DFlash2 GGUF): chunk invariance (a prompt split into calls, or a restored prefix plus a tail, equals one prefill), checkpoint capture and restore, restore into a used slot (with a drafter, its proposals after a restore), layered prefill; all bit-exact. Defaults to `q8_0`, the model's storage; `--kv-dtype f16` runs the fp16 reference |
| `inkling2_kv_dtype_test --model GGUF --ids IDS [--n N] [--decode K] [--bytes-only]` | GPU: the stored Q8_0 rows' block saturation and layout (prompt, and the rows the decode writer stores), fp16-vs-Q8_0 top-1, KL and greedy agreement, and the per-session state bytes of both storages |
| `inkling2_kv_contract_test [--rows N] [--verbose]` | GPU, no model: both decode kernels read Q8_0 rows exactly as the fp16 kernel reads the cache they dequantize to (`out` and the split bookkeeping bit-identical), over ring wraps, split boundaries and 1-4 row batches |
| `inkling2_oracle [--kv-dtype f16\|q8_0]` | Teacher-forced dumps; `tests/oracle/compare_dumps.py` scores KL and top-1 against a reference dump. Defaults to `f16`, the reference the QUALITY numbers use, so a reproducibility gate compares like with like; run a storage comparison at `--kv-dtype q8_0` instead |
| `tests/oracle/llama_dump.cpp` | The llama.cpp side of the same dump (CPU backend, or `NGL` layers on the GPU) |
| `inkling2_dflash2_kernels_test` | GPU, no model: the DFlash2 drafter's Q4_K, Q6_K and Q2_K int8 GEMVs against a CPU decode of each format, and its Q2_K head copy against the Q8_0 rows |
| `inkling2_spec_test --model GGUF [--draft DRAFT] [--kv-dtype f16\|q8_0]` | GPU: decoding inside a layered prefill's yields (batches of 2 to 7, batched verification) and verification rows of 2 to 64 tokens byte-identical to one-token decoding; with a drafter, greedy drafting on a real chat prompt equal to plain decoding with at least 20% of proposals kept. Defaults to `q8_0` |
| `inkling2_bench [--kv-dtype f16\|q8_0]` | Prefill and decode speed, `--tails N,...` follow-up turns of N tokens at each depth (with a logits hash), batched decode, `--verify`; `--spec R` verification timing, `--draft` speculative speed, acceptance and calibration. Defaults to `q8_0`; `--kv-dtype f16` is the reference its BENCHMARKS rows were recorded on before December 2026 |

The GPU tests run by hand; hosted CI builds the model (Linux and Windows) and
runs the two CPU tests. `inkling2_kv_contract_test` needs no model but a HIP
device, so it is a target rather than a CTest entry: hosted checks do not build
the HIP extension.

## Possible improvements

Exact, not done yet:

- **Required calls through the grammar.** With reasoning on, the prompt ends
  in a header and the shared grammar writes its call opener before every
  call, so it cannot describe the call; the runner's mask (Select) does.
  For a required call the shared grammar could replace the mask only once
  it can name the function twice.

Kept on purpose:

- **Unicode tables.** The pre-tokenizer's tables (`text/unicode_tables.cpp`)
  are Unicode 16.0, as the tokenizer goldens. ICU (Unicode 17.0), which the
  Qwen tokenizers use, classifies 4,700 code points differently (newly
  assigned ones, and U+0295 as Lo instead of Ll), so switching would change
  tokenization.

Not exact: see [Experiments](EXPERIMENTS.md#not-exact-not-taken).
