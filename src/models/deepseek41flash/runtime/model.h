#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_MODEL_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_MODEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace gufo::distributed {
class TpCommunicator;
}

namespace gufo::expert_stream {
class Store;
}  // namespace gufo::expert_stream
namespace gufo::hip {
class DeviceLoraModel;
struct DeviceLoraPlan;
struct LoadCount;
}  // namespace gufo::hip

struct ds41_tokens {
  int* v;
  int len;
  int cap;
};

/* A byte range of a rendered chat whose control-token spellings are text. */
struct ds41_text_span {
  size_t offset;
  size_t size;
};

struct ds41_engine;
struct ds41_session;

using ds41_session_cancel_fn = bool (*)(void* user_data);

struct ds41_engine_options {
  const char* model_path;
  /* Optional DSpark support model. NULL leaves speculative decoding off and
   * the engine byte-for-byte identical to a non-speculative build. */
  const char* dspark_model_path;
  /* Parse, validate and bind the artifacts without uploading any weights. */
  bool validate_only;
  /* Most prompt tokens per prefill batch, DS41_MIN_PREFILL_BATCH to
   * DS41_MAX_PREFILL_BATCH; 0 takes DS41_DEFAULT_PREFILL_BATCH, or
   * DS41_RESIDENT_PREFILL_BATCH with every expert resident. Larger batches
   * fill the routed expert tiles better for about 0.6 MiB of activations per
   * token. */
  uint32_t prefill_batch;
  /* Prefill runs every decoder layer over every prompt token instead of the
   * decoder SWA bounded replay (ds41_decoder_eval_prompt). Not served: the
   * load probe's replay check measures the replay against it. */
  bool exact_prefill;
  /* Keep only dense weights resident and stream routed experts from the
   * SSD through a bounded cache. False keeps every expert resident, and the
   * open fails when the model does not fit; nullopt streams only then. */
  std::optional<bool> stream_experts;
  /* Streamed expert cache bytes; 0 sizes it from available memory. Nonzero
   * streams. */
  uint64_t expert_cache_bytes;
  /* Runs the engine as rank tp->rank() of a TP2 pair: it loads that rank's
   * rows of the split weights (ds41_tp_split), streams its rows of the
   * routed experts when they do not fit, and exchanges split outputs with
   * the peer, which must run the same evaluations in the same order. Null
   * runs the whole model on this GPU. */
  std::shared_ptr<gufo::distributed::TpCommunicator> tp;
  /* Sessions the caller will create (0: one). Their state counts against the
   * batch scratch on a GPU heap smaller than host memory. */
  uint32_t sessions = 0;
  /* Their context, and what the caller will upload beside the engine: only for
   * the announced memory need. 0: none is announced. */
  uint32_t context = 0;
  uint64_t beside_bytes = 0;
};

/* What the batch scratch leaves of a GPU heap smaller than host memory: the
 * kernels' temporaries (0.1-0.2 GiB) and the heap use HIP does not report (up
 * to 0.8 GiB on a 20 GiB heap). UD-Q4_K_XL served there with 1.2 GiB reported
 * free after loading, and aborted on its first prompt with 0.36 GiB
 * (gufo-org/gufo#2162). */
inline constexpr uint64_t DS41_SMALL_HEAP_RESERVE_BYTES = 960ull << 20;
inline constexpr uint32_t DS41_MIN_PREFILL_BATCH = 16;
/* Wider passes cut the routed experts' cost per row (pp8192 +7% at 4,096
 * rows), but a prompt's first pass waits for its Engram rows from the drive,
 * so it keeps DS41_FIRST_PREFILL_BATCH rows. */
inline constexpr uint32_t DS41_DEFAULT_PREFILL_BATCH = 4096;
inline constexpr uint32_t DS41_FIRST_PREFILL_BATCH = 2048;
/* Rows of a pass beside other sessions (the scheduling profile's pass): the
 * wider default passes held a short arrival's first token behind 2.6 s of
 * prefill instead of 1.4 s (prefill-scheduling). */
inline constexpr uint32_t DS41_SHARED_PREFILL_BATCH = 2048;
inline constexpr uint32_t DS41_MAX_PREFILL_BATCH = 4096;
/* What a prompt pass costs whatever its rows, as it decodes the weights of
 * nearly every expert: 0.25 s measured on real text (UD-IQ2_XXS), less a
 * margin. */
inline constexpr double DS41_PREFILL_PASS_NS = 0.2e9;
/* The default batch once every expert is resident on one GPU and the scratch
 * fits (ds41_resident_prefill_batch): no expert cache wants the memory. */
inline constexpr uint32_t DS41_RESIDENT_PREFILL_BATCH = 8192;
/* Batch scratch of one prefill row, rounded up from 0.6-0.65 MiB. */
inline constexpr uint64_t DS41_PREFILL_ROW_BYTES = 704ull << 10;
/* The widest passes of a resident engine whose scratch past
 * DS41_FIRST_PREFILL_BATCH rows fits `available` bytes (0: unknown) beside the
 * `needed` ones, which reserve the scratch of those first rows. */
constexpr uint32_t ds41_resident_prefill_batch(uint64_t available,
                                               uint64_t needed) {
  for (uint32_t rows = DS41_RESIDENT_PREFILL_BATCH;
       rows > DS41_FIRST_PREFILL_BATCH; rows /= 2)
    if (available == 0 ||
        needed + (rows - DS41_FIRST_PREFILL_BATCH) * DS41_PREFILL_ROW_BYTES <=
            available)
      return rows;
  return DS41_FIRST_PREFILL_BATCH;
}
/* Rows of a streamed engine's wide prefill passes (ds41_decoder_map_wide).
 * Every pass reads each uncached expert its rows route to, so fewer, wider
 * passes read less; the rows borrow about 0.6 MiB each from the expert cache
 * while a prompt runs. */
inline constexpr uint32_t DS41_WIDE_PREFILL_BATCH = 16384;
/* A TP2 rank's pass width: each pass reads every routed expert row once, so
 * a pair with resident experts takes wider passes than one host's. */
inline constexpr uint32_t DS41_TP_PREFILL_BATCH = 8192;

struct ds41_session_snapshot {
  uint8_t* ptr;
  uint64_t len;
  uint64_t cap;
};

struct ds41_session_batch_item {
  ds41_session* session;
  int token;
};

inline constexpr uint32_t DS41_DSPARK_CANDIDATES = 8;

struct ds41_dspark_candidates {
  int32_t ids[DS41_DSPARK_CANDIDATES];
  float logits[DS41_DSPARK_CANDIDATES];
  float confidence;
};

/* Request sampler for a DSpark cycle. NULL keeps the greedy argmax cycle.
 *
 * `sample` draws the next token from one row of target logits with the
 * request's sampling configuration and RNG. Every drawn token is eventually
 * emitted in draw order (accepted rows now, a rejected row as the next cycle's
 * anchor), so the callee may record it as request history immediately.
 * `accept` reports a token the runtime emits without drawing it: the anchor
 * carried over from the previous cycle's rejected row.
 *
 * Optional paired callbacks `propose`/`verify` implement stochastic proposals.
 * `propose` retains the normalized q actually used to draw this position;
 * `verify` returns either that draft (accepted) or an exact residual draw.
 * Each callback and its probability rows belong to one request and one cycle.
 * Greedy-with-penalties and legacy callers retain the point-mass path. */
struct ds41_dspark_sampler {
  void* ctx;
  int (*sample)(void* ctx, const float* logits, uint32_t vocabulary_size);
  void (*accept)(void* ctx, int token);
  int (*propose)(void* ctx, uint32_t row,
                 const ds41_dspark_candidates* candidates) = nullptr;
  int (*verify)(void* ctx, uint32_t row, const float* logits,
                uint32_t vocabulary_size, int draft) = nullptr;
  // Device proposals: `draws` writes count 24-bit uniform draws (in row
  // order) and returns q's temperature; `retain` stores the q a device draw
  // used for row (masses in units of 2^-24), as `propose` would.
  float (*draws)(void* ctx, uint32_t count, uint32_t* out) = nullptr;
  void (*retain)(void* ctx, uint32_t row, const int32_t* ids,
                 const uint32_t* masses, uint32_t size, int token) = nullptr;
  // Accept an already-computed target argmax only when it is also the exact
  // request selection. A false result must leave sampler state unchanged.
  bool (*try_accept_argmax)(void* ctx, int token) = nullptr;
  // Device target draws: `device_temperature` returns the temperature while
  // the request's next selection is plain softmax sampling over the whole
  // vocabulary, or over the tokens a grammar admits (no filters, penalties,
  // forced or deferred token), else 0. `uniform` draws the request's next
  // uniform; `rng`/`set_rng` save and restore its state. Drawn tokens are
  // recorded with `accept`.
  float (*device_temperature)(void* ctx) = nullptr;
  // After a positive `device_temperature`: the grammar's packed mask for that
  // selection (bit t % 32 of word t / 32 admits token t, *words words), valid
  // until the next call, or null when every token is allowed.
  const uint32_t* (*device_mask)(void* ctx, uint32_t* words) = nullptr;
  // Keyed draws (ds41_v41_draws): the temperature while the next selection is
  // softmax sampling over the whole vocabulary, else 0. The selection's key is
  // `rng`'s state before it, and it takes one `uniform`.
  float (*draw_temperature)(void* ctx) = nullptr;
  // Filtered draws on the host: `totals_temperature` returns the temperature
  // while the request's next selection sums the whole row's softmax (top-p
  // without top-k or penalties), else 0. `totals` hands the next `sample` or
  // `verify` call that row's largest logit and softmax sum, computed on the
  // device, in place of its own two passes over the row.
  float (*totals_temperature)(void* ctx, uint32_t vocabulary_size) = nullptr;
  void (*totals)(void* ctx, double maximum, double sum) = nullptr;
  double (*uniform)(void* ctx) = nullptr;
  uint64_t (*rng)(void* ctx) = nullptr;
  void (*set_rng)(void* ctx, uint64_t state) = nullptr;
  // A TP2 rank without the drafter adopts its peer's verification of a
  // sampled block. `adopt` records a token the peer drew from target row
  // `logits` (the same row on both ranks) as `sample` would have; null when
  // the request keeps no logprobs, and `accept` records it instead.
  void (*adopt)(void* ctx, const float* logits, uint32_t vocabulary_size,
                int token) = nullptr;
  // Inside a handler for an exception a callback threw: 2 for a constraint's
  // runtime failure, which both ranks meet and which fails the request only,
  // else 1. `raise` throws the failure of kind 2 with the peer's message.
  int (*failure)(void* ctx) = nullptr;
  void (*raise)(void* ctx, const char* message) = nullptr;
  // A greedy request that only observes logprobs keeps the greedy step:
  // prompt lookup indexes generated tokens as without a sampler.
  bool unmodified_argmax = false;
};

struct ds41_session_dspark_batch_item {
  ds41_session* session;
  int* emitted;
  int emitted_cap;
  uint32_t max_draft_tokens;
  int* n_emitted;
  const ds41_dspark_sampler* sampler;
  bool stop_at_eos = false;
  /* With it, an adapted target's nonfinite logits fail only this item: set
   * to true, the session invalid and no token emitted. */
  bool* nonfinite = nullptr;
};

/* The image placeholder token: every position of an image span holds it. */
inline constexpr int DS41_IMAGE_TOKEN = 129264;

/* One image span's input embeddings: device rows [rows][5120] for the
 * positions [pos, pos + rows), delimiters included. */
struct ds41_image_span {
  uint32_t pos;
  uint32_t rows;
  const float* data;
};

inline constexpr int DS41_SESSION_SYNC_INTERRUPTED = 2;
inline constexpr std::uint32_t DS41_SESSION_PAYLOAD_VERSION = 6;

int ds41_engine_open(ds41_engine** out, const ds41_engine_options* options);
void ds41_engine_close(ds41_engine* engine);
/* Streamed engines: the expert store, which serving sizes once the sessions
 * exist; null for a resident engine. */
gufo::expert_stream::Store* ds41_engine_expert_store(ds41_engine* engine);
/* Without serving (gufo prompt, gufo bench, probes): sizes and fills the
 * streamed expert cache from the memory available now, leaving headroom for
 * the sessions. True for a resident engine. */
bool ds41_engine_fit_expert_cache(ds41_engine* engine);
int ds41_engine_vocab_size(const ds41_engine* engine);
int ds41_engine_think_end_token(const ds41_engine* engine);
const char* ds41_engine_model_name(const ds41_engine* engine);

void ds41_tokens_free(ds41_tokens* tokens);
/* `text` is `len` bytes and may hold NULs, which tokenize as bytes. */
void ds41_tokenize_text(ds41_engine* engine, const char* text, size_t len,
                        ds41_tokens* out);
/* Control-token spellings become their tokens, except where they overlap
 * one of `literal` (ordered byte ranges of `text`), which stays text. With
 * `grounding`, the eight grounding markers are control tokens too. */
void ds41_tokenize_rendered_chat(ds41_engine* engine, const char* text,
                                 size_t len, ds41_tokens* out,
                                 const ds41_text_span* literal = nullptr,
                                 size_t n_literal = 0, bool grounding = false);
/* Where the last pretokenizer piece of plain `text` starts: appending to
 * `text` can change only that piece. */
size_t ds41_last_piece_start(const char* text, size_t len);
char* ds41_token_text(ds41_engine* engine, int token, size_t* length);
int ds41_token_eos(const ds41_engine* engine);
bool ds41_token_is_stop(const ds41_engine* engine, int token);

int ds41_session_create(ds41_session** out, ds41_engine* engine,
                        int context_size, bool use_dspark);
void ds41_session_free(ds41_session* session);
bool ds41_session_dspark_enabled(const ds41_session* session);
/* Evaluates the prompt from the longest evaluated prefix. The prompt is the
 * first part of a prompt ending at prompt_end (0: prompt->len), which
 * decides the decoder's bounded replay (ds41_decoder_eval_prompt; none with
 * the engine's exact_prefill). A state synced to a shorter part holds the
 * decoder rows from replay_from(prompt_end) on, so it continues only prompts
 * whose replay starts there or later (ds41_session_can_continue); any other
 * prompt evaluates from the start. `images` replace the input embeddings of the
 * positions they cover (ds41_decoder_set_images). `after` holds the tokens the
 * next sync evaluates after this prompt: the last batch reads their Engram
 * rows ahead (ds41_decoder_set_lookahead). */
int ds41_session_sync(ds41_session* session, const ds41_tokens* prompt,
                      int prompt_end, char* error, size_t error_capacity,
                      const ds41_image_span* images = nullptr,
                      size_t n_images = 0, const int* after = nullptr,
                      size_t n_after = 0);
int ds41_session_argmax(const ds41_session* session);
int ds41_session_sample(const ds41_session* session, float temperature,
                        int top_k, float top_p, float min_p,
                        uint64_t* rng_state);
/* Draws from the frontier's softmax at `temperature` under `key`
 * (ds41_v41_draws). The next single-token evaluation then draws its own
 * token under `next_key`, before its one device sync. Nonzero without a
 * finite logit. */
int ds41_session_draw(ds41_session* session, float temperature, uint64_t key,
                      uint64_t next_key, int* token);
int ds41_session_eval(ds41_session* session, int token, char* error,
                      size_t error_capacity);
int ds41_sessions_eval_batch(const ds41_session_batch_item* items,
                             size_t item_count, char* error,
                             size_t error_capacity);
void ds41_session_begin_request(ds41_session* session);
bool ds41_engine_has_dspark(const ds41_engine* engine);
/* A TP2 rank whose pair runs a DSpark drafter (on either rank): its DSpark
 * cycles take each block from the drafting rank. */
bool ds41_engine_tp_drafts(const ds41_engine* engine);
bool ds41_engine_exact_prefill(const ds41_engine* engine);
/* Most prompt tokens per prefill batch (ds41_engine_options::prefill_batch). */
uint32_t ds41_engine_prefill_batch(const ds41_engine* engine);
/* Uploads the MoE gates' image routing bias (blk.N.exp_probs_b_vl). Then
 * every position holding DS41_IMAGE_TOKEN is an image position, as the
 * official image mask: it takes no part in an Engram n-gram and receives no
 * Engram term, and its experts are selected with the image bias. Enable it
 * before creating sessions. */
int ds41_engine_enable_image_routing(ds41_engine* engine);
bool ds41_engine_has_image_bias(const ds41_engine* engine);
int ds41_sessions_dspark_step_batch(const ds41_session_dspark_batch_item* items,
                                    size_t item_count, char* error,
                                    size_t error_capacity);
/* A speculative step leaves its last emitted token unevaluated (the next
 * step's anchor). Evaluates it, so plain steps can continue; a no-op without
 * one. ds41_session_eval refuses while such a token is outstanding. */
int ds41_session_flush(ds41_session* session, char* error,
                       size_t error_capacity);
void ds41_session_dspark_stats(const ds41_session* session, uint64_t* drafted,
                               uint64_t* accepted, uint64_t* support_drafted,
                               uint64_t* support_accepted,
                               uint64_t* positional_accepted, uint64_t* anchors,
                               uint64_t* full_blocks, uint64_t* steps,
                               uint64_t* skipped, uint32_t* context_tokens);
/* Prompt-lookup copies verified by DSpark steps. */
void ds41_session_lookup_stats(const ds41_session* session, uint64_t* cycles,
                               uint64_t* copied, uint64_t* accepted);
/* The prompt-lookup state the token history cannot rebuild
 * (PromptLookup::State); setting it fails unless it fits the session's
 * tokens. */
void ds41_session_lookup_state(const ds41_session* session, uint32_t* resume,
                               uint32_t* request_start);
int ds41_session_set_lookup_state(ds41_session* session, uint32_t resume,
                                  uint32_t request_start);
int ds41_session_copy_logits(const ds41_session* session, float* out,
                             int capacity);
int ds41_session_save_snapshot(const ds41_session* session,
                               ds41_session_snapshot* snapshot, char* error,
                               size_t error_capacity);
int ds41_session_load_snapshot(ds41_session* session,
                               const ds41_session_snapshot* snapshot,
                               char* error, size_t error_capacity);
void ds41_session_snapshot_free(ds41_session_snapshot* snapshot);
void ds41_session_set_cancel(ds41_session* session,
                             ds41_session_cancel_fn callback, void* user_data);
void ds41_session_invalidate(ds41_session* session);
int ds41_session_pos(const ds41_session* session);
int ds41_session_ctx(const ds41_session* session);
uint32_t ds41_session_prefill_capacity(const ds41_session* session);
uint64_t ds41_session_payload_bytes(const ds41_session* session);

/* Single-sequence V4.1 decoder from position 0. Prompts run layer-major in
 * batches of up to ds41_decoder_batch_capacity tokens; decode is a batch of
 * one. */
struct ds41_decoder;
/* Called after each block with the [hc, dim] residual streams and the routed
 * expert ids of that layer for the batch's last token, in host memory. */
typedef void (*ds41_decoder_layer_fn)(void* ctx, uint32_t layer,
                                      const float* hidden,
                                      const int32_t* experts);
ds41_decoder* ds41_decoder_create(ds41_engine* engine, uint32_t context);
/* Adds what the first decoder of `context` tokens would allocate to `count`,
 * without a device: the scratch all decoders share to its buffers, a session's
 * own to its state. `streams`: the engine will stream its experts. */
bool ds41_decoder_count(ds41_engine* engine, uint32_t context, bool streams,
                        gufo::hip::LoadCount& count);
void ds41_decoder_destroy(ds41_decoder* decoder);
uint32_t ds41_decoder_batch_capacity(const ds41_decoder* decoder);
/* Rows of the next batch of a prompt whose `n` remaining tokens are at the
 * decoder's position: the batch capacity when the batch before it read its
 * Engram rows ahead. Otherwise the batch waits for its own Engram rows, so it
 * takes DS41_FIRST_PREFILL_BATCH rows and the next ones are read during it,
 * unless more rows save the prompt a whole pass and that pass, its reads of
 * uncached experts included, costs more than what reading ahead can hide:
 * this then reads a few of those rows and times them. */
uint32_t ds41_decoder_first_batch(ds41_decoder* decoder, const int* tokens,
                                  uint64_t n);
/* Wide prefill rows. A streamed engine at the default batch reserves its
 * batch scratch for DS41_WIDE_PREFILL_BATCH rows and backs the rows past the
 * default batch, and their pinned Engram and embedding rows, only between
 * ds41_decoder_map_wide and ds41_decoder_release_wide; meanwhile the batch
 * capacity is DS41_WIDE_PREFILL_BATCH. The scratch is shared by every decoder
 * of the engine and context. A map backs the rows a prompt of `rows`
 * tokens needs (0: every wide row), and the batch capacity is then that
 * many rows; wide_bytes is the memory such a map takes (0: no wide rows).
 * prefill_width is the batch a prompt with `remaining` uncached
 * tokens runs at once its rows are mapped. map returns 0 on success; release
 * waits for the device. */
uint64_t ds41_decoder_wide_bytes(const ds41_decoder* decoder, uint64_t rows);
uint32_t ds41_decoder_prefill_width(const ds41_decoder* decoder,
                                    uint64_t remaining);
int ds41_decoder_map_wide(ds41_decoder* decoder, uint64_t rows);
void ds41_decoder_release_wide(ds41_decoder* decoder);
/* Releases the wide rows of every decoder of the engine. */
void ds41_engine_release_wide(ds41_engine* engine);
/* Evaluates `n` tokens (n <= batch capacity) at the next positions. Writes
 * vocabulary logits for the last `logit_rows` tokens (0 to n) to `logits`,
 * row-major; logits may be NULL when logit_rows is 0. */
int ds41_decoder_eval(ds41_decoder* decoder, const int* tokens, uint32_t n,
                      float* logits, uint32_t logit_rows,
                      ds41_decoder_layer_fn layer_fn, void* ctx);
/* Decoder SWA bounded replay, as in DeepSeek's DeepInfer: of a prompt ending
 * at prompt_end, the decoder layers run only the last
 * DS41_DECODER_REPLAY_ROWS positions (the 128-row window and 12 rows of
 * backtracking) and their windows start there; the first decoder layer
 * still compresses every position for the global KV and index keys.
 * ds41_decoder_eval_prompt evaluates `n` tokens of such a prompt
 * (pos + n <= prompt_end); its logit rows and DSpark features come from the
 * replayed positions only, and the window state is complete once the
 * evaluation reaches prompt_end. */
#define DS41_DECODER_REPLAY_ROWS 140u
int ds41_decoder_eval_prompt(ds41_decoder* decoder, const int* tokens,
                             uint32_t n, uint32_t prompt_end, float* logits,
                             uint32_t logit_rows);
/* The fewest rows that take a prompt pass's batched kernels in every layer.
 * Fewer take a decode step's in some, which round otherwise. */
inline constexpr uint32_t DS41_MIN_PASS_ROWS = 16;
/* Where a pass of a prompt from `begin` ends that could reach `end`, when the
 * next passes stop at `stop` (a checkpoint, or the prompt's end) on the way to
 * `prompt_end` (0: every decoder row runs). Budgets, other requests and read
 * times move `end`, and the reply must not depend on them: a pass that does not
 * reach `stop` ends earlier rather than leave it fewer than DS41_MIN_PASS_ROWS
 * rows, and never divides the rows that the decoder layers replay. It takes no
 * more passes. */
constexpr uint64_t ds41_prefill_pass_end(uint64_t begin, uint64_t end,
                                         uint64_t stop, uint64_t prompt_end) {
  if (end >= stop)
    return stop;
  uint64_t last = stop > DS41_MIN_PASS_ROWS ? stop - DS41_MIN_PASS_ROWS : 0;
  if (prompt_end != 0)
    last = std::min<uint64_t>(last, prompt_end > DS41_DECODER_REPLAY_ROWS
                                        ? prompt_end - DS41_DECODER_REPLAY_ROWS
                                        : 0);
  /* An even position, which the cache can capture inside a pass: as a pass end
   * of its own it would divide some runs and not others. */
  last -= last % 2;
  /* A budget this small has to end the pass somewhere. */
  return end > last && last >= begin + DS41_MIN_PASS_ROWS ? last : end;
}
/* In-pass captures. An evaluation that passes or ends at one of these
 * ascending positions keeps the encoder layers' window rings aside as an
 * evaluation ending there would leave them; they stay set, and held, until
 * the next call (n = 0: none).
 * Every other part of the state at such a position is a prefix of the
 * state the evaluation leaves: the compressed rows and index keys are
 * written once per position, and the decoder layers hold no rows of a
 * position DS41_DECODER_REPLAY_ROWS or more before the prompt's end.
 * capture_window returns the kept ring of an encoder layer
 * ([DS41_N_SWA, head_dim], slot = position % DS41_N_SWA), or NULL when no
 * evaluation has covered the capture. */
#define DS41_DECODER_MAX_CAPTURES 8u
/* Whether the decoder's prompts take them, as a pass split at a capture
 * decodes its experts' weights again (and reads the uncached ones again): its
 * engine replays the decoder layers over a prompt's last rows only. */
bool ds41_decoder_in_pass_captures(const ds41_decoder* decoder);
int ds41_decoder_set_captures(ds41_decoder* decoder, const uint32_t* positions,
                              uint32_t n);
void* ds41_decoder_capture_window(const ds41_decoder* decoder, uint32_t index,
                                  uint32_t layer);
/* Tokens of the prompt batch that follows the next evaluation (n = 0:
 * none). Once that evaluation's Engram rows are read, it reads theirs, and
 * the following evaluation uses them when it evaluates exactly these tokens
 * at the next position after the same history. */
int ds41_decoder_set_lookahead(ds41_decoder* decoder, const int* tokens,
                               uint32_t n);
/* Image spans whose rows replace the token embeddings of the positions
 * they cover in later evaluations, until replaced; the device rows must
 * outlive them. Positions holding DS41_IMAGE_TOKEN outside every span keep
 * the token's embedding. */
void ds41_decoder_set_images(ds41_decoder* decoder,
                             const ds41_image_span* images, size_t n_images);
/* Brings the first weights of the decoder's next evaluation, of a few tokens,
 * into the last level cache behind the matvecs launched so far
 * (ds41_v41_read_on). False when the launch failed. */
bool ds41_decoder_read_ahead(ds41_decoder* decoder);
struct ds41_v41_read_on_list;
/* The weights that matvecs on the same stream read after each evaluation of a
 * few tokens and before the next one, whose first weights
 * ds41_decoder_read_ahead then brings: the evaluation reads these ahead. */
void ds41_decoder_follow(ds41_decoder* decoder,
                         const ds41_v41_read_on_list* next);
/* Rows a speculative batch may hold. With `argmax`, the evaluations also
 * leave each row's ds41_sample_argmax there, computed on the device, or with
 * `draws` too (and no host logits) each row's selection (ds41_v41_draws):
 * the logits are then computed only if something reads them. */
struct ds41_v41_draws;
#define DS41_DECODER_MAX_SPECULATIVE 16
/* ds41_decoder_eval of `n` tokens (n <= DS41_DECODER_MAX_SPECULATIVE) with
 * logits for every row, whose window rows and compressor inputs stay pending
 * until ds41_decoder_commit keeps a prefix of them. The decoder's position
 * advances by n meanwhile; no other evaluation may run before the commit. */
int ds41_decoder_eval_speculative(ds41_decoder* decoder, const int* tokens,
                                  uint32_t n, float* logits,
                                  int32_t* argmax = nullptr,
                                  const ds41_v41_draws* draws = nullptr);
/* Rows a joint speculative evaluation may hold in total. */
#define DS41_DECODER_MAX_JOINT 16
/* ds41_decoder_eval_speculative of tokens[i] (ns[i] rows) on decoders[i],
 * for `count` distinct decoders of one engine and context, as one batch of
 * at most DS41_DECODER_MAX_JOINT rows: each decoder's logits and state are
 * those of its own evaluation. Returns 2, changing nothing, for batches it
 * does not take (image tokens, other activations, different LoRA selections,
 * too many rows), and 3 for nonfinite logits of an adapted target: the
 * decoders keep their state, and their own evaluations tell which failed. */
int ds41_decoder_eval_joint(ds41_decoder* const* decoders,
                            const int* const* tokens, const uint32_t* ns,
                            uint32_t count, float* const* logits,
                            int32_t* const* argmax = nullptr,
                            const ds41_v41_draws* const* draws = nullptr);
/* Keeps the first `keep` (1 to n) tokens of the pending speculative batch,
 * leaving the state of an evaluation of exactly those tokens. */
int ds41_decoder_commit(ds41_decoder* decoder, uint32_t keep);
/* Whether the last evaluation selected its tokens without computing their
 * logits; reading a row computes them. */
bool ds41_decoder_selected_only(const ds41_decoder* decoder);

/* Request LoRA. A layer's adapted projections; site = layer *
 * DS41_N_LORA_SITES + one of these. The output-LoRA names elsewhere
 * (DS41_N_LORA_Q, DS41_N_LORA_O) are the model's own factored projections. */
enum ds41_lora_site {
  DS41_LORA_ATTN_OUTPUT_B,
  DS41_LORA_FFN_DOWN_SHEXP,
  DS41_LORA_FFN_DOWN_EXPS,
  DS41_LORA_ENGRAM_KV,
  DS41_N_LORA_SITES,
};
/* Installs the selection's updates for the decoder's later evaluations (null:
 * none) and returns whether it changed: the caller then resets the decoder.
 * Throws, changing nothing, for a selection of another model. */
bool ds41_decoder_install_lora(
    ds41_decoder* decoder, const gufo::hip::DeviceLoraModel& model,
    std::shared_ptr<const gufo::ext::TextLoraSelection> selection);
/* The installed plan, or null. */
gufo::hip::DeviceLoraPlan* ds41_decoder_lora(const ds41_decoder* decoder);
/* Whether the last evaluation failed because the adapted target produced
 * nonfinite logits. */
bool ds41_decoder_lora_nonfinite(const ds41_decoder* decoder);
/* Clears the nonfinite flag (on reset, invalidation or before an evaluation). */
void ds41_decoder_clear_lora_nonfinite(ds41_decoder* decoder);
/* ds41_decoder_eval of one token. */
int ds41_decoder_step(ds41_decoder* decoder, int token, float* logits,
                      ds41_decoder_layer_fn layer_fn, void* ctx);
uint32_t ds41_decoder_pos(const ds41_decoder* decoder);
/* Returns to position 0 with the windows and pools zeroed on the device; rows
 * past the position are never read again. */
int ds41_decoder_reset(ds41_decoder* decoder);
/* Appends the decoder state to `out`; load consumes it from `data`. */
uint64_t ds41_decoder_state_bytes(const ds41_decoder* decoder);
int ds41_decoder_save(const ds41_decoder* decoder, std::vector<uint8_t>* out);
int ds41_decoder_load(ds41_decoder* decoder, const uint8_t* data, uint64_t size,
                      uint64_t* consumed);

/* Decoder state arrays, for the component cache. Row parts hold one row per
 * compression ratio tokens of a KV source layer; the others are whole. */
enum ds41_state_part {
  DS41_STATE_WINDOW,      /* sliding-window ring, every layer */
  DS41_STATE_COMP,        /* compressed KV, FP4 codes */
  DS41_STATE_COMP_SCALE,  /* compressed KV, FP4 scales */
  DS41_STATE_INDEX_K,     /* index K, FP4 codes */
  DS41_STATE_INDEX_SCALE, /* index K, FP4 scales */
  DS41_STATE_POOL_KV,     /* compressor frontier */
  DS41_STATE_POOL_SCORE,
};
/* Device memory of a layer's part, with the bytes of one row (row parts) or
 * of the whole part in *bytes; NULL when the layer has no such part. */
void* ds41_decoder_state_part(ds41_decoder* decoder, uint32_t layer, int part,
                              uint64_t* bytes);
/* Tokens per row of a KV source layer's row parts; 0 for other layers. */
uint32_t ds41_layer_state_ratio(uint32_t layer);
/* The same ratio as the compiled layout declares it. Loading refuses an
 * artifact whose ratios differ, so it equals ds41_layer_state_ratio once a
 * model is loaded, and needs none. */
uint32_t ds41_layer_layout_state_ratio(uint32_t layer);
/* Adopts state restored into the decoder's arrays at `n` tokens, rebuilding
 * the Engram n-gram history from the tokens. */
int ds41_decoder_adopt(ds41_decoder* decoder, const int* tokens, uint32_t n);

/* Positions [first, end) are about to be evaluated (rows written). */
typedef void (*ds41_session_write_fn)(void* user_data, uint32_t first,
                                      uint32_t end);
void ds41_session_set_write_hook(ds41_session* session,
                                 ds41_session_write_fn callback,
                                 void* user_data);
ds41_decoder* ds41_session_decoder(ds41_session* session);
/* Whether the session holds evaluated state (false after a failed step). */
bool ds41_session_valid(const ds41_session* session);
/* Whether the frontier has logits to select from. The last step of a TP2 pair
 * leaves none when it selected its token without them. */
bool ds41_session_has_logits(const ds41_session* session);
/* The evaluated tokens and the frontier logits (vocabulary floats). */
const int* ds41_session_tokens(const ds41_session* session);
float* ds41_session_logits(ds41_session* session);
/* Starts a restore of `n` tokens: invalidates the session and returns its
 * token buffer, resized to n, for the caller to fill with the logits. */
int* ds41_session_begin_restore(ds41_session* session, uint32_t n);
/* Adopts the restored tokens, logits and decoder state, whose decoder rows
 * start at decoder_from (ds41_session_decoder_from at capture). */
int ds41_session_finish_restore(ds41_session* session, uint32_t decoder_from);
/* The first position whose decoder-layer rows the session holds through its
 * frontier (the frontier itself when the last batch skipped them all). */
uint32_t ds41_session_decoder_from(const ds41_session* session);
/* Whether the session's state continues a prompt ending at prompt_end: its
 * decoder rows cover the replay, and a prompt ending at the frontier gets
 * its logits. */
bool ds41_session_can_continue(const ds41_session* session, uint32_t prompt_end);
/* The drafter's device rings and the positions [start, end) they hold
 * (null and 0 without a drafter). Restoring a range needs end equal to the
 * session position; finish_restore empties it first. */
uint64_t ds41_dspark_ring_bytes(void);
void* ds41_session_dspark_ring(ds41_session* session, uint64_t* bytes);
int ds41_session_dspark_range(const ds41_session* session, uint32_t* start, uint32_t* end);
int ds41_session_dspark_set_range(ds41_session* session, uint32_t start, uint32_t end);

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_MODEL_H_
