/* DeepSeek V4.1 Flash request sessions over the decoder.
 *
 * A session owns one decoder and the tokens it has evaluated. Sync reuses
 * the evaluated prefix when the prompt extends it and otherwise starts over,
 * evaluating the rest in decoder-sized batches; snapshots carry the tokens,
 * frontier logits and decoder state. With a DSpark drafter, a step drafts a
 * block after the anchor, verifies it in one speculative evaluation and keeps
 * the accepted prefix (ds41_decoder_commit); the drafter's rings follow every
 * evaluated position. Where the context repeats earlier tokens, a step
 * verifies the tokens that followed them (prompt lookup) instead of a draft. */
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "ds41_v41.h"
#include "model.h"
#include "native_internal.h"
#include "prompt_lookup.hpp"
#include "tp.h"
#include "tp_dspark.h"
#include "v41_dspark.h"

int ds41_sample_argmax(const float* logits, uint32_t vocabulary_size);
int ds41_sample_top_p_min_p(const float* logits, uint32_t vocabulary_size,
                            float temperature, int top_k, float top_p,
                            float min_p, uint64_t* rng_state);

struct ds41_session {
  ds41_engine* engine = nullptr;
  ds41_decoder* decoder = nullptr;
  int context = 0;
  std::vector<int> tokens;
  /* Pinned: the GPU copies the rows below and `logits`, the frontier's. */
  gufo::hip::HostAllocations host;
  std::span<float> logits;
  /* When true, the session's frontier logits are still on the device at row
   * `logits_row` of the last evaluation; materialized lazily on host reads or
   * before another session overwrites the shared logits buffer. */
  mutable bool logits_dirty = false;
  mutable uint32_t logits_row = 0;
  /* After a greedy selection, a single-token evaluation also takes its
   * argmax on the device (argmax_token, set while argmax_ready), so the next
   * greedy selection reads no logits. */
  mutable bool greedy = false;
  mutable bool argmax_ready = false;
  int32_t argmax_token = -1;
  /* The same for a request that draws by key: the last draw's temperature and
   * the next one's key (temperature 0 after another selection), and those
   * argmax_token was drawn with. */
  mutable float draw_temperature = 0.0f;
  uint64_t draw_key = 0;
  float drawn_temperature = 0.0f;
  uint64_t drawn_key = 0;
  bool valid = false;
  /* The first position whose decoder-layer rows the windows hold, through
   * the frontier: rows before it skipped the decoder (bounded replay). */
  uint32_t decoder_from = 0;
  ds41_session_cancel_fn cancel = nullptr;
  void* cancel_data = nullptr;
  ds41_session_write_fn before_write = nullptr;
  void* write_data = nullptr;
  ds41_dspark_state* dspark = nullptr;
  /* A TP2 rank without the pair's drafter: its DSpark cycles verify the
   * blocks its peer drafts (share_tp_block). */
  bool tp_dspark = false;
  /* Its stand-in for the drafter rings, zero, so both ranks' checkpoints
   * hold the same components. */
  void* tp_ring = nullptr;
  gufo::models::deepseek_v41_flash::lookup::PromptLookup<int> lookup;
  size_t think_close_pos = std::numeric_limits<size_t>::max();
  size_t think_scan_pos = 0;
  uint32_t think_scan_request_start =
      gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>::kNoState;
  /* The last token a speculative step emitted, not evaluated yet: the next
   * step's anchor, or evaluated by ds41_session_flush before a plain step. */
  int next = -1;
  /* The request's last selection was drawn by key. */
  bool drew_by_key = false;
  /* Rows of a verification: the anchor and up to 15 copied tokens. Every row
   * of a speculative evaluation keeps single-token numerics. */
  static constexpr uint32_t kVerifyRows = DS41_DECODER_MAX_SPECULATIVE;
  static constexpr float kAcceptPrior = 0.7f;
  /* Greedy and keyed cycles with the drafter's learned acceptance head draft
   * the request's limit and verify the prefix that maximizes the expected
   * emitted tokens over the cycle's time, with the head's predictions as the
   * acceptance estimates. Each emitted token takes one draw at its position
   * whatever the prefix, so the timing-based cut leaves outputs unchanged.
   * Sampled cycles verify the prefix whose q top probability is
   * >= kConfidentDraft: diffuse rows are accepted 19-51% of the time, against
   * 85% for the rest; the learned cut measured no gain there. That cut
   * depends only on q, never on timing, so seeded replay is unaffected. */
  static constexpr float kConfidentDraft = 0.6f;
  /* Plain steps before a one-draft cycle re-measures acceptance: from the
   * first, doubling while the policy keeps returning to plain steps. */
  static constexpr uint32_t kProbeFirst = 4, kProbeMax = 64;
  /* The same between tries of learned cycles, which start a little ahead of
   * plain steps, and a request further. */
  static constexpr uint32_t kTrialFirst = 8, kTrialMax = 128;
  static constexpr float kTrialLead = 1.05f, kRequestLead = 1.25f;
  /* The tokens of a learned cycle before a request has any. */
  static constexpr float kRecentPrior = 2.5f;
  static constexpr float kPairMs[DS41_DSPARK_BLOCK + 1] = {28.6f, 39.1f, 47.0f,
                                                           55.8f, 64.0f, 72.2f};
  /* Draft length policy: drafts per cycle maximize the expected emitted
   * tokens over the cycle's time. accept[k] estimates P(draft k + 1 is
   * accepted | the drafts before it were), verify_ms[w] is the time to verify
   * w drafts (verify_ms[0]: a plain step) and draft_ms the drafter pass. The
   * times start from gfx1151 measurements, of one host or a pair (kPairMs), and
   * follow the session; estimates of positions past the drafted ones relax
   * toward the prior, so longer drafts are retried.
   *
   * Learned cycles draft first and know each block's own chances. They verify
   * the drafts whose expected tokens are worth their time at the rate the
   * request runs at, tokens / time_ms over its recent drafted cycles:
   * the best rate of each cycle alone would cut the good blocks short. While
   * that rate is below plain steps' (`trial` counts the steps to the next try)
   * they do not draft. */
  struct {
    float accept[DS41_DSPARK_BLOCK] = {kAcceptPrior, kAcceptPrior, kAcceptPrior,
                                       kAcceptPrior, kAcceptPrior};
    float verify_ms[DS41_DSPARK_BLOCK + 1] = {46.8f, 57.3f, 69.1f,
                                              77.7f, 85.9f, 93.1f};
    float draft_ms = 4.6f;
    float tokens = 0.0f, time_ms = 0.0f;
    float recent = kRecentPrior;  // `tokens` over the last few cycles
    uint32_t trial = 0, trial_steps = kTrialFirst;
    uint32_t plain = 0;  // plain steps since the last cycle
    uint32_t probe =
        kProbeFirst;  // plain steps before a one-draft cycle re-measures
  } policy;
  std::span<float> spec_logits;  // [kVerifyRows], in `host`
  struct {
    uint64_t drafted = 0, accepted = 0, support_drafted = 0,
             support_accepted = 0, positional = 0;
    uint64_t anchors = 0, full_blocks = 0, steps = 0;
    uint64_t lookup_cycles = 0, lookup_copied = 0, lookup_accepted = 0;
  } stats;
};

namespace {

constexpr uint64_t kPayloadMagic = 0x3353534531345344ull;  // "DS41ESS3"

void set_error(char* error, size_t capacity, const char* message) {
  if (error && capacity)
    snprintf(error, capacity, "%s", message);
}

uint32_t vocab(const ds41_session* s) {
  return (uint32_t)ds41_engine_vocab_size(s->engine);
}

void reset_think_close_cache(ds41_session* s) {
  using Lookup = gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>;
  s->think_scan_request_start = Lookup::kNoState;
  s->think_scan_pos = 0;
  s->think_close_pos = std::numeric_limits<size_t>::max();
}

size_t sampled_lookup_source_end(ds41_session* s) {
  using Lookup = gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>;
  const uint32_t request_start = s->lookup.Save().request_start;
  if (request_start == Lookup::kNoState || request_start > s->tokens.size()) {
    return s->tokens.size();
  }
  const int think_end = ds41_engine_think_end_token(s->engine);
  if (think_end < 0) {
    return request_start;
  }
  if (s->think_scan_request_start != request_start ||
      s->think_scan_pos > s->tokens.size()) {
    s->think_scan_request_start = request_start;
    s->think_scan_pos = request_start;
    s->think_close_pos = std::numeric_limits<size_t>::max();
  }
  if (s->think_close_pos == std::numeric_limits<size_t>::max()) {
    for (; s->think_scan_pos < s->tokens.size(); ++s->think_scan_pos) {
      if (s->tokens[s->think_scan_pos] == think_end) {
        s->think_close_pos = s->think_scan_pos;
        break;
      }
    }
  }
  if (s->think_close_pos != std::numeric_limits<size_t>::max() &&
      s->think_close_pos > request_start) {
    return s->think_close_pos;
  }
  return request_start;
}

bool cancelled(const ds41_session* s) {
  return s->cancel && s->cancel(s->cancel_data);
}

/* Positions of a prompt ending at prompt_end that the decoder layers run. */
uint32_t replay_from(uint32_t prompt_end) {
  return prompt_end > DS41_DECODER_REPLAY_ROWS
             ? prompt_end - DS41_DECODER_REPLAY_ROWS
             : 0;
}

/* The first logit of a frontier without logits: a NaN no kernel makes, which
 * a checkpoint of the frontier keeps. */
constexpr uint32_t kNoLogits = 0x7FC0D541u;
bool has_host_logits(const ds41_session* s) {
  return memcmp(s->logits.data(), &kNoLogits, sizeof(kNoLogits)) != 0;
}

void untrack_dirty_logits(const ds41_session* s) {
  if (!s)
    return;
  s->logits_dirty = false;
  ds41_engine* e = s->engine;
  if (!e)
    return;
  for (uint32_t i = 0; i < e->n_dirty_logits; ++i) {
    if (e->dirty_logits[i] == s) {
      e->dirty_logits[i] = e->dirty_logits[--e->n_dirty_logits];
      break;
    }
  }
}

void track_dirty_logits(ds41_session* s, uint32_t row) {
  if (!s || !s->engine)
    return;
  if (s->engine->tp && ds41_decoder_selected_only(s->decoder)) {
    /* The ranks of a pair can compute a selected row's logits only together,
     * within the step: the frontier has none, also in a checkpoint of it. */
    untrack_dirty_logits(s);
    memcpy(s->logits.data(), &kNoLogits, sizeof(kNoLogits));
    return;
  }
  s->logits_dirty = true;
  s->logits_row = row;
  ds41_engine* e = s->engine;
  for (uint32_t i = 0; i < e->n_dirty_logits; ++i)
    if (e->dirty_logits[i] == s)
      return;
  if (e->n_dirty_logits < DS41_DECODER_MAX_JOINT)
    e->dirty_logits[e->n_dirty_logits++] = s;
}

bool materialize_logits(const ds41_session* s) {
  if (!s || !s->logits_dirty)
    return !s || has_host_logits(s);
  const bool ok =
      ds41_decoder_copy_logits(s->decoder, s->logits_row, s->logits.data());
  untrack_dirty_logits(s);
  return ok;
}

/* Before overwriting the shared device logits buffer, download frontier
 * logits for any dirty session not in `replacing[0..n_replacing)`. Sessions
 * being replaced right now drop their stale dirty flag, or with
 * `keep_replacing` stay dirty until their evaluation is sure to run. */
bool flush_other_dirty_logits(ds41_engine* e, ds41_session* const* replacing,
                              uint32_t n_replacing,
                              bool keep_replacing = false) {
  if (!e || e->n_dirty_logits == 0)
    return true;
  bool ok = true;
  const uint32_t n = e->n_dirty_logits;
  e->n_dirty_logits = 0;
  for (uint32_t i = 0; i < n; ++i) {
    ds41_session* other = e->dirty_logits[i];
    if (!other || !other->logits_dirty)
      continue;
    bool in_batch = false;
    for (uint32_t j = 0; j < n_replacing; ++j)
      if (replacing[j] == other) {
        in_batch = true;
        break;
      }
    if (in_batch && keep_replacing) {
      e->dirty_logits[e->n_dirty_logits++] = other;
      continue;
    }
    other->logits_dirty = false;
    if (!in_batch)
      ok = ds41_decoder_copy_logits(other->decoder, other->logits_row,
                                    other->logits.data()) &&
           ok;
  }
  return ok;
}

/* Evaluates n tokens; the frontier logits are those of the last one. Prompt
 * tokens (prompt_end > 0) take the decoder's bounded replay; batches before
 * the replayed positions leave the frontier logits stale. When defer_logits
 * is set (single-token decode), logits stay on the device until read. */
bool eval(ds41_session* s, const int* tokens, uint32_t n, char* error,
          size_t capacity, uint32_t prompt_end = 0, int32_t* argmax = nullptr,
          bool defer_logits = false, const ds41_v41_draws* draws = nullptr) {
  s->argmax_ready = false;
  ds41_decoder_clear_lora_nonfinite(s->decoder);
  if ((int)(s->tokens.size() + n) >= s->context) {
    set_error(error, capacity, "context is full");
    return false;
  }
  if (!flush_other_dirty_logits(s->engine, &s, 1)) {
    set_error(error, capacity, "ROCm logits download failed");
    return false;
  }
  const uint32_t first = (uint32_t)s->tokens.size();
  const uint32_t kept =
      first + n - std::clamp(replay_from(prompt_end), first, first + n);
  if (s->before_write)
    s->before_write(s->write_data, first, first + n);
  const int rc =
      prompt_end ? ds41_decoder_eval_prompt(s->decoder, tokens, n, prompt_end,
                                            s->logits.data(), kept ? 1 : 0)
      : (argmax || defer_logits)
          ? ds41_decoder_eval_argmax(s->decoder, tokens, n,
                                     defer_logits ? nullptr : s->logits.data(),
                                     1, argmax, draws)
          : ds41_decoder_eval(s->decoder, tokens, n, s->logits.data(), 1,
                              nullptr, nullptr);
  if (rc != 0) {
    set_error(error, capacity,
              ds41_decoder_lora_nonfinite(s->decoder)
                  ? "adapted target produced nonfinite logits"
                  : "ROCm evaluation failed");
    s->valid = false;
    return false;
  }
  s->tokens.insert(s->tokens.end(), tokens, tokens + n);
  s->valid = true;
  if (defer_logits)
    track_dirty_logits(s, 0);
  /* Kept rows continue the frontier's decoder rows unless the replay starts
   * past them; a batch without kept rows leaves none. */
  if (kept == 0)
    s->decoder_from = first + n;
  else if (first + n - kept > first)
    s->decoder_from = first + n - kept;
  /* The drafter keeps the newest rows' main KV, from the replayed rows; a
   * batch without them leaves its ring empty at the frontier. */
  const uint32_t rows = std::min(kept, DS41_DSPARK_FEATURE_ROWS);
  if (s->dspark && kept == 0)
    ds41_dspark_state_reset(s->dspark, first + n);
  if (s->dspark && !ds41_dspark_inject(s->dspark, first + n - rows, rows)) {
    set_error(error, capacity, "DSpark feature injection failed");
    s->valid = false;
    return false;
  }
  return true;
}

}  // namespace

int ds41_session_create(ds41_session** out, ds41_engine* engine,
                        int context_size, bool use_dspark) {
  if (!out)
    return 1;
  *out = nullptr;
  if (!engine || context_size <= 1 ||
      (use_dspark && !ds41_engine_has_dspark(engine)))
    return 1;
  auto* s = new ds41_session();
  s->engine = engine;
  s->context = context_size;
  if (engine->tp)
    std::copy(std::begin(ds41_session::kPairMs),
              std::end(ds41_session::kPairMs), s->policy.verify_ms);
  s->decoder = ds41_decoder_create(engine, (uint32_t)context_size);
  s->tp_dspark = use_dspark && !engine->dspark && ds41_engine_tp_drafts(engine);
  if (s->decoder && use_dspark && !s->tp_dspark)
    s->dspark = ds41_dspark_state_create(engine, s->decoder);
  if (s->tp_dspark &&
      (hipMalloc(&s->tp_ring, ds41_dspark_ring_bytes()) != hipSuccess ||
       hipMemset(s->tp_ring, 0, ds41_dspark_ring_bytes()) != hipSuccess)) {
    (void)hipGetLastError();
    s->tp_dspark = false;
  }
  if (!s->decoder || (use_dspark && !s->dspark && !s->tp_dspark)) {
    ds41_decoder_destroy(s->decoder);
    delete s;
    return 1;
  }
  float* rows = nullptr;
  const uint64_t row = vocab(s);
  if (s->host.Allocate(&rows, (1 + ds41_session::kVerifyRows) * row *
                                  sizeof(float)) != hipSuccess) {
    (void)hipGetLastError();
    ds41_session_free(s);
    return 1;
  }
  s->logits = {rows, row};
  s->spec_logits = {rows + row, ds41_session::kVerifyRows * row};
  *out = s;
  return 0;
}

void ds41_session_free(ds41_session* s) {
  if (!s)
    return;
  untrack_dirty_logits(s);
  ds41_dspark_state_destroy(s->dspark);
  if (s->tp_ring)
    (void)hipFree(s->tp_ring);
  ds41_decoder_destroy(s->decoder);
  delete s;
}

bool ds41_session_dspark_enabled(const ds41_session* s) {
  return s && (s->dspark || s->tp_dspark);
}

void* ds41_session_dspark_ring(ds41_session* s, uint64_t* bytes) {
  *bytes = 0;
  if (s && s->tp_ring) {
    *bytes = ds41_dspark_ring_bytes();
    return s->tp_ring;
  }
  return s && s->dspark ? ds41_dspark_state_ring(s->dspark, bytes) : nullptr;
}

int ds41_session_dspark_range(const ds41_session* s, uint32_t* start,
                              uint32_t* end) {
  if (s && s->tp_ring) {
    *start = 0;
    *end = (uint32_t)s->tokens.size();
    return 0;
  }
  if (!s || !s->dspark)
    return 1;
  ds41_dspark_state_range(s->dspark, start, end);
  return 0;
}

int ds41_session_dspark_set_range(ds41_session* s, uint32_t start,
                                  uint32_t end) {
  if (s && s->tp_ring)
    return s->valid && start <= end && end == s->tokens.size() ? 0 : 1;
  return s && s->dspark && s->valid && end == s->tokens.size() &&
                 ds41_dspark_state_set_range(s->dspark, start, end)
             ? 0
             : 1;
}

int ds41_session_sync(ds41_session* s, const ds41_tokens* prompt,
                      int prompt_end, char* error, size_t capacity,
                      const ds41_image_span* images, size_t n_images,
                      const int* after, size_t n_after) {
  if (s)
    ds41_decoder_clear_lora_nonfinite(s->decoder);
  if (prompt && prompt_end == 0)
    prompt_end = prompt->len;
  if (!s || !prompt || !prompt->v || prompt->len <= 0 ||
      prompt->len >= s->context || prompt_end < prompt->len ||
      prompt_end >= s->context) {
    set_error(error, capacity, "prompt exceeds context");
    return 1;
  }
  const int n_vocab = (int)vocab(s);
  if (std::any_of(prompt->v, prompt->v + prompt->len,
                  [n_vocab](int t) { return t < 0 || t >= n_vocab; })) {
    set_error(error, capacity, "prompt contains an invalid token ID");
    return 1;
  }
  /* The prompt carries any token a speculative step left unevaluated. */
  s->next = -1;
  const size_t n = (size_t)prompt->len;
  /* 0 evaluates every decoder row (exact prefill). */
  const uint32_t replay_end =
      ds41_engine_exact_prefill(s->engine) ? 0 : (uint32_t)prompt_end;
  /* The replay reads the decoder rows from replay_from(prompt_end) on. */
  const bool extends =
      s->valid && s->tokens.size() <= n &&
      s->decoder_from <= replay_from(replay_end) &&
      std::equal(s->tokens.begin(), s->tokens.end(), prompt->v);
  if (!extends || s->tokens.size() == n) {
    if (extends)
      return 0; /* already at this prompt; its logits are current */
    if (ds41_decoder_reset(s->decoder) != 0) {
      set_error(error, capacity, "ROCm decoder reset failed");
      return 1;
    }
    s->tokens.clear();
    s->valid = false;
    untrack_dirty_logits(s);
    s->decoder_from = 0;
    s->next = -1;
    s->lookup.Clear();
    reset_think_close_cache(s);
    if (s->dspark)
      ds41_dspark_state_reset(s->dspark, 0);
  }
  /* A span may continue past this part of the prompt. */
  for (size_t i = 0; i < n_images; i++) {
    const ds41_image_span& image = images[i];
    const size_t first = std::min<size_t>(image.pos, n);
    const size_t end = std::min<size_t>((size_t)image.pos + image.rows, n);
    if (!image.data || image.rows == 0 ||
        !ds41_engine_has_image_bias(s->engine) ||
        !std::all_of(prompt->v + first, prompt->v + end,
                     [](int t) { return t == DS41_IMAGE_TOKEN; })) {
      set_error(error, capacity,
                "image span does not match the prompt's image positions");
      return 1;
    }
  }
  /* The spans apply to this prompt's evaluations only. */
  ds41_decoder_set_images(s->decoder, images, n_images);
  struct ClearImages {
    ds41_decoder* decoder;
    ~ClearImages() { ds41_decoder_set_images(decoder, nullptr, 0); }
  } clear_images{s->decoder};
  /* Each batch reads the next batch's Engram rows once its own are in; the
   * last one reads those of the tokens after the prompt. */
  if (!after || std::any_of(after, after + n_after,
                            [n_vocab](int t) { return t < 0 || t >= n_vocab; }))
    n_after = 0;
  struct ClearLookahead {
    ds41_decoder* decoder;
    ~ClearLookahead() { ds41_decoder_set_lookahead(decoder, nullptr, 0); }
  } clear_lookahead{s->decoder};
  const size_t batch = ds41_decoder_batch_capacity(s->decoder);
  const size_t start = s->tokens.size();
  for (size_t i = start; i < n;) {
    if (cancelled(s)) {
      set_error(error, capacity, "prefill cancelled");
      return DS41_SESSION_SYNC_INTERRUPTED;
    }
    /* Later batches' Engram rows are read during the batch before them. */
    const size_t width =
        i == start ? ds41_decoder_first_batch(s->decoder, prompt->v + i, n - i)
                   : batch;
    const size_t next =
        (size_t)ds41_prefill_pass_end(i, i + width, n, replay_end);
    const uint32_t count = (uint32_t)(next - i);
    const bool last = next == n;
    ds41_decoder_set_lookahead(
        s->decoder, last ? after : prompt->v + next,
        (uint32_t)std::min(batch, last ? n_after : n - next));
    if (!eval(s, prompt->v + i, count, error, capacity, replay_end))
      return 1;
    i += count;
  }
  return 0;
}

int ds41_session_argmax(const ds41_session* s) {
  if (!s || !s->valid)
    return -1;
  s->greedy = true;
  s->draw_temperature = 0.0f;
  if (s->argmax_ready && s->logits_dirty && s->drawn_temperature == 0.0f)
    return s->argmax_token;
  /* Resident logits stay there: only the token comes down. */
  int32_t token = -1;
  if (s->logits_dirty && ds41_decoder_argmax(s->decoder, s->logits_row, &token))
    return token;
  if (!materialize_logits(s))
    return -1;
  return ds41_sample_argmax(s->logits.data(), vocab(s));
}

int ds41_session_sample(const ds41_session* s, float temperature, int top_k,
                        float top_p, float min_p, uint64_t* rng_state) {
  if (s) {
    s->greedy = false;
    s->draw_temperature = 0.0f;
  }
  if (!s || !s->valid || !rng_state || !materialize_logits(s))
    return -1;
  return ds41_sample_top_p_min_p(s->logits.data(), vocab(s), temperature, top_k,
                                 top_p, min_p, rng_state);
}

int ds41_session_draw(ds41_session* s, float temperature, uint64_t key,
                      uint64_t next_key, int* token) {
  if (!s || !s->valid || !token || !(temperature > 0.0f))
    return 1;
  int32_t drawn = -1;
  if (s->argmax_ready && s->logits_dirty &&
      s->drawn_temperature == temperature && s->drawn_key == key) {
    drawn = s->argmax_token;
  } else {
    ds41_v41_draws draws{};
    draws.temperature[0] = temperature;
    draws.key[0] = key;
    /* Logits the host holds may no longer be the device's. */
    if (!(s->logits_dirty ? ds41_decoder_draw(s->decoder, s->logits_row,
                                              nullptr, draws, &drawn)
                          : ds41_decoder_draw(s->decoder, UINT32_MAX,
                                              s->logits.data(), draws, &drawn)))
      return 1;
  }
  if (drawn < 0 || drawn >= (int32_t)vocab(s))
    return 1;
  s->greedy = false;
  s->draw_temperature = temperature;
  s->draw_key = next_key;
  *token = drawn;
  return 0;
}

int ds41_session_eval(ds41_session* s, int token, char* error,
                      size_t capacity) {
  if (s)
    ds41_decoder_clear_lora_nonfinite(s->decoder);
  if (!s || token < 0 || token >= (int)vocab(s)) {
    set_error(error, capacity, "invalid token");
    return 1;
  }
  if (s->next >= 0) {
    set_error(error, capacity,
              "a speculative step's last token is not evaluated yet");
    return 1;
  }
  /* The logits stay on the device until read: a device draw
   * (ds41_session_draw) never downloads them. */
  /* An adapter's nonfinite rows fail at selection, as without the hint. On a
   * TP2 pair only rank 0 selects, from the logits. */
  const bool selects = (s->greedy || s->draw_temperature > 0.0f) &&
                       !ds41_decoder_lora(s->decoder) && !s->engine->tp;
  ds41_v41_draws draws{};
  draws.temperature[0] = s->draw_temperature;
  draws.key[0] = s->draw_key;
  if (!eval(s, &token, 1, error, capacity, 0,
            selects ? &s->argmax_token : nullptr, true,
            selects ? &draws : nullptr))
    return 1;
  s->argmax_ready = selects;
  s->drawn_temperature = draws.temperature[0];
  s->drawn_key = draws.key[0];
  return 0;
}

int ds41_sessions_eval_batch(const ds41_session_batch_item* items, size_t count,
                             char* error, size_t capacity) {
  for (size_t i = 0; i < count; i++) {
    if (ds41_session_eval(items[i].session, items[i].token, error, capacity) !=
        0)
      return 1;
  }
  return 0;
}

/* Acceptance depends on the request (content, sampling); cycle times do not. */
void ds41_session_begin_request(ds41_session* s) {
  if (!s)
    return;
  std::fill(std::begin(s->policy.accept), std::end(s->policy.accept),
            ds41_session::kAcceptPrior);
  s->policy.plain = 0;
  s->policy.probe = ds41_session::kProbeFirst;
  s->policy.tokens = ds41_session::kRequestLead;
  s->policy.recent = ds41_session::kRecentPrior;
  s->policy.time_ms = s->policy.verify_ms[0];
  s->policy.trial = 0;
  s->policy.trial_steps = ds41_session::kTrialFirst;
  s->lookup.BeginRequest();
  s->drew_by_key = false;
  reset_think_close_cache(s);
  s->next = -1;
}

namespace {

/* A cycle's time also moves the other widths' estimates by kPolicyShift of
 * its error: widths the policy rarely picks otherwise keep their prior. */
constexpr float kPolicyRate = 0.1f, kPolicyRelax = 0.02f, kPolicyShift = 0.05f;
/* Of a learned cycle in the request's rate. */
constexpr float kRequestRate = 0.03f;
/* Of a learned cycle in the tokens that choose the next blocks' rows. */
constexpr float kRecentRate = 0.7f;
/* The least a further row adds to a verification. */
constexpr float kRowMs = 4.0f;

/* The drafts per cycle that maximize the expected emitted tokens over the
 * cycle's time. */
uint32_t best_width(const ds41_session* s, uint32_t limit) {
  const auto& p = s->policy;
  uint32_t best_w = 0;
  float best = 1.0f / std::max(p.verify_ms[0], 1.0f), expected = 1.0f,
        reach = 1.0f;
  for (uint32_t w = 1; w <= limit; w++) {
    reach *= p.accept[w - 1];
    expected += reach;
    const float rate = expected / std::max(p.verify_ms[w] + p.draft_ms, 1.0f);
    if (rate > best) {
      best = rate;
      best_w = w;
    }
  }
  return best_w;
}

/* The drafts to verify of a block that has them, where accept[k] estimates
 * P(draft k + 1 is accepted | the drafts before it were): the most expected
 * tokens beyond those the request emits in the same time. */
uint32_t learned_width(const ds41_session* s, const float* accept,
                       uint32_t limit) {
  const auto& p = s->policy;
  const float rate = std::max(p.tokens / std::max(p.time_ms, 1.0f),
                              1.0f / std::max(p.verify_ms[0], 1.0f));
  uint32_t best_w = 0;
  float best = 0.0f, gain = 0.0f, reach = 1.0f;
  for (uint32_t w = 1; w <= limit; w++) {
    reach *= accept[w - 1];
    gain += reach - rate * (p.verify_ms[w] - p.verify_ms[w - 1]);
    if (gain > best) {
      best = gain;
      best_w = w;
    }
  }
  return best_w;
}

/* P(draft accepted | the drafts before it were) from the drafter's acceptance
 * head and the draft's lead over the runner-up, in logits (negative: unknown).
 * A logistic fit over 1,792 full-width cycles of eight kinds of text, greedy
 * and drawn by key, whose separate fits agree. */
float acceptance(float confidence, float margin) {
  if (margin < 0.0f)
    return confidence;
  const float p = std::clamp(confidence, 1e-3f, 1.0f - 1e-3f);
  const float z = 0.65f * std::log(p / (1.0f - p)) +
                  0.42f * std::min(margin, 10.0f) - 0.75f;
  return 1.0f / (1.0f + std::exp(-z));
}

/* The time a verification of w drafts took. A stall (a slow read of an expert,
 * or a pair's link) counts as half more than expected: in full it kept the
 * policy off for hundreds of cycles, as the widths it then avoids are not
 * measured again. */
void learn_time(ds41_session* s, uint32_t w, float time_ms) {
  auto& verify = s->policy.verify_ms;
  const float error =
      std::clamp(time_ms / std::max(verify[w], 1.0f), 0.5f, 1.5f) - 1.0f;
  for (uint32_t i = 0; i <= DS41_DSPARK_BLOCK; i++)
    verify[i] = std::max(
        1.0f,
        verify[i] * (1.0f + (i == w ? kPolicyRate : kPolicyShift) * error));
  /* More rows never take less time: without a bound from above, a plain step's
   * time measured on a colder cache kept drafts that verified nothing looking
   * profitable. */
  verify[0] = std::min(verify[0], std::max(verify[w] - w * kRowMs, 1.0f));
  for (uint32_t i = 1; i <= DS41_DSPARK_BLOCK; i++)
    verify[i] = std::max(verify[i], verify[i - 1] + kRowMs);
}

/* The rows of a learned cycle's block. Its first drafts are accepted almost as
 * often without the rows behind them (0.736 and 0.701 of three rows' against
 * 0.739 and 0.706 of five), whose experts take the drafter a sixth of its time;
 * the last rows only pay while blocks are accepted that far. One host's
 * verifications take so much longer that all rows pay. */
uint32_t block_rows(const ds41_session* s) {
  if (!s->engine->tp)
    return DS41_DSPARK_BLOCK;
  const float recent = s->policy.recent;
  return recent > 2.0f ? DS41_DSPARK_BLOCK : recent > 1.6f ? 4 : 3;
}

/* Whether a learned cycle drafts. */
bool learned_drafts(ds41_session* s) {
  auto& p = s->policy;
  if (p.trial == 0)
    return true;
  if (--p.trial == 0) {
    p.trial_steps = std::min(2 * p.trial_steps, ds41_session::kTrialMax);
    p.tokens = ds41_session::kTrialLead;
    p.time_ms = p.verify_ms[0];
    return true;
  }
  return false;
}

uint32_t draft_width(ds41_session* s, uint32_t limit) {
  auto& p = s->policy;
  uint32_t best_w = best_width(s, limit);
  if (best_w > 0) {
    p.probe = ds41_session::kProbeFirst;
  } else if (limit > 0 && ++p.plain >= p.probe) {
    best_w = 1;
    p.probe = std::min(2 * p.probe, ds41_session::kProbeMax);
  }
  if (best_w > 0)
    p.plain = 0;
  return best_w;
}

void ema(float& v, float x, float rate = kPolicyRate) {
  v += rate * (x - v);
}

/* The request's next token from target logits: the argmax (greedy) or a
 * draw by the request's sampler. */
int draw(const ds41_session* s, const ds41_dspark_sampler* sampler,
         const float* row, const int32_t* argmax = nullptr) {
  const int top = argmax ? *argmax : ds41_sample_argmax(row, vocab(s));
  if (!sampler || (sampler->try_accept_argmax && top >= 0 &&
                   sampler->try_accept_argmax(sampler->ctx, top)))
    return top;
  return sampler->sample(sampler->ctx, row, vocab(s));
}

/* Records a token drawn on the device from `row` in the request's sampler. */
void record(const ds41_dspark_sampler* sampler, const float* row,
            uint32_t n_vocab, int token) {
  if (sampler->adopt)
    sampler->adopt(sampler->ctx, row, n_vocab, token);
  else
    sampler->accept(sampler->ctx, token);
}

/* Before a host draw from row `row` of the last evaluation: when the
 * request's selection sums the whole row (top-p), the device computes that
 * sum and hands it to the sampler, which then skips its two passes over the
 * row. Without it the sampler computes them itself. */
void device_totals(ds41_session* s, const ds41_dspark_sampler* sampler,
                   uint32_t row) {
  if (!sampler || !sampler->totals_temperature || !sampler->totals)
    return;
  const float temperature = sampler->totals_temperature(sampler->ctx, vocab(s));
  double maximum = 0.0, sum = 0.0;
  if (temperature > 0.0f &&
      ds41_decoder_softmax_totals(s->decoder, row, temperature, &maximum, &sum))
    sampler->totals(sampler->ctx, maximum, sum);
}

/* Draws row `row` of the last evaluation on the device when the request's
 * selection is plain softmax sampling (ds41_v41_sample_row): q's exact p/q
 * acceptance or residual draw, or a plain draw without q (or for a point
 * mass). It consumes the uniforms the host sampler would and records the
 * token. False leaves the request unchanged for the host sampler. */
bool device_draw(ds41_session* s, const ds41_dspark_sampler* sampler,
                 uint32_t row, const ds41_v41_proposal* q, int* token,
                 int* argmax) {
  if (!sampler || !sampler->device_temperature)
    return false;
  const float temperature = sampler->device_temperature(sampler->ctx);
  if (!(temperature > 0.0f))
    return false;
  uint32_t mask_words = 0;
  const uint32_t* mask = sampler->device_mask
                             ? sampler->device_mask(sampler->ctx, &mask_words)
                             : nullptr;
  const uint64_t start = sampler->rng(sampler->ctx);
  const double u = sampler->uniform(sampler->ctx);
  const uint64_t one = sampler->rng(sampler->ctx);
  const double u2 = sampler->uniform(sampler->ctx);
  ds41_v41_sample_result r{};
  if (!ds41_decoder_sample(s->decoder, row, q, mask, mask_words, temperature, u,
                           u2, &r) ||
      r.degenerate || r.token < 0 || r.token >= (int)vocab(s)) {
    sampler->set_rng(sampler->ctx, start);
    return false;
  }
  if (r.uniforms == 1)
    sampler->set_rng(sampler->ctx, one);
  sampler->accept(sampler->ctx, r.token);
  *token = r.token;
  *argmax = r.argmax;
  return true;
}

/* One cycle. The anchor is the emitted token the session has not evaluated
 * yet (s->next), drawn here on a request's first cycle. The cycle verifies
 * the anchor with up to kVerifyRows - 1 proposals (prompt-lookup copies or
 * the drafter's block), keeps the accepted prefix and draws the token after
 * it from the last kept row: a rejected proposal's own draw, or the bonus
 * after a fully accepted block. It emits the accepted proposals and that
 * token, which stays unevaluated, so a step emits each token after one
 * evaluation as a plain decode does. Sampled draft proposals retain their q
 * for exact rejection/residual correction. Copies and greedy proposals use
 * the point-mass path, drawing each row from the request's target sampler.
 *
 * A cycle runs in three phases, so a batch evaluates every session's block
 * in one joint evaluation: prepare (anchor and proposals), the evaluation,
 * and finish (verification, commit and emission). */
struct Cycle {
  const ds41_session_dspark_batch_item* item = nullptr;
  bool stochastic = false;
  bool done = false;  // finished without an evaluation
  /* Proposals this cycle may verify (copies and greedy drafts); a batch's
   * sessions share one joint evaluation's rows. Their cycles' times are the
   * batch's, not their own. */
  uint32_t cap = ds41_session::kVerifyRows - 1;
  bool shared = false;
  int block[ds41_session::kVerifyRows] = {};
  uint32_t first = 0, copied = 0, tail = 0, m = 0;
  /* The rows the cycle may verify, as far as both ranks of a TP2 pair know
   * before the drafting one shares its block (share_tp_block). */
  uint32_t most = 0;
  size_t copy_start = 0;
  bool plain = false;        // the drafter's policy chose a plain step
  bool speculative = false;  // the block's rows wait on the device until commit
  bool logits_deferred = false;
  uint32_t row_downloaded = 0;  // bitmask of rows copied from device
  int32_t argmax[ds41_session::kVerifyRows] =
      {};  // each row's argmax, from the evaluation
  /* The request draws by key (ds41_v41_draws): argmax holds each row's draw,
   * which depends on the prefix and the seed alone, so its drafts take the
   * greedy path: any proposals, any width. draws has every row's key, and
   * temperature 0 for an argmax. select: the evaluation leaves the logits
   * out. */
  bool keyed = false, select = false;
  float temperature = 0.0f;
  ds41_v41_draws draws{};
  /* Drawing by key ended with the last selection or ends in this block: a
   * grammar or a reasoning budget took over. Blocks of keyed draws may end
   * anywhere, and later draws depend on what is proposed. So the first
   * selection of the sampler's own ends a cycle, in the middle of a block or as
   * a plain step, and proposals start at the token after it. */
  bool took_over = false;
  /* A drafter pass this cycle waits for (draft), its learned width policy,
   * whether a learned cycle drafted, and the drafter's outputs. */
  bool draft = false, learned = false, drafted = false;
  float top[DS41_DSPARK_BLOCK] = {}, margin[DS41_DSPARK_BLOCK] = {},
        confidence[DS41_DSPARK_BLOCK] = {};
  std::chrono::steady_clock::time_point t0, t1;
  /* The verification's outcome (finish), which a TP2 drafting rank sends
   * its peer for a sampled block. */
  uint32_t accepted = 0, positional = 0;
  int next = -1;
};

float ms(std::chrono::steady_clock::time_point a,
         std::chrono::steady_clock::time_point b) {
  return (float)std::chrono::duration<double, std::milli>(b - a).count();
}

int prepare(Cycle& c, char* error, size_t capacity) {
  const ds41_session_dspark_batch_item& item = *c.item;
  if (item.nonfinite)
    *item.nonfinite = false;
  ds41_session* s = item.session;
  if (s)
    ds41_decoder_clear_lora_nonfinite(s->decoder);
  const ds41_dspark_sampler* sampler = item.sampler;
  if (!s || !s->valid || !item.emitted || item.emitted_cap < 1 ||
      !item.n_emitted ||
      (sampler && (!sampler->sample || ((sampler->propose == nullptr) !=
                                        (sampler->verify == nullptr))))) {
    set_error(error, capacity, "invalid DSpark step request");
    return 1;
  }
  *item.n_emitted = 0;
  if ((int)s->tokens.size() + 1 >= s->context) {
    set_error(error, capacity, "context is full");
    return 1;
  }
  const uint32_t n_vocab = vocab(s);
  // Device-drawn proposals retain q for exact p/q verification. On a TP2
  // pair the drafting rank verifies such a block and its peer adopts the
  // outcome (finish); a request that draws by key needs neither, as both
  // ranks hold its logits and its keys.
  c.temperature = sampler && sampler->draw_temperature
                      ? sampler->draw_temperature(sampler->ctx)
                      : 0.0f;
  c.keyed = c.temperature > 0.0f;
  c.took_over = s->next >= 0 && s->drew_by_key && !c.keyed;
  c.select = c.keyed || !sampler || sampler->try_accept_argmax;
  c.stochastic = !c.keyed && sampler && sampler->verify && sampler->draws &&
                 sampler->retain;
  int* out = item.emitted;
  const auto emit = [&](int token) { out[(*item.n_emitted)++] = token; };
  c.done = true;
  if (s->next < 0) {
    if (!materialize_logits(s)) {
      set_error(error, capacity, "ROCm logits download failed");
      s->valid = false;
      return 1;
    }
    int anchor = -1;
    s->drew_by_key = c.keyed;
    if (c.keyed) {
      const uint64_t key = sampler->rng(sampler->ctx);
      if (ds41_session_draw(s, c.temperature, key, key, &anchor) == 0) {
        (void)sampler->uniform(sampler->ctx);
        record(sampler, s->logits.data(), n_vocab, anchor);
      }
    } else {
      anchor = draw(s, sampler, s->logits.data());
    }
    if (anchor < 0 || anchor >= (int)n_vocab) {
      set_error(error, capacity,
                "DSpark target logits contain no finite values");
      s->valid = false;
      return 1;
    }
    emit(anchor);
    if (item.stop_at_eos && ds41_token_is_stop(s->engine, anchor))
      return 0;
    s->next = anchor;
  }
  const int anchor = s->next;
  /* Room for the proposals and the token after them. */
  const uint32_t budget = (uint32_t)(item.emitted_cap - *item.n_emitted);
  if (budget == 0)
    return 0;
  c.done = false;
  c.first = (uint32_t)s->tokens.size();
  const uint32_t room =
      std::min((uint32_t)(s->context - (int)c.first - 2), budget - 1);
  c.t0 = std::chrono::steady_clock::now();
  c.block[0] = anchor;
  if (c.keyed) {
    const uint64_t start = sampler->rng(sampler->ctx);
    for (uint32_t i = 0; i < ds41_session::kVerifyRows; i++) {
      c.draws.temperature[i] = c.temperature;
      c.draws.key[i] = sampler->rng(sampler->ctx);
      (void)sampler->uniform(sampler->ctx);
    }
    sampler->set_rng(sampler->ctx, start);
  }
  /* Prompt lookup first: a copy costs no drafting. Sampled requests index
   * their starting prompt plus any closed `<think>...</think>` reasoning span
   * in the current request (strictly before `</think>`), keeping the live
   * answer excluded. Requests that draw by key copy as greedy ones do: what
   * they copy cannot change what they draw. */
  if (!c.took_over && s->lookup.Step(c.first)) {
    using Lookup = gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>;
    const bool sampled = sampler && !sampler->unmodified_argmax && !c.keyed;
    if (sampled) {
      const size_t source_end = sampled_lookup_source_end(s);
      const uint32_t request_start = s->lookup.Save().request_start;
      if (request_start != Lookup::kNoState && source_end > request_start) {
        s->lookup.Extend(std::span<const int>(s->tokens).first(source_end),
                         false);
      } else {
        s->lookup.Extend(s->tokens, true);
      }
    } else {
      s->lookup.Extend(s->tokens, false);
    }
    /* A copy displaces a drafter's block, so with one a fresh copy from the
     * current answer needs the longer match. Without one it displaces nothing:
     * short matches gain there, also when few of their tokens are right. */
    const Lookup::Own own{
        .start = s->dspark || s->tp_dspark ? sampled_lookup_source_end(s)
                                           : Lookup::kNoResume,
        .loops = !sampled,
    };
    size_t agreed = 0;
    const auto match =
        s->lookup.Find(s->tokens, std::span<const int>(&anchor, 1),
                       sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch,
                       false, &agreed, own);
    /* As sampled drafts, a sampled request's copies keep their own width: with
     * a batch's share a draft could take the place of part of a copy, and the
     * two consume draws differently. */
    const uint32_t cap = c.stochastic
                             ? std::min(ds41_session::kVerifyRows - 1, room)
                             : std::min(c.cap, room);
    if (match.length != 0) {
      c.copy_start = match.start;
      while (c.copied < std::min<size_t>(cap, agreed)) {
        /* A loop's copy goes round it; its last token is the anchor. */
        const size_t source =
            match.start +
            (match.period != 0 ? c.copied % match.period : c.copied);
        const int token =
            source < s->tokens.size() ? s->tokens[source] : anchor;
        c.block[1 + c.copied++] = token;
        if (ds41_token_is_stop(s->engine, token))
          break;
      }
    }
  }
  /* Without a copy, the drafter (if any) proposes the block: c.tail rows,
   * drafted with the batch's other cycles (finish_draft). */
  c.tail = c.copied;
  /* Sampled proposals keep their own width: the draws a block consumes
   * depend on it, and seeded outputs must not depend on the batch. */
  const uint32_t limit =
      std::min({(uint32_t)DS41_DSPARK_BLOCK, item.max_draft_tokens, room,
                c.stochastic ? UINT32_MAX : c.cap});
  const bool drafts = c.copied == 0 && !c.took_over;
  if (drafts && s->dspark) {
    c.learned = !c.stochastic && ds41_dspark_has_confidence(s->engine->dspark);
    c.tail = c.stochastic ? limit
             : c.learned  ? (learned_drafts(s) ? limit : 0)
                          : draft_width(s, limit);
    c.plain = c.tail == 0;
    if (c.tail != 0 && ds41_dspark_state_end(s->dspark) != c.first)
      c.tail = 0;
    c.draft = c.tail != 0;
  }
  c.m = c.tail + 1;
  c.most =
      drafts && s->engine->tp && (s->dspark || s->tp_dspark) ? limit + 1 : c.m;
  if (!c.draft)
    c.t1 = std::chrono::steady_clock::now();
  return 0;
}

/* The drafter's request for a cycle that drafts, `alone` in its pass or with
 * others. */
ds41_dspark_draft_request draft_request(Cycle& c, bool alone) {
  ds41_dspark_draft_request r;
  r.state = c.item->session->dspark;
  r.anchor = c.block[0];
  r.drafts = c.block + 1;
  r.count = c.tail;
  r.verifier = c.item->session->decoder;
  if (c.learned && alone) {
    r.rows = block_rows(c.item->session);
    r.count = c.tail = std::min(c.tail, r.rows);
  }
  r.sampler = c.stochastic ? c.item->sampler : nullptr;
  r.draws = c.stochastic ? nullptr : &c.draws;
  r.top = c.top;
  r.margin = c.margin;
  r.confidence = c.learned ? c.confidence : nullptr;
  return r;
}

/* After a learned cycle that drafted: the request's rate, with the time such a
 * cycle takes, whatever stalled this one or shared it. */
void learned_outcome(ds41_session* s, const Cycle& c, uint32_t emitted) {
  auto& p = s->policy;
  ema(p.tokens, (float)emitted, kRequestRate);
  ema(p.recent, (float)emitted, kRecentRate);
  ema(p.time_ms, p.draft_ms + p.verify_ms[c.tail], kRequestRate);
  const float plain_tokens = p.time_ms / std::max(p.verify_ms[0], 1.0f);
  if (p.tokens < plain_tokens)
    p.trial = p.trial_steps;
  else if (p.tokens > ds41_session::kRequestLead * plain_tokens)
    p.trial_steps = ds41_session::kTrialFirst;
}

/* After the drafter pass: the cycle's width from its drafts. */
void finish_draft(Cycle& c, bool drafted) {
  ds41_session* s = c.item->session;
  if (!drafted)
    c.tail = 0;
  c.t1 = std::chrono::steady_clock::now();
  if (c.learned && drafted) {
    auto& p = s->policy;
    if (!c.shared)
      ema(p.draft_ms, ms(c.t0, c.t1));
    c.drafted = true;
    float accept[DS41_DSPARK_BLOCK] = {};
    for (uint32_t i = 0; i < c.tail; i++)
      accept[i] = acceptance(c.confidence[i], c.margin[i]);
    c.tail = learned_width(s, accept, c.tail);
  } else if (c.learned) {
    c.tail = 0;
  } else if (c.stochastic) {
    uint32_t confident = 0;
    while (confident < c.tail &&
           c.top[confident] >= ds41_session::kConfidentDraft)
      ++confident;
    c.tail = confident;
  }
  c.m = c.tail + 1;
}

static_assert(DS41_TP_BLOCK_DRAFTS == DS41_DSPARK_BLOCK);

/* The rank's TransferBulk between collectives, host buffers. */
auto tp_transfer(ds41_tp* tp) {
  return [tp](const void* send, size_t send_bytes, void* receive,
              size_t receive_bytes, std::string* error) {
    return tp->communicator->TransferBulk(send, send_bytes, false, receive,
                                          receive_bytes, false, nullptr, error);
  };
}

/* A TP2 cycle without a prompt copy: the drafting rank's block (its draft
 * width, possibly none, and drafts) replaces the other rank's plain step, so
 * both verify the same rows (ds41_tp_block). The ranks agree on everything
 * before the draft: the anchor, the copy and the room come from the state
 * both hold. */
bool share_tp_block(Cycle& c, char* error, size_t capacity) {
  ds41_session* s = c.item->session;
  ds41_tp* tp = s->engine->tp;
  if (!tp || c.done || c.copied != 0 || (!s->dspark && !s->tp_dspark))
    return true;
  const ds41_dspark_sampler* sampler = c.item->sampler;
  ds41_tp_block own, peer;
  own.tail = (int32_t)c.tail;
  for (uint32_t i = 0; i < c.tail && i < DS41_DSPARK_BLOCK; i++)
    own.drafts[i] = c.block[1 + i];
  if (c.stochastic)
    own.rng = sampler->rng(sampler->ctx);
  std::string transfer_error;
  if (!ds41_tp_share_block(tp_transfer(tp), c.stochastic, own, &peer,
                           &transfer_error)) {
    set_error(error, capacity,
              ("DSpark TP block transfer failed: " + transfer_error).c_str());
    s->valid = false;
    return false;
  }
  if (s->dspark)
    return true;
  /* Sampled blocks keep their own width (prepare). */
  const uint32_t tail = (uint32_t)peer.tail;
  if (tail > DS41_DSPARK_BLOCK || (!c.stochastic && tail > c.cap) ||
      (int)(c.first + tail + 2) > s->context) {
    set_error(error, capacity, "DSpark TP block is out of range");
    s->valid = false;
    return false;
  }
  c.tail = tail;
  for (uint32_t i = 0; i < tail; i++)
    c.block[1 + i] = peer.drafts[i];
  c.m = tail + 1;
  if (c.stochastic)
    sampler->set_rng(sampler->ctx, peer.rng);
  return true;
}

/* Evaluates one cycle's block on its own. */
int evaluate(Cycle& c, char* error, size_t capacity) {
  ds41_session* s = c.item->session;
  ds41_decoder_clear_lora_nonfinite(s->decoder);
  if (c.m == 1) {
    if (!eval(s, c.block, 1, error, capacity, 0, c.argmax, true,
              c.select ? &c.draws : nullptr))
      return 1;
    c.logits_deferred = true;
    return 0;
  }
  if (!flush_other_dirty_logits(s->engine, &s, 1)) {
    set_error(error, capacity, "ROCm logits download failed");
    return 1;
  }
  if (s->before_write)
    s->before_write(s->write_data, c.first, c.first + c.m);
  if (ds41_decoder_eval_speculative(s->decoder, c.block, c.m, nullptr, c.argmax,
                                    c.select ? &c.draws : nullptr) != 0) {
    set_error(error, capacity,
              ds41_decoder_lora_nonfinite(s->decoder)
                  ? "adapted target produced nonfinite logits"
                  : "DSpark verification failed");
    s->valid = false;
    return 1;
  }
  c.speculative = true;
  c.logits_deferred = true;
  return 0;
}

/* Evaluates the blocks of cycles[0 .. count) in one joint evaluation; 2 for
 * batches it does not take, which evaluate on their own. */
int evaluate_joint(Cycle* const* cycles, uint32_t count, char* error,
                   size_t capacity) {
  if (count == 0)
    return 2;
  ds41_decoder* decoders[DS41_DECODER_MAX_JOINT];
  ds41_session* sessions[DS41_DECODER_MAX_JOINT];
  const int* tokens[DS41_DECODER_MAX_JOINT];
  uint32_t ns[DS41_DECODER_MAX_JOINT];
  int32_t* argmax[DS41_DECODER_MAX_JOINT];
  const ds41_v41_draws* draws[DS41_DECODER_MAX_JOINT];
  for (uint32_t i = 0; i < count; i++) {
    ds41_session* s = cycles[i]->item->session;
    if ((int)(s->tokens.size() + cycles[i]->m) >= s->context)
      return 2;
    sessions[i] = s;
    decoders[i] = s->decoder;
    tokens[i] = cycles[i]->block;
    ns[i] = cycles[i]->m;
    argmax[i] = cycles[i]->argmax;
    draws[i] = cycles[i]->select ? &cycles[i]->draws : nullptr;
  }
  /* The batch's own deferred logits stay dirty until the joint evaluation
   * runs: if it falls back to separate evaluations, each one downloads the
   * others' first. */
  if (!flush_other_dirty_logits(sessions[0]->engine, sessions, count, true)) {
    set_error(error, capacity, "ROCm logits download failed");
    return 1;
  }
  for (uint32_t i = 0; i < count; i++) {
    const Cycle& c = *cycles[i];
    ds41_session* s = c.item->session;
    if (s->before_write)
      s->before_write(s->write_data, c.first, c.first + c.m);
  }
  const int rc = ds41_decoder_eval_joint(decoders, tokens, ns, count, nullptr,
                                         argmax, draws);
  if (rc == 1) {
    set_error(error, capacity, "DSpark verification failed");
    for (uint32_t i = 0; i < count; i++) {
      untrack_dirty_logits(sessions[i]);
      sessions[i]->valid = false;
    }
    return 1;
  }
  if (rc == 3) {
    /* The evaluation overwrote the deferred logits; each session's own
     * evaluation replaces them. */
    for (uint32_t i = 0; i < count; i++)
      untrack_dirty_logits(sessions[i]);
    return 2;
  }
  for (uint32_t i = 0; i < count && rc == 0; i++) {
    untrack_dirty_logits(sessions[i]);
    cycles[i]->speculative = true;
    cycles[i]->logits_deferred = true;
  }
  return rc;
}

/* A sampled block on a TP2 pair: the drafting rank verifies it and its
 * peer adopts the outcome (ds41_tp_outcome). */
bool tp_sampled_block(const Cycle& c) {
  const ds41_session* s = c.item->session;
  return s->engine->tp && c.stochastic && c.copied == 0 && c.m > 1 &&
         (s->dspark || s->tp_dspark);
}

bool send_tp_outcome(const Cycle& c, int32_t status, const char* message) {
  const ds41_dspark_sampler* sampler = c.item->sampler;
  ds41_tp_outcome o;
  o.status = status;
  if (status == ds41_tp_outcome::kOk) {
    o.accepted = (int32_t)c.accepted;
    o.next = c.next;
    o.positional = (int32_t)c.positional;
    o.rng = sampler->rng(sampler->ctx);
  }
  std::string transfer_error;
  return ds41_tp_send_outcome(tp_transfer(c.item->session->engine->tp), o,
                              message, &transfer_error);
}

/* The drafting rank's outcome for this cycle's sampled block, on its peer:
 * false (error set) for a failed transfer, an invalid outcome or the
 * drafting rank's failure; a constraint's failure throws as the drafting
 * rank's sampler did. */
bool receive_tp_outcome(const Cycle& c, ds41_tp_outcome* o, char* error,
                        size_t capacity) {
  ds41_session* s = c.item->session;
  const ds41_dspark_sampler* sampler = c.item->sampler;
  std::string message, transfer_error;
  if (!ds41_tp_receive_outcome(tp_transfer(s->engine->tp), c.m, vocab(s), o,
                               &message, &transfer_error)) {
    set_error(error, capacity,
              ("DSpark TP outcome transfer failed: " + transfer_error).c_str());
    s->valid = false;
    return false;
  }
  if (o->status == ds41_tp_outcome::kConstraint && sampler->raise)
    sampler->raise(sampler->ctx, message.c_str());
  if (o->status != ds41_tp_outcome::kOk) {
    set_error(error, capacity,
              ("DSpark verification failed on the drafting rank" +
               (message.empty() ? std::string() : ": " + message))
                  .c_str());
    s->valid = false;
    return false;
  }
  return true;
}

int finish_cycle(Cycle& c, char* error, size_t capacity,
                 ds41_dspark_inject_item* defer_inject) {
  const ds41_session_dspark_batch_item& item = *c.item;
  ds41_session* s = item.session;
  const ds41_dspark_sampler* sampler = item.sampler;
  const uint32_t n_vocab = vocab(s);
  const bool trace = getenv("GUFO_DEEPSEEK41_DSPARK_TRACE") != nullptr;
  int* out = item.emitted;
  const auto emit = [&](int token) { out[(*item.n_emitted)++] = token; };
  const auto ends = [&](int token) {
    return item.stop_at_eos && ds41_token_is_stop(s->engine, token);
  };
  const int* block = c.block;
  const uint32_t m = c.m;
  const auto row_host = [&](uint32_t idx) -> const float* {
    float* dst = c.speculative ? s->spec_logits.data() + (uint64_t)idx * n_vocab
                               : s->logits.data();
    if (c.logits_deferred && !(c.row_downloaded & (1u << idx))) {
      if (!ds41_decoder_copy_logits(s->decoder, idx, dst))
        return nullptr;
      c.row_downloaded |= 1u << idx;
    }
    return dst;
  };
  /* Row i - 1 verifies block[i]; the first mismatch ends the accepted prefix
   * and its draw is the next token. */
  const int stop = item.stop_at_eos ? ds41_token_eos(s->engine) : -1;
  uint32_t accepted = 1;
  uint32_t positional = 0;
  int next = -1;
  const ds41_v41_proposal* proposals =
      c.stochastic && c.copied == 0 && s->dspark
          ? ds41_dspark_proposals(s->dspark)
          : nullptr;
  /* Without the drafter, a TP2 rank adopts the drafting rank's draws of a
   * sampled block, recording each token from the row it was drawn from. */
  const bool adopted = tp_sampled_block(c) && !s->dspark;
  if (adopted) {
    ds41_tp_outcome o;
    if (!receive_tp_outcome(c, &o, error, capacity))
      return 1;
    accepted = (uint32_t)o.accepted;
    next = o.next;
    positional = (uint32_t)o.positional;
    for (uint32_t i = 1; i <= accepted; i++) {
      const int token = i < accepted ? block[i] : next;
      if (sampler->adopt) {
        const float* row = row_host(i - 1);
        if (!row) {
          set_error(error, capacity, "ROCm logits download failed");
          s->valid = false;
          return 1;
        }
        sampler->adopt(sampler->ctx, row, n_vocab, token);
      } else {
        sampler->accept(sampler->ctx, token);
      }
    }
    sampler->set_rng(sampler->ctx, o.rng);
  }
  /* Row i's selection of a request that draws by key. A row its sampler no
   * longer draws from whole (a grammar took over) is the host sampler's;
   * false for a failed download. */
  const auto keyed_draw = [&](uint32_t i, int* token) {
    const bool drawn = c.argmax[i] >= 0 &&
                       sampler->draw_temperature(sampler->ctx) == c.temperature;
    const float* row = drawn && !sampler->adopt ? nullptr : row_host(i);
    if (!row && !(drawn && !sampler->adopt))
      return false;
    if (drawn) {
      *token = c.argmax[i];
      (void)sampler->uniform(sampler->ctx);
      record(sampler, row, n_vocab, *token);
    } else {
      *token = sampler->sample(sampler->ctx, row, n_vocab);
      c.took_over = true;
    }
    return true;
  };
  for (uint32_t i = 1; i < m && !adopted; i++) {
    const int32_t top = c.argmax[i - 1];
    if (next >= 0) {
      positional += top == block[i];
      continue;
    }
    int drawn = -1, argmax = -1;
    if (c.keyed) {
      if (!keyed_draw(i - 1, &drawn)) {
        set_error(error, capacity, "ROCm logits download failed");
        s->valid = false;
        return 1;
      }
      argmax = drawn;
    } else if (!device_draw(s, sampler, i - 1,
                            proposals ? proposals + (i - 1) : nullptr, &drawn,
                            &argmax)) {
      argmax = top;
      if (!(c.stochastic && c.copied == 0) &&
          (!sampler || (sampler->try_accept_argmax && top >= 0 &&
                        sampler->try_accept_argmax(sampler->ctx, top)))) {
        drawn = top;
      } else {
        device_totals(s, sampler, i - 1);
        const float* row = row_host(i - 1);
        if (!row) {
          set_error(error, capacity, "ROCm logits download failed");
          s->valid = false;
          return 1;
        }
        drawn =
            c.stochastic && c.copied == 0
                ? sampler->verify(sampler->ctx, i - 1, row, n_vocab, block[i])
                : sampler->sample(sampler->ctx, row, n_vocab);
      }
    }
    positional += argmax == block[i];
    if (drawn != block[i] || ends(drawn) || block[i] == stop || c.took_over)
      next = drawn;
    else
      accepted++;
  }
  if (c.speculative) {
    if (ds41_decoder_commit(s->decoder, accepted) != 0) {
      set_error(error, capacity, "DSpark commit failed");
      s->valid = false;
      return 1;
    }
    s->tokens.insert(s->tokens.end(), block, block + accepted);
    s->valid = true;
    if (!c.logits_deferred || (c.row_downloaded & (1u << (accepted - 1)))) {
      memcpy(s->logits.data(),
             s->spec_logits.data() + (uint64_t)(accepted - 1) * n_vocab,
             n_vocab * sizeof(float));
      untrack_dirty_logits(s);
    } else {
      track_dirty_logits(s, accepted - 1);
    }
    if (s->dspark) {
      if (defer_inject) {
        *defer_inject = {s->dspark, c.first, accepted};
      } else if (!ds41_dspark_inject(s->dspark, c.first, accepted)) {
        set_error(error, capacity, "DSpark feature injection failed");
        s->valid = false;
        return 1;
      }
    }
  }
  /* The token after a fully accepted block (or a plain step): the last row. */
  int bonus_argmax = -1;
  if (next < 0 && c.keyed) {
    if (!keyed_draw(m - 1, &next)) {
      set_error(error, capacity, "ROCm logits download failed");
      s->valid = false;
      return 1;
    }
  } else if (next < 0 &&
             (c.took_over ||
              !device_draw(s, sampler, m - 1, nullptr, &next, &bonus_argmax))) {
    const int32_t top = c.argmax[m - 1];
    if (!sampler || (sampler->try_accept_argmax && top >= 0 &&
                     sampler->try_accept_argmax(sampler->ctx, top))) {
      next = top;
    } else {
      device_totals(s, sampler, m - 1);
      const float* row = row_host(m - 1);
      if (!row) {
        set_error(error, capacity, "ROCm logits download failed");
        s->valid = false;
        return 1;
      }
      if (c.speculative)
        memcpy(s->logits.data(), row, n_vocab * sizeof(float));
      untrack_dirty_logits(s);
      next = sampler->sample(sampler->ctx, row, n_vocab);
    }
  }
  if (next < 0 || next >= (int)n_vocab) {
    set_error(error, capacity, "DSpark target logits contain no finite values");
    s->valid = false;
    return 1;
  }
  c.accepted = accepted;
  c.next = next;
  c.positional = positional;
  for (uint32_t i = 1; i < accepted; i++)
    emit(block[i]);
  emit(next);
  s->next = ends(next) ? -1 : next;
  s->drew_by_key = c.keyed && !c.took_over;
  if (c.took_over)
    s->lookup.ForgetCopy();
  const auto t2 = std::chrono::steady_clock::now();
  auto& p = s->policy;
  if (c.drafted)
    learned_outcome(s, c, accepted);
  if (trace && c.learned)
    fprintf(stderr,
            "ds41: learned pos=%u drafted=%d width=%u emitted=%u "
            "conf=%.3f,%.3f,%.3f,%.3f,%.3f draft=%.1fms "
            "verify=%.1fms rate=%.1f draft_ms=%.1f plain_ms=%.1f\n",
            c.first, c.drafted, c.tail, accepted, c.confidence[0],
            c.confidence[1], c.confidence[2], c.confidence[3], c.confidence[4],
            c.drafted ? ms(c.t0, c.t1) : 0.0f, ms(c.drafted ? c.t1 : c.t0, t2),
            1000.0f * p.tokens / p.time_ms, p.draft_ms, p.verify_ms[0]);
  if (m == 1) {
    /* A plain step's time; after a discarded draft, the part after it. */
    if (!c.shared && (c.plain || c.learned))
      learn_time(s, 0, ms(c.plain ? c.t0 : c.t1, t2));
    return 0;
  }
  auto& st = s->stats;
  st.drafted += m;
  st.accepted += accepted;
  st.anchors++;
  st.full_blocks += accepted == m;
  st.steps++;
  if (c.copied != 0) {
    if (!c.took_over)
      s->lookup.Observe(c.copy_start, c.copied, accepted - 1);
    st.lookup_cycles++;
    st.lookup_copied += c.copied;
    st.lookup_accepted += accepted - 1;
    if (trace)
      fprintf(stderr,
              "ds41: lookup pos=%u copied=%u accepted=%u verify=%.1fms\n",
              c.first, c.copied, accepted - 1, ms(c.t1, t2));
    return 0;
  }
  st.support_drafted += c.tail;
  st.support_accepted += accepted - 1;
  st.positional += positional;
  /* Drafts after the first rejection say nothing about their acceptance. */
  for (uint32_t k = 0; k < std::min(accepted, c.tail); k++)
    ema(p.accept[k], k + 1 < accepted ? 1.0f : 0.0f);
  for (uint32_t k = c.tail; k < DS41_DSPARK_BLOCK; k++)
    ema(p.accept[k], ds41_session::kAcceptPrior, kPolicyRelax);
  if (!c.shared)
    learn_time(s, c.tail, ms(c.t1, t2));
  if (trace)
    fprintf(stderr,
            "ds41: DSpark pos=%u drafted=%u accepted=%u draft=%.1fms "
            "verify=%.1fms\n",
            c.first, c.tail, accepted - 1, ms(c.t0, c.t1), ms(c.t1, t2));
  return 0;
}

/* Finishes a cycle; a TP2 drafting rank then sends its peer the outcome of a
 * sampled block, or its failure. */
int finish(Cycle& c, char* error, size_t capacity,
           ds41_dspark_inject_item* defer_inject = nullptr) {
  if (!tp_sampled_block(c) || !c.item->session->dspark)
    return finish_cycle(c, error, capacity, defer_inject);
  const ds41_dspark_sampler* sampler = c.item->sampler;
  int rc = 1;
  try {
    rc = finish_cycle(c, error, capacity, defer_inject);
  } catch (const std::exception& failure) {
    const int kind = sampler->failure ? sampler->failure(sampler->ctx) : 1;
    (void)send_tp_outcome(
        c, kind == 2 ? ds41_tp_outcome::kConstraint : ds41_tp_outcome::kFailed,
        failure.what());
    throw;
  } catch (...) {
    (void)send_tp_outcome(c, ds41_tp_outcome::kFailed, nullptr);
    throw;
  }
  if (!send_tp_outcome(
          c, rc == 0 ? ds41_tp_outcome::kOk : ds41_tp_outcome::kFailed,
          rc == 0 ? nullptr : error)) {
    if (rc == 0) {
      set_error(error, capacity, "DSpark TP outcome transfer failed");
      c.item->session->valid = false;
    }
    return 1;
  }
  return rc;
}

}  // namespace

/* Sessions' blocks evaluate jointly, in groups of up to DS41_DECODER_MAX_JOINT
 * rows: each weight is read once per group instead of once per session. The
 * sessions share one group's rows: each keeps room for the anchors and even
 * shares of the sessions after it and takes the rest, so a session gets at
 * least its even share and the rows earlier ones left. A batch of more than
 * DS41_DECODER_MAX_JOINT / 2 sessions verifies anchors only. Sampled drafts
 * and copies are not capped and may need further groups. */
int ds41_sessions_dspark_step_batch(const ds41_session_dspark_batch_item* items,
                                    size_t count, char* error,
                                    size_t capacity) {
  std::vector<Cycle> cycles(count);
  constexpr uint32_t kRows = DS41_DECODER_MAX_JOINT;
  const uint32_t share =
      count > 1 ? std::max<uint32_t>(1, kRows / (uint32_t)count) : 0;
  uint32_t taken = 0;
  for (size_t i = 0; i < count; i++) {
    Cycle& c = cycles[i];
    c.item = &items[i];
    if (count > 1) {
      const uint32_t reserved = (uint32_t)(count - i - 1) * share;
      c.cap =
          std::min(c.cap, kRows - 1 - std::min(kRows - 1, taken + reserved));
      c.shared = true;
    }
    if (prepare(c, error, capacity) != 0)
      return 1;
    if (!c.done)
      taken += c.most;
  }
  /* One drafter pass for the drafting cycles (their full widths count
   * against the later cycles' shares above). */
  std::vector<Cycle*> drafting;
  for (Cycle& c : cycles)
    if (!c.done && c.draft)
      drafting.push_back(&c);
  /* More than 16 drafter rows run in FP16, which rounds the proposals' masses
   * differently than a session's own pass. A sampled block is accepted against
   * those masses, so with one in the batch a pass keeps to the exact kernels:
   * seeded outputs must not depend on the batch. */
  constexpr uint32_t kExactJobs =
      std::min(DS41_V41_EXPERT_PLAN_COLS, DS41_V41_GEMV_MAX_TOKENS) /
      DS41_DSPARK_BLOCK;
  static_assert(kExactJobs >= 1 && kExactJobs <= DS41_DSPARK_MAX_BATCH);
  const uint32_t most =
      std::any_of(drafting.begin(), drafting.end(),
                  [](const Cycle* c) { return c->stochastic; })
          ? kExactJobs
          : DS41_DSPARK_MAX_BATCH;
  for (size_t i = 0; i < drafting.size(); i += most) {
    const uint32_t n = (uint32_t)std::min<size_t>(most, drafting.size() - i);
    ds41_dspark_draft_request requests[DS41_DSPARK_MAX_BATCH];
    for (uint32_t j = 0; j < n; j++)
      requests[j] = draft_request(*drafting[i + j], n == 1);
    /* A failed pass leaves its cycles plain, as a failed draft did. */
    const bool ok = ds41_dspark_draft_batch(requests, n);
    for (uint32_t j = 0; j < n; j++)
      finish_draft(*drafting[i + j], ok && requests[j].drafted);
  }
  for (Cycle& c : cycles)
    if (!share_tp_block(c, error, capacity))
      return 1;
  Cycle* group[DS41_DECODER_MAX_JOINT];
  uint32_t grouped = 0, rows = 0;
  const auto flush = [&]() {
    if (grouped == 0)
      return true;
    int rc = grouped > 1 ? evaluate_joint(group, grouped, error, capacity) : 2;
    if (rc == 1) {
      grouped = rows = 0;
      return false;
    }
    if (rc == 0) {
      ds41_dspark_inject_item injects[DS41_DECODER_MAX_JOINT];
      uint32_t n_inject = 0;
      for (uint32_t i = 0; i < grouped; i++) {
        ds41_dspark_inject_item item{};
        if (finish(*group[i], error, capacity, &item) != 0) {
          grouped = rows = 0;
          return false;
        }
        if (item.state && item.rows > 0)
          injects[n_inject++] = item;
      }
      if (n_inject > 0 && !ds41_dspark_inject_batch(injects, n_inject)) {
        set_error(error, capacity, "DSpark batched feature injection failed");
        grouped = rows = 0;
        return false;
      }
    } else {
      for (uint32_t i = 0; i < grouped; i++) {
        const ds41_session_dspark_batch_item& item = *group[i]->item;
        const bool evaluated = evaluate(*group[i], error, capacity) == 0;
        if (!evaluated && item.nonfinite &&
            ds41_decoder_lora_nonfinite(item.session->decoder)) {
          *item.nonfinite = true;
          *item.n_emitted = 0;
          continue;
        }
        if (!evaluated || finish(*group[i], error, capacity) != 0) {
          grouped = rows = 0;
          return false;
        }
      }
    }
    grouped = rows = 0;
    return true;
  };
  for (Cycle& c : cycles) {
    if (c.done)
      continue;
    if (rows + c.m > DS41_DECODER_MAX_JOINT && !flush())
      return 1;
    group[grouped++] = &c;
    rows += c.m;
  }
  if (!flush())
    return 1;
  return 0;
}

int ds41_session_flush(ds41_session* s, char* error, size_t capacity) {
  if (s)
    ds41_decoder_clear_lora_nonfinite(s->decoder);
  if (!s || !s->valid) {
    set_error(error, capacity, "no evaluated state to continue");
    return 1;
  }
  if (s->next < 0)
    return 0;
  const int token = s->next;
  s->next = -1;
  return eval(s, &token, 1, error, capacity) ? 0 : 1;
}

void ds41_session_dspark_stats(const ds41_session* s, uint64_t* drafted,
                               uint64_t* accepted, uint64_t* support_drafted,
                               uint64_t* support_accepted,
                               uint64_t* positional_accepted, uint64_t* anchors,
                               uint64_t* full_blocks, uint64_t* steps,
                               uint64_t* skipped, uint32_t* context_tokens) {
  const auto set = [](uint64_t* v, uint64_t x) {
    if (v)
      *v = x;
  };
  set(drafted, s ? s->stats.drafted : 0);
  set(accepted, s ? s->stats.accepted : 0);
  set(support_drafted, s ? s->stats.support_drafted : 0);
  set(support_accepted, s ? s->stats.support_accepted : 0);
  set(positional_accepted, s ? s->stats.positional : 0);
  set(anchors, s ? s->stats.anchors : 0);
  set(full_blocks, s ? s->stats.full_blocks : 0);
  set(steps, s ? s->stats.steps : 0);
  set(skipped, 0);
  if (context_tokens)
    *context_tokens = !s          ? 0
                      : s->dspark ? ds41_dspark_state_end(s->dspark)
                                  : (uint32_t)s->tokens.size();
}

int ds41_session_copy_logits(const ds41_session* s, float* out, int capacity) {
  if (!s || !s->valid || !out || capacity < (int)vocab(s) ||
      !materialize_logits(s))
    return 0;
  memcpy(out, s->logits.data(), s->logits.size() * sizeof(float));
  return (int)vocab(s);
}

int ds41_session_save_snapshot(const ds41_session* s,
                               ds41_session_snapshot* snapshot, char* error,
                               size_t capacity) {
  if (!s || !snapshot || !s->valid) {
    set_error(error, capacity, "no evaluated state to save");
    return 1;
  }
  if (!materialize_logits(s)) {
    set_error(error, capacity, "ROCm logits download failed");
    return 1;
  }
  std::vector<uint8_t> payload;
  const auto lookup = s->lookup.Save();
  const uint64_t header[5] = {
      kPayloadMagic, (uint64_t)s->tokens.size(), (uint64_t)s->logits.size(),
      (uint64_t)lookup.resume << 32 | lookup.request_start, s->decoder_from};
  auto append = [&](const void* p, size_t bytes) {
    payload.insert(payload.end(), (const uint8_t*)p, (const uint8_t*)p + bytes);
  };
  append(header, sizeof(header));
  append(s->tokens.data(), s->tokens.size() * sizeof(int));
  append(s->logits.data(), s->logits.size() * sizeof(float));
  if (ds41_decoder_save(s->decoder, &payload) != 0 ||
      (s->dspark && !ds41_dspark_state_save(s->dspark, &payload))) {
    set_error(error, capacity, "ROCm state copy failed");
    return 1;
  }
  snapshot->ptr = (uint8_t*)malloc(payload.size());
  if (!snapshot->ptr) {
    set_error(error, capacity, "out of memory");
    return 1;
  }
  memcpy(snapshot->ptr, payload.data(), payload.size());
  snapshot->len = snapshot->cap = payload.size();
  return 0;
}

int ds41_session_load_snapshot(ds41_session* s,
                               const ds41_session_snapshot* snapshot,
                               char* error, size_t capacity) {
  uint64_t header[5];
  if (!s || !snapshot || !snapshot->ptr || snapshot->len < sizeof(header)) {
    set_error(error, capacity, "invalid snapshot");
    return 1;
  }
  memcpy(header, snapshot->ptr, sizeof(header));
  const uint64_t fixed =
      sizeof(header) + header[1] * sizeof(int) + header[2] * sizeof(float);
  const gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>::State
      lookup{.resume = (uint32_t)(header[3] >> 32),
             .request_start = (uint32_t)header[3]};
  if (header[0] != kPayloadMagic || header[2] != vocab(s) || header[1] == 0 ||
      header[1] >= (uint64_t)s->context || header[4] > header[1] ||
      snapshot->len < fixed ||
      !gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>::Valid(
          lookup, header[1])) {
    set_error(error, capacity, "snapshot does not match this session");
    return 1;
  }
  uint64_t consumed = 0, drafter = 0;
  const bool loaded = ds41_decoder_load(s->decoder, snapshot->ptr + fixed,
                                        snapshot->len - fixed, &consumed) == 0;
  if (loaded && s->dspark &&
      !ds41_dspark_state_load(s->dspark, snapshot->ptr + fixed + consumed,
                              snapshot->len - fixed - consumed, &drafter))
    drafter = UINT64_MAX;
  if (!loaded || drafter == UINT64_MAX ||
      fixed + consumed + drafter != snapshot->len ||
      ds41_decoder_pos(s->decoder) != header[1]) {
    s->valid = false;
    s->tokens.clear();
    (void)ds41_decoder_reset(s->decoder);
    set_error(error, capacity, "snapshot state does not match this session");
    return 1;
  }
  const uint8_t* at = snapshot->ptr + sizeof(header);
  s->tokens.assign((const int*)at, (const int*)at + header[1]);
  memcpy(s->logits.data(), at + header[1] * sizeof(int),
         header[2] * sizeof(float));
  untrack_dirty_logits(s);
  s->decoder_from = (uint32_t)header[4];
  s->valid = true;
  s->next = -1;
  s->lookup.Restore(lookup);
  reset_think_close_cache(s);
  return 0;
}

void ds41_session_snapshot_free(ds41_session_snapshot* snapshot) {
  if (!snapshot)
    return;
  free(snapshot->ptr);
  *snapshot = ds41_session_snapshot{};
}

void ds41_session_set_cancel(ds41_session* s, ds41_session_cancel_fn callback,
                             void* user_data) {
  if (!s)
    return;
  s->cancel = callback;
  s->cancel_data = user_data;
}

void ds41_session_invalidate(ds41_session* s) {
  if (!s)
    return;
  ds41_decoder_clear_lora_nonfinite(s->decoder);
  s->valid = false;
  untrack_dirty_logits(s);
  s->tokens.clear();
  s->decoder_from = 0;
  s->next = -1;
  s->lookup.Clear();
  reset_think_close_cache(s);
  if (s->dspark)
    ds41_dspark_state_reset(s->dspark, 0);
}

void ds41_session_set_write_hook(ds41_session* s,
                                 ds41_session_write_fn callback,
                                 void* user_data) {
  if (!s)
    return;
  s->before_write = callback;
  s->write_data = user_data;
}

ds41_decoder* ds41_session_decoder(ds41_session* s) {
  return s ? s->decoder : nullptr;
}

bool ds41_session_has_logits(const ds41_session* s) {
  return s && s->valid && (s->logits_dirty || has_host_logits(s));
}

bool ds41_session_valid(const ds41_session* s) {
  return s && s->valid;
}

const int* ds41_session_tokens(const ds41_session* s) {
  return s ? s->tokens.data() : nullptr;
}

float* ds41_session_logits(ds41_session* s) {
  if (!s)
    return nullptr;
  (void)materialize_logits(s);
  return s->logits.data();
}

int* ds41_session_begin_restore(ds41_session* s, uint32_t n) {
  if (!s || n == 0 || n >= (uint32_t)s->context)
    return nullptr;
  s->valid = false;
  untrack_dirty_logits(s);
  s->tokens.resize(n);
  return s->tokens.data();
}

int ds41_session_finish_restore(ds41_session* s, uint32_t decoder_from) {
  if (!s || s->tokens.empty() || decoder_from > s->tokens.size())
    return 1;
  const int n_vocab = (int)vocab(s);
  if (std::any_of(s->tokens.begin(), s->tokens.end(),
                  [n_vocab](int t) { return t < 0 || t >= n_vocab; }) ||
      ds41_decoder_adopt(s->decoder, s->tokens.data(),
                         (uint32_t)s->tokens.size()) != 0)
    return 1;
  /* Restored state carries no drafter rows; they refill as tokens are
   * evaluated. */
  if (s->dspark)
    ds41_dspark_state_reset(s->dspark, (uint32_t)s->tokens.size());
  s->lookup.Clear();
  reset_think_close_cache(s);
  s->next = -1;
  s->decoder_from = decoder_from;
  s->valid = true;
  return 0;
}

uint32_t ds41_session_decoder_from(const ds41_session* s) {
  return s ? s->decoder_from : 0;
}

bool ds41_session_can_continue(const ds41_session* s, uint32_t prompt_end) {
  return s && s->valid && s->tokens.size() <= prompt_end &&
         (ds41_engine_exact_prefill(s->engine) ||
          s->decoder_from <= replay_from(prompt_end));
}

void ds41_session_lookup_state(const ds41_session* s, uint32_t* resume,
                               uint32_t* request_start) {
  const auto state =
      s ? s->lookup.Save()
        : gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>::State{};
  *resume = state.resume;
  *request_start = state.request_start;
}

int ds41_session_set_lookup_state(ds41_session* s, uint32_t resume,
                                  uint32_t request_start) {
  const gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>::State
      state{.resume = resume, .request_start = request_start};
  if (!s || !s->valid ||
      !gufo::models::deepseek_v41_flash::lookup::PromptLookup<int>::Valid(
          state, s->tokens.size()))
    return 1;
  s->lookup.Restore(state);
  reset_think_close_cache(s);
  return 0;
}

void ds41_session_lookup_stats(const ds41_session* s, uint64_t* cycles,
                               uint64_t* copied, uint64_t* accepted) {
  *cycles = s ? s->stats.lookup_cycles : 0;
  *copied = s ? s->stats.lookup_copied : 0;
  *accepted = s ? s->stats.lookup_accepted : 0;
}

int ds41_session_pos(const ds41_session* s) {
  return s ? (int)s->tokens.size() : 0;
}
int ds41_session_ctx(const ds41_session* s) {
  return s ? s->context : 0;
}
uint32_t ds41_session_prefill_capacity(const ds41_session* s) {
  return s ? (uint32_t)s->context : 0;
}

uint64_t ds41_session_payload_bytes(const ds41_session* s) {
  if (!s || !s->valid)
    return 0;
  return 4 * sizeof(uint64_t) + s->tokens.size() * sizeof(int) +
         s->logits.size() * sizeof(float) +
         ds41_decoder_state_bytes(s->decoder) +
         (s->dspark ? ds41_dspark_state_bytes(s->dspark) : 0);
}
