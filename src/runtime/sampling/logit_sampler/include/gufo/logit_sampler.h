#ifndef GUFO_LOGIT_SAMPLER_H_
#define GUFO_LOGIT_SAMPLER_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust token sampler core: penalties, temperature,
   top-k, top-p and min-p over logit rows, normalization, draws and raw log
   probabilities. src/runtime/sampling/sampling.cpp keeps the request state
   and maps every failure status to the exception the sampler throws.
   Pointers with a length may be NULL only when the length is 0. A logit
   row's indices are token IDs, so a row holds at most UINT32_MAX logits;
   a longer one fails with GUFO_SAMPLING_INTERNAL. */

/* The numeric controls of gufo::sampling::SamplingConfig. */
typedef struct GufoSamplingConfig {
  float temperature;
  int32_t top_k;
  float top_p;
  float min_p;
  size_t min_keep;
  float repeat_penalty;
  float frequency_penalty;
  float presence_penalty;
} GufoSamplingConfig;

/* Layout of gufo::sampling::TokenPenalty. Penalty arrays are sorted by
   token, with unique tokens. */
typedef struct GufoSamplingPenalty {
  uint32_t token;
  uint32_t generated_count;
  uint32_t repeated;
} GufoSamplingPenalty;

/* Layout of gufo::sampling::Probability. */
typedef struct GufoSamplingProbability {
  uint32_t token;
  double value;
} GufoSamplingProbability;

/* Layout of gufo::sampling::LogitCandidate. */
typedef struct GufoSamplingCandidate {
  uint32_t token;
  float value;
} GufoSamplingCandidate;

/* Layout of gufo::sampling::TokenLogprob. */
typedef struct GufoSamplingLogprob {
  uint32_t token;
  double logprob;
} GufoSamplingLogprob;

typedef enum GufoSamplingStatus {
  GUFO_SAMPLING_OK = 0,
  GUFO_SAMPLING_NO_FINITE_LOGITS = 1,
  GUFO_SAMPLING_NON_FINITE_PENALTY = 2,
  GUFO_SAMPLING_SOFTMAX_FAILED = 3,
  GUFO_SAMPLING_EMPTY_DISTRIBUTION = 4,
  GUFO_SAMPLING_FILTERS_REMOVED_EVERY = 5,
  GUFO_SAMPLING_EMPTY_INPUT = 6,
  GUFO_SAMPLING_MALFORMED = 7,
  GUFO_SAMPLING_NO_PROBABILITY = 8,
  GUFO_SAMPLING_SPARSE_MALFORMED = 9,
  GUFO_SAMPLING_SPARSE_INVALID = 10,
  GUFO_SAMPLING_TARGET_NON_FINITE = 11,
  GUFO_SAMPLING_TARGET_NO_FINITE = 12,
  GUFO_SAMPLING_LOGPROB_SELECTION = 13,
  GUFO_SAMPLING_COMPACT_TOKEN = 14,
  GUFO_SAMPLING_OUT_OF_MEMORY = 15,
  /* A caller bug (null pointer, bad length) or a sampler bug. */
  GUFO_SAMPLING_INTERNAL = 16,
  /* A draw was needed but the RNG state was NULL. */
  GUFO_SAMPLING_MISSING_RNG = 17,
} GufoSamplingStatus;

/* Appends len entries, readable only during the call, to the caller's
   entry vector behind context. Returns false when that fails; a C++
   callback records the exception for the caller to rethrow. The call then
   returns GUFO_SAMPLING_OUT_OF_MEMORY; entries appended before the failure
   remain in the vector, and the caller discards them. */
typedef bool (*GufoSamplingAppendFn)(void* context,
                                     const GufoSamplingProbability* entries,
                                     size_t len);

/* Where a call writes a distribution: appended to the caller's vector. */
typedef struct GufoSamplingOutput {
  void* context;
  GufoSamplingAppendFn append;
} GufoSamplingOutput;

/* Whether the grammar admits token. Must not fail; a C++ callback records
   an exception for the caller to rethrow and returns false. */
typedef bool (*GufoSamplingAllowsFn)(void* context, uint32_t token);

/* Builds the grammar's whole mask: sets *mask (one byte per token, valid for
   the rest of the call) and *mask_len. Returns false on failure; a C++
   callback records an exception for the caller to rethrow. */
typedef bool (*GufoSamplingMaskFn)(void* context, const uint8_t** mask,
                                   size_t* mask_len);

/* The grammar's verdict per token: mask when not NULL (one byte per token,
   0 rejects; tokens past mask_len are rejected), otherwise allows. With
   lazy_limit nonzero and build_mask set, the query after lazy_limit calls to
   allows builds the whole mask, which answers from then on. */
typedef struct GufoSamplingAllowed {
  const uint8_t* mask;
  size_t mask_len;
  void* context;
  GufoSamplingAllowsFn allows;
  size_t lazy_limit;
  GufoSamplingMaskFn build_mask;
} GufoSamplingAllowed;

/* xorshift64*: advances *state (0 reseeds) and returns the next value; 0
   when state is NULL. */
uint64_t gufo_sampling_next_random(uint64_t* state);

/* A uniform double in [0, 1) from the next value; 0 when state is NULL. */
double gufo_sampling_uniform(uint64_t* state);

/* Writes the first token with the largest penalized logit. mask (NULL for
   none, else at least len bytes) removes tokens whose byte is 0. */
GufoSamplingStatus gufo_sampling_greedy(const GufoSamplingConfig* config,
                                        const float* logits, size_t len,
                                        const GufoSamplingPenalty* penalties,
                                        size_t penalty_count,
                                        const uint8_t* mask, size_t mask_len,
                                        uint32_t* token);

/* Draws from the whole-row distribution (temperature and min-p only)
   without materializing it; the exps are shared with worker threads.
   rng_state may be NULL when no draw is needed (a single token keeps a
   non-zero probability); a draw then fails with GUFO_SAMPLING_MISSING_RNG. */
GufoSamplingStatus gufo_sampling_sample_row(
    const GufoSamplingConfig* config, const float* logits, size_t len,
    const GufoSamplingPenalty* penalties, size_t penalty_count,
    uint64_t* rng_state, uint32_t* token);

/* Appends the nonzero whole-row softmax weights (temperature and min-p
   only) of the finite logits, in token order, and writes their sum to
   *total; normalize them with gufo_sampling_normalize_total, which drops
   zero quotients, so leaving out zero weights changes nothing there. */
GufoSamplingStatus gufo_sampling_linear_weights(
    const GufoSamplingConfig* config, const float* logits, size_t len,
    const GufoSamplingPenalty* penalties, size_t penalty_count,
    const GufoSamplingOutput* out, double* total);

/* Writes the normalized distribution after top-k or top-p selection and the
   top-p and min-p filters, best first. */
GufoSamplingStatus gufo_sampling_selected_distribution(
    const GufoSamplingConfig* config, const float* logits, size_t len,
    const GufoSamplingPenalty* penalties, size_t penalty_count,
    const GufoSamplingOutput* out);

/* gufo_sampling_selected_distribution for top-k (top_k > 0) under a
   grammar, queried only for tokens that could enter the top-k. */
GufoSamplingStatus gufo_sampling_constrained_top_k(
    const GufoSamplingConfig* config, const float* logits, size_t len,
    const GufoSamplingPenalty* penalties, size_t penalty_count,
    const GufoSamplingAllowed* allowed, const GufoSamplingOutput* out);

/* Writes the normalized top-k (top_k > 0) distribution of a complete
   candidate union with unique vocabulary IDs. */
GufoSamplingStatus gufo_sampling_candidate_distribution(
    const GufoSamplingConfig* config, const GufoSamplingCandidate* candidates,
    size_t len, const GufoSamplingPenalty* penalties, size_t penalty_count,
    const GufoSamplingOutput* out);

/* The candidate distribution under a grammar: the first unpenalized_count
   (<= len) candidates are the largest raw logits (an ID of UINT32_MAX or a
   non-finite value marks fewer); every penalized token follows. Sets
   *proven and writes the distribution when they prove the full-row top-k;
   clears *proven otherwise. */
GufoSamplingStatus gufo_sampling_constrained_candidate_distribution(
    const GufoSamplingConfig* config, const GufoSamplingCandidate* candidates,
    size_t len, size_t unpenalized_count, size_t vocabulary,
    const GufoSamplingPenalty* penalties, size_t penalty_count,
    const GufoSamplingAllowed* allowed, bool* proven,
    const GufoSamplingOutput* out);

/* Writes the reference distribution's filtered softmax weights (penalties,
   top-k, top-p, min-p over every finite token), best first; normalize them
   with gufo_sampling_normalize. */
GufoSamplingStatus gufo_sampling_build_distribution(
    const GufoSamplingConfig* config, const float* logits, size_t len,
    const GufoSamplingPenalty* penalties, size_t penalty_count,
    const GufoSamplingOutput* out);

/* Validates caller weights (unique tokens, finite and nonnegative values, a
   positive finite sum), normalizes them, drops zeros and sorts the rest by
   probability, then token; *kept entries remain at the front. */
GufoSamplingStatus gufo_sampling_normalize(GufoSamplingProbability* entries,
                                           size_t len, size_t* kept);

/* Divides every value by total (positive and finite) and moves the non-zero
   entries to the front in order; *kept is their count. */
GufoSamplingStatus gufo_sampling_normalize_total(
    GufoSamplingProbability* entries, size_t len, double total, size_t* kept);

/* Draws a token from a normalized distribution. rng_state may be NULL when
   no draw is needed (one entry); a draw then fails. */
GufoSamplingStatus gufo_sampling_sample(const GufoSamplingProbability* entries,
                                        size_t len, uint64_t* rng_state,
                                        uint32_t* token);

/* Draws from max(p - q, 0), renormalized, where q sums the draft
   probabilities per token; from p when nothing remains. */
GufoSamplingStatus gufo_sampling_sample_residual(
    const GufoSamplingProbability* entries, size_t len,
    const uint32_t* candidate_ids, size_t candidate_count,
    const float* candidate_probabilities, size_t probability_count,
    uint64_t* rng_state, uint32_t* token);

/* Full-vocabulary log-softmax: the selected token to *selected_out and the
   min(count, len) best tokens to the front of top, which holds count
   (<= 20) initialized, writable entries; their number to *top_len. */
GufoSamplingStatus gufo_sampling_logprobs(const float* logits, size_t len,
                                          uint32_t selected, size_t count,
                                          GufoSamplingLogprob* selected_out,
                                          GufoSamplingLogprob* top,
                                          size_t* top_len);

/* Sets the logits whose token's mask byte is 0 to -inf, in place. ids (len
   of them, or none for a full row) names each logit's token. On an error
   the contents of logits are unspecified. */
GufoSamplingStatus gufo_sampling_mask_logits(float* logits, size_t len,
                                             const uint32_t* ids,
                                             size_t ids_len,
                                             const uint8_t* mask,
                                             size_t mask_len);

#ifdef __cplusplus
}
#endif

#endif
