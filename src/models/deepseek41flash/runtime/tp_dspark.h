#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_DSPARK_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_DSPARK_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

/* The two DSpark messages of a TP2 pair, whose drafter lives on one rank.
 * Both travel as bulk transfers between collectives (TpCommunicator::
 * TransferBulk), on a call `transfer(send, send_bytes, receive,
 * receive_bytes, error)` that sends to and receives from the peer. */

/* A cycle without a prompt copy: the drafting rank's block, which replaces
 * the other rank's plain step so both verify the same rows. A sampled block
 * also carries the request's RNG state after the drafter's draws, so a cycle
 * whose block is empty draws its token on both ranks alike. A greedy block
 * keeps the first 24 bytes. */
inline constexpr uint32_t DS41_TP_BLOCK_DRAFTS = 5;  // DS41_DSPARK_BLOCK
struct ds41_tp_block {
  int32_t tail = 0;
  int32_t drafts[DS41_TP_BLOCK_DRAFTS] = {};
  uint64_t rng = 0;
};
static_assert(sizeof(ds41_tp_block) == 32);

inline size_t ds41_tp_block_bytes(bool sampled) {
  return sampled ? sizeof(ds41_tp_block) : offsetof(ds41_tp_block, rng);
}

/* Both ranks send their block and receive the peer's; the rank without the
 * drafter sends an empty one. */
template<typename Transfer>
bool ds41_tp_share_block(Transfer&& transfer, bool sampled,
                         const ds41_tp_block& own, ds41_tp_block* peer,
                         std::string* error) {
  const size_t bytes = ds41_tp_block_bytes(sampled);
  *peer = {};
  return transfer(&own, bytes, peer, bytes, error);
}

/* The outcome of a sampled block's verification. Only the drafting rank
 * holds the proposal distributions, so it verifies the block as one host
 * does, drawing from the request's sampler, and sends this; its peer records
 * the same tokens and RNG state instead of drawing. A failure travels too,
 * with its message, so both ranks fail the cycle alike. */
struct ds41_tp_outcome {
  enum Status : int32_t {
    kOk = 0,
    kFailed = 1,
    /* A constraint's runtime failure: it fails the request only. */
    kConstraint = 2,
  };
  int32_t status = kOk;
  /* Rows kept: the anchor and the accepted drafts. */
  int32_t accepted = 0;
  /* The token drawn after them (unevaluated). */
  int32_t next = -1;
  /* Drafts that matched their row's argmax, for the statistics. */
  int32_t positional = 0;
  /* The request's RNG state after the cycle's draws. */
  uint64_t rng = 0;
  /* Bytes of the failure message that follows, its terminator included. */
  uint32_t message_bytes = 0;
  uint32_t reserved = 0;
};
static_assert(sizeof(ds41_tp_outcome) == 32);
inline constexpr size_t DS41_TP_OUTCOME_MESSAGE_BYTES = 256;

/* Whether an outcome fits a block of `rows` verified rows (the anchor and
 * the drafts) over a vocabulary of `vocab` tokens. */
inline bool ds41_tp_outcome_valid(const ds41_tp_outcome& o, uint32_t rows,
                                  uint32_t vocab) {
  if (o.status != ds41_tp_outcome::kOk)
    return o.message_bytes <= DS41_TP_OUTCOME_MESSAGE_BYTES;
  return o.message_bytes == 0 && o.accepted >= 1 &&
         (uint32_t)o.accepted <= rows && o.next >= 0 &&
         (uint32_t)o.next < vocab && o.positional >= 0 &&
         (uint32_t)o.positional < rows;
}

/* On the drafting rank. A failure's message (cut to fit) follows the
 * outcome. */
template<typename Transfer>
bool ds41_tp_send_outcome(Transfer&& transfer, ds41_tp_outcome o,
                          const char* message, std::string* error) {
  char text[DS41_TP_OUTCOME_MESSAGE_BYTES] = {};
  o.message_bytes = 0;
  if (o.status != ds41_tp_outcome::kOk && message && *message) {
    snprintf(text, sizeof text, "%s", message);
    o.message_bytes = (uint32_t)strlen(text) + 1;
  }
  return transfer(&o, sizeof o, nullptr, 0, error) &&
         (o.message_bytes == 0 ||
          transfer(text, o.message_bytes, nullptr, 0, error));
}

/* On its peer: false (error set) for a failed transfer or an outcome that
 * does not fit the block; *message receives a failure's message. */
template<typename Transfer>
bool ds41_tp_receive_outcome(Transfer&& transfer, uint32_t rows, uint32_t vocab,
                             ds41_tp_outcome* o, std::string* message,
                             std::string* error) {
  *o = {};
  message->clear();
  char text[DS41_TP_OUTCOME_MESSAGE_BYTES] = {};
  if (!transfer(nullptr, 0, o, sizeof *o, error))
    return false;
  if (!ds41_tp_outcome_valid(*o, rows, vocab)) {
    *error = "DSpark TP outcome is out of range";
    return false;
  }
  if (o->message_bytes != 0) {
    if (!transfer(nullptr, 0, text, o->message_bytes, error))
      return false;
    text[o->message_bytes - 1] = '\0';
    *message = text;
  }
  return true;
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_DSPARK_H_
