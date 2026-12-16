#ifndef GUFO_TP_WIRE_H_
#define GUFO_TP_WIRE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust TP=2 wire protocol: the token handshake, the
   authenticated frames of a paired channel, and the codecs of what they
   carry. src/serving/text/tp_control.cpp and tp_bulk.cpp move the bytes.

   Pairing: each rank makes a handshake with its rank (rank 1 connects, rank 0
   listens), the channel, the shared token and a fresh nonce. Both send their
   hello and check the peer's. Rank 1 sends its proof; rank 0 checks it and
   only then sends its own, closing the connection otherwise. Each rank then
   takes a sealer for its frames and an opener for the peer's.

   Security: the token must be random (at least GUFO_TP_MIN_TOKEN_BYTES from
   a secure source), because rank 1's proof lets an eavesdropper test guesses
   offline. Frames are authenticated, not encrypted: run the pair on a
   network both hosts trust.

   A frame is GUFO_TP_HEADER_BYTES of header, then the body the opener reports
   (payload and tag). Read the header, call gufo_tp_open_header, read the
   body, then call the open function of the expected kind. After any refusal
   the opener refuses every later frame. A sealer or opener is used by one call
   at a time; the two may be used concurrently. */

enum {
  GUFO_TP_NONCE_BYTES = 32,
  GUFO_TP_HELLO_BYTES = 40,
  GUFO_TP_PROOF_BYTES = 32,
  GUFO_TP_HEADER_BYTES = 24,
  GUFO_TP_MIN_TOKEN_BYTES = 32,
  GUFO_TP_MAX_TOKEN_BYTES = 4096,
};

/* gufo_tp_handshake_new channels. */
enum { GUFO_TP_CHANNEL_CONTROL = 1, GUFO_TP_CHANNEL_BULK = 2 };

/* gufo_tp_open_header kinds. */
enum {
  GUFO_TP_FRAME_HELLO = 1,
  GUFO_TP_FRAME_COMMAND = 2,
  GUFO_TP_FRAME_RESPONSE = 3,
  GUFO_TP_FRAME_BULK = 4,
  GUFO_TP_FRAME_LINK = 5,
};

typedef enum GufoTpStatus {
  GUFO_TP_OK = 0,
  /* The peer's bytes, or a frame the caller asked to send, break the
     protocol; the error sink has the reason. */
  GUFO_TP_INVALID = 1,
  /* A tag or token proof did not match. */
  GUFO_TP_AUTHENTICATION = 2,
  /* The channel refused an earlier frame, or calls came out of order. */
  GUFO_TP_STATE = 3,
  /* A callback returned nonzero; the caller knows why. */
  GUFO_TP_STOPPED = 4,
  /* A frame buffer could not be allocated. */
  GUFO_TP_MEMORY = 5,
  /* A null argument, or a bug. */
  GUFO_TP_INTERNAL = 6,
} GufoTpStatus;

typedef struct GufoTpText {
  const uint8_t* data;
  size_t len;
} GufoTpText;

/* Receives bytes valid during the call; returns 0, or nonzero to stop. A
   missing write function makes an error sink silent and a frame sink fail. */
typedef struct GufoTpSink {
  void* context;
  int (*write)(void* context, const uint8_t* data, size_t len);
} GufoTpSink;

/* sampling::SamplingConfig without its constraint and reasoning budget. */
typedef struct GufoTpSampling {
  float temperature;
  int32_t top_k;
  float top_p;
  float min_p;
  uint64_t min_keep;
  int64_t seed;
  float repeat_penalty;
  float frequency_penalty;
  uint64_t repeat_last_n;
  float presence_penalty;
  /* 0 for none, otherwise the requested count plus one. */
  uint32_t logprobs;
} GufoTpSampling;

typedef struct GufoTpPosition {
  uint32_t component;
  uint64_t rows;
} GufoTpPosition;

typedef struct GufoTpBatchMember {
  uint64_t sequence;
  uint32_t state;
  int32_t token;
  uint32_t count;
  uint32_t drafts;
  uint64_t rng;
  int32_t pending;
} GufoTpBatchMember;

typedef struct GufoTpTool {
  GufoTpText name;
  GufoTpText description;
  GufoTpText parameters_json;
  GufoTpText definition_json;
} GufoTpTool;

/* Flags are 0 or 1; initial_output_state is ext::InitialOutputState (0 to
   3). */
typedef struct GufoTpConstraintSource {
  GufoTpText response_format_json;
  const GufoTpTool* tools;
  size_t tool_count;
  uint8_t response_format_responses;
  uint8_t parallel_tool_calls;
  uint8_t initial_output_state;
  uint8_t history_tool_calls;
  uint8_t tool_choice;
} GufoTpConstraintSource;

/* TpInstruction. */
typedef struct GufoTpInstruction {
  uint64_t index;
  uint64_t digest;
  uint64_t rng;
  uint64_t first;
  uint64_t end;
  uint64_t key;
  uint64_t key_first;
  const GufoTpPosition* positions;
  size_t position_count;
  const GufoTpBatchMember* batch;
  size_t batch_count;
  uint32_t state;
  int32_t token;
  uint32_t offset;
  uint32_t count;
  uint32_t prompt_size;
  int32_t pending;
  uint32_t component;
  uint32_t is_private;
  uint32_t batch_drafts;
  uint32_t drafts;
  uint32_t lookahead;
  uint32_t prompt_end;
  uint32_t prefill_plan;
  uint8_t op;
} GufoTpInstruction;

/* TpControlCommand: kind 1 a request, 2 an instruction, 3 rank 0's goodbye
   (sequence 0, nothing else). Flags are 0 or 1;
   constrained is implied by a constraint source. */
typedef struct GufoTpCommand {
  uint64_t sequence;
  uint64_t reasoning_budget;
  const int32_t* prompt_tokens;
  size_t prompt_token_count;
  GufoTpText client_id;
  GufoTpText prompt_context;
  GufoTpSampling sampling;
  GufoTpConstraintSource constraint_source;
  GufoTpInstruction instruction;
  uint32_t max_tokens;
  uint32_t cache_prefix_tokens;
  uint8_t kind;
  uint8_t cache_prompt;
  uint8_t constrained;
  uint8_t stop_at_eos;
  uint8_t has_constraint_source;
  uint8_t has_reasoning_budget;
  /* The reasoning budget's initial output state (ext::InitialOutputState, 0
     to 3); zero without a budget. */
  uint8_t reasoning_initial;
} GufoTpCommand;

/* TpControlResponse: kind 1 a result, 2 an acknowledgement. */
typedef struct GufoTpResponse {
  uint64_t sequence;
  uint64_t instruction_index;
  uint64_t draft_tokens;
  uint64_t draft_accepted_tokens;
  uint64_t cache_snapshot_bytes;
  const int32_t* tokens;
  size_t token_count;
  GufoTpText error;
  uint32_t cached_prompt_tokens;
  uint8_t kind;
} GufoTpResponse;

/* The settings both ranks must share. Flags are 0 or 1. */
typedef struct GufoTpConfig {
  /* The disk tier's capacity, 0 without one. */
  uint64_t disk_cache_bytes;
  uint32_t rank;
  uint32_t world_size;
  uint32_t max_context;
  uint32_t prefill_chunk_tokens;
  uint32_t max_draft_tokens;
  uint32_t sessions;
  /* A digest of the provider and the model files each rank loaded. */
  uint8_t model_identity[32];
  uint8_t use_mtp;
  uint8_t vision;
  uint8_t yarn;
  /* The widest decode step the rank's memory fits, 0 for no limit. The only
   * field that may differ: both ranks then use the narrower one. */
  uint32_t decode_rows;
} GufoTpConfig;

/* TpBulkHeader. */
typedef struct GufoTpBulkHeader {
  uint32_t kind;
  uint32_t state;
  uint32_t component;
  uint32_t is_private;
  uint64_t transfer;
  uint64_t first;
  uint64_t end;
  uint64_t bytes;
} GufoTpBulkHeader;

/* One direction's receive queue on an RDMA link: slots buffers of
   slot_bytes each, posted at once. qp_number and packet_sequence are 24-bit. */
typedef struct GufoTpLinkInfo {
  uint8_t gid[16];
  uint32_t qp_number;
  uint32_t packet_sequence;
  uint32_t slots;
  uint32_t slot_bytes;
  uint32_t mtu; /* ibv_mtu: 1 = 256 bytes ... 5 = 4096 */
  /* This side's send credits: an 8-byte counter where the peer writes how
     many of its receive buffers it has consumed. */
  uint64_t credit_address;
  uint32_t credit_key;
} GufoTpLinkInfo;

typedef struct GufoTpCommandSink {
  void* context;
  int (*accept)(void* context, const GufoTpCommand* command);
} GufoTpCommandSink;

typedef struct GufoTpResponseSink {
  void* context;
  int (*accept)(void* context, const GufoTpResponse* response);
} GufoTpResponseSink;

typedef struct GufoTpHandshake GufoTpHandshake;
typedef struct GufoTpSealer GufoTpSealer;
typedef struct GufoTpOpener GufoTpOpener;

/* NULL when the token length (GUFO_TP_MIN_TOKEN_BYTES to
   GUFO_TP_MAX_TOKEN_BYTES), rank or channel is refused; error has why. */
GufoTpHandshake* gufo_tp_handshake_new(uint8_t channel, uint8_t rank,
                                       const uint8_t* token, size_t token_len,
                                       const uint8_t* nonce, GufoTpSink error);
/* Writes GUFO_TP_HELLO_BYTES. */
GufoTpStatus gufo_tp_handshake_hello(const GufoTpHandshake* handshake,
                                     uint8_t* out);
GufoTpStatus gufo_tp_handshake_peer_hello(GufoTpHandshake* handshake,
                                          const uint8_t* hello, size_t len,
                                          GufoTpSink error);
/* Writes GUFO_TP_PROOF_BYTES; rank 0 only after the peer's proof passed. */
GufoTpStatus gufo_tp_handshake_proof(const GufoTpHandshake* handshake,
                                     uint8_t* out, GufoTpSink error);
GufoTpStatus gufo_tp_handshake_check_proof(GufoTpHandshake* handshake,
                                           const uint8_t* proof, size_t len,
                                           GufoTpSink error);
/* The caller frees both on success. */
GufoTpStatus gufo_tp_handshake_finish(const GufoTpHandshake* handshake,
                                      GufoTpSealer** sealer,
                                      GufoTpOpener** opener, GufoTpSink error);
void gufo_tp_handshake_free(GufoTpHandshake* handshake);
void gufo_tp_sealer_free(GufoTpSealer* sealer);
void gufo_tp_opener_free(GufoTpOpener* opener);

/* The protocol's checks, as sealing applies them. */
GufoTpStatus gufo_tp_validate_command(const GufoTpCommand* command,
                                      GufoTpSink error);
GufoTpStatus gufo_tp_validate_response(const GufoTpResponse* response,
                                       GufoTpSink error);

/* Each seal function hands the whole frame to frame in one call. */
GufoTpStatus gufo_tp_seal_config(GufoTpSealer* sealer,
                                 const GufoTpConfig* value, GufoTpSink frame,
                                 GufoTpSink error);
GufoTpStatus gufo_tp_seal_command(GufoTpSealer* sealer,
                                  const GufoTpCommand* value, GufoTpSink frame,
                                  GufoTpSink error);
GufoTpStatus gufo_tp_seal_response(GufoTpSealer* sealer,
                                   const GufoTpResponse* value,
                                   GufoTpSink frame, GufoTpSink error);
/* header->bytes must equal len. */
GufoTpStatus gufo_tp_seal_bulk(GufoTpSealer* sealer,
                               const GufoTpBulkHeader* header,
                               const uint8_t* payload, size_t len,
                               GufoTpSink frame, GufoTpSink error);
GufoTpStatus gufo_tp_seal_link(GufoTpSealer* sealer,
                               const GufoTpLinkInfo* value, GufoTpSink frame,
                               GufoTpSink error);

/* Reads a header that must be of kind (GUFO_TP_FRAME_*); reports its sequence
   and the body bytes that follow. */
GufoTpStatus gufo_tp_open_header(GufoTpOpener* opener, const uint8_t* header,
                                 size_t len, uint16_t kind, uint64_t* sequence,
                                 size_t* body_bytes, GufoTpSink error);
GufoTpStatus gufo_tp_open_config(GufoTpOpener* opener, const uint8_t* body,
                                 size_t len, GufoTpConfig* out,
                                 GufoTpSink error);
GufoTpStatus gufo_tp_open_command(GufoTpOpener* opener, const uint8_t* body,
                                  size_t len, GufoTpCommandSink accept,
                                  GufoTpSink error);
GufoTpStatus gufo_tp_open_response(GufoTpOpener* opener, const uint8_t* body,
                                   size_t len, GufoTpResponseSink accept,
                                   GufoTpSink error);
/* Calls payload once with the frame's payload, also when it is empty. */
GufoTpStatus gufo_tp_open_bulk(GufoTpOpener* opener, const uint8_t* body,
                               size_t len, GufoTpBulkHeader* header,
                               GufoTpSink payload, GufoTpSink error);
GufoTpStatus gufo_tp_open_link(GufoTpOpener* opener, const uint8_t* body,
                               size_t len, GufoTpLinkInfo* out,
                               GufoTpSink error);

#ifdef __cplusplus
}
#endif

#endif
