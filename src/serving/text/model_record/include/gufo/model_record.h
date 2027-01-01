#ifndef GUFO_MODEL_RECORD_H_
#define GUFO_MODEL_RECORD_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/chat_request.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One version of what a server says of its text model and gives requests that
   leave a setting out. It never changes: a setter makes the next version, and
   a reader keeps the one it has. */
typedef struct GufoModelRecord GufoModelRecord;

/* Bytes; data is null only when len is 0. */
typedef struct GufoModelBytes {
  const uint8_t* data;
  size_t len;
} GufoModelBytes;

/* The numbers of a version. */
typedef struct GufoModelSettings {
  size_t context; /* 0: unknown */
  bool images;
  size_t lora_count;
  size_t max_tokens; /* 0: no limit */
  GufoChatReasoning reasoning;
  /* What a request without sampling options gets with thinking not set, off
     and on, each with every option set. C++ merges it from the settings of the
     model and the server. */
  GufoChatSampling sampling[3];
} GufoModelSettings;

typedef struct GufoModelFacts {
  /* At least one; the first is the model's own. */
  const GufoModelBytes* names;
  size_t names_len;
  GufoModelBytes path;    /* empty: unknown */
  GufoModelBytes version; /* empty: unknown */
  GufoModelBytes ftype;   /* empty: unknown */
  GufoModelSettings settings;
} GufoModelFacts;

/* A version with one reference, or NULL when `facts` break their contract or
   memory runs out. Copies the bytes. */
const GufoModelRecord* gufo_model_record_new(const GufoModelFacts* facts);

/* Adds a reference; every reference is given back to `release` once. Both take
   NULL. Safe on any thread. */
void gufo_model_record_retain(const GufoModelRecord* record);
void gufo_model_record_release(const GufoModelRecord* record);

/* The model's own name, valid as long as the caller's reference. */
GufoModelBytes gufo_model_record_name(const GufoModelRecord* record);
/* Whether a request may ask for `name`: 1 or 0, or -1 for a caller error. */
int gufo_model_record_serves(const GufoModelRecord* record,
                             GufoModelBytes name);
/* The numbers, or NULL for a caller error; valid as the name. */
const GufoModelSettings* gufo_model_record_settings(
    const GufoModelRecord* record);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_MODEL_RECORD_H_
