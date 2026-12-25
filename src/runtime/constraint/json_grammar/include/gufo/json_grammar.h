#ifndef GUFO_JSON_GRAMMAR_H_
#define GUFO_JSON_GRAMMAR_H_

// Grammars that decide which tokens may follow in JSON answers and tool
// calls: compiled from schemas, stepped per token, and turned into masks of a
// whole vocabulary by one call. The C++ interface is json_constraint.hpp.
//
// Handles are immutable and may be used by several threads at once, except
// GufoJsonMasks. Functions catch every panic. A NULL handle or a NULL pointer
// with a length is an INVALID argument.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum GufoJsonStatus {
  GUFO_JSON_COMPLETE = 0,
  // The schema or the tools: `error` receives the reason.
  GUFO_JSON_REJECTED = 1,
  // The schema is valid but has no value: `error` receives the reason.
  GUFO_JSON_EMPTY = 2,
  // Another argument: `error` receives the message.
  GUFO_JSON_ARGUMENT = 3,
  // A number without a JSON spelling: `error` receives the message.
  GUFO_JSON_UNREADABLE = 4,
  // A resource limit or an invalid token: `error` receives the message.
  GUFO_JSON_RUNTIME = 5,
  // A token outside the vocabulary.
  GUFO_JSON_RANGE = 6,
  GUFO_JSON_NO_MEMORY = 7,
  // A callback failed and holds the cause.
  GUFO_JSON_STOPPED = 8,
  GUFO_JSON_INVALID = 9,
  GUFO_JSON_INTERNAL = 10,
} GufoJsonStatus;

typedef struct GufoJsonText {
  const uint8_t* data;
  size_t len;
} GufoJsonText;

typedef void (*GufoJsonBytesFn)(void* context, const uint8_t* data, size_t len);

// Reports the codepoints and the longer strings of a set to `sink`.
typedef void (*GufoJsonRangeFn)(void* sink, uint32_t first, uint32_t last);
typedef void (*GufoJsonStringFn)(void* sink, const uint32_t* codepoints,
                                 size_t len);
typedef enum GufoJsonSet {
  GUFO_JSON_SET_RESOLVED = 0,
  GUFO_JSON_SET_REJECTED = 1,
  GUFO_JSON_SET_FAILED = 2,
} GufoJsonSet;
// Resolves a set in ICU syntax, such as `[\p{Letter}]`.
typedef int (*GufoJsonSetFn)(void* context, const uint8_t* pattern, size_t len,
                             GufoJsonRangeFn add, GufoJsonStringFn add_string,
                             void* sink);

// Both are called with `context` during the call only.
typedef struct GufoJsonCalls {
  void* context;
  GufoJsonBytesFn error;
  GufoJsonSetFn sets;
} GufoJsonCalls;

typedef struct GufoJsonGrammar GufoJsonGrammar;
typedef struct GufoJsonState GufoJsonState;
typedef struct GufoJsonVocabulary GufoJsonVocabulary;
typedef struct GufoJsonMasks GufoJsonMasks;

// JsonConstraint::ToolSyntax, field by field.
typedef struct GufoJsonToolSyntax {
  GufoJsonText open;
  GufoJsonText name_prefix;
  GufoJsonText name_suffix;
  GufoJsonText repeat_prefix;
  GufoJsonText repeat_suffix;
  GufoJsonText close;
  GufoJsonText call_separator;
  GufoJsonText block_close;
  GufoJsonText name_delimiters;
  GufoJsonText string_open;
  GufoJsonText string_close;
  GufoJsonText parameter_open;
  GufoJsonText raw_value_open;
  GufoJsonText typed_value_open;
  GufoJsonText value_close;
  GufoJsonText parameter_separator;
  GufoJsonText value_close_prefix;
  GufoJsonText value_close_suffix;
  GufoJsonText xml_item;
  uint8_t bare_keys;
  uint8_t whitespace;
  uint8_t sorted_keys;
  uint8_t any_order_root;
  uint8_t keyword_root;
  uint8_t tagged;
  uint8_t reasoning_header;
} GufoJsonToolSyntax;

typedef struct GufoJsonTool {
  GufoJsonText name;
  const GufoJsonGrammar* arguments;
} GufoJsonTool;

// What a request reads of a grammar. The text lives as long as the handle;
// `id` is the same for handles of the same grammar while one of them exists.
typedef struct GufoJsonGrammarInfo {
  const void* id;
  GufoJsonText prompt;
  uint8_t stop_only_when_complete;
} GufoJsonGrammarInfo;

// The work that all schemas of one request may take together.
uint64_t gufo_json_request_work(void);

// Schemas are JSON text. A NULL syntax is the JSON envelope. Every grammar
// that is returned is a handle of its own, to be freed. `work` is what the
// request has left and is reduced by what the schema costs, the same whether
// or not its grammar was cached; NULL gives the schema a budget of its own.
GufoJsonStatus gufo_json_grammar_response(GufoJsonText schema, uint8_t strict,
                                          uint8_t open_objects, uint64_t* work,
                                          const GufoJsonCalls* calls,
                                          GufoJsonGrammar** out);
GufoJsonStatus gufo_json_grammar_object(const GufoJsonCalls* calls,
                                        GufoJsonGrammar** out);
GufoJsonStatus gufo_json_grammar_arguments(GufoJsonText schema, uint8_t strict,
                                           const GufoJsonToolSyntax* syntax,
                                           uint64_t* work,
                                           const GufoJsonCalls* calls,
                                           GufoJsonGrammar** out);
GufoJsonStatus gufo_json_grammar_open_arguments(
    const GufoJsonToolSyntax* syntax, const GufoJsonCalls* calls,
    GufoJsonGrammar** out);
// `answer` may be NULL for plain text. Without tools it is the result, and
// `out` stays NULL if it is.
GufoJsonStatus gufo_json_grammar_with_tools(
    const GufoJsonGrammar* answer, const GufoJsonTool* tools, size_t count,
    uint8_t required, uint8_t parallel, const GufoJsonToolSyntax* syntax,
    const GufoJsonCalls* calls, GufoJsonGrammar** out);
GufoJsonStatus gufo_json_grammar_without_tools(const GufoJsonToolSyntax* syntax,
                                               GufoJsonText end,
                                               const GufoJsonCalls* calls,
                                               GufoJsonGrammar** out);
GufoJsonStatus gufo_json_grammar_with_reasoning(
    const GufoJsonGrammar* answer, GufoJsonText close, GufoJsonText open,
    size_t strict, uint8_t open_required, const GufoJsonCalls* calls,
    GufoJsonGrammar** out);
void gufo_json_grammar_free(GufoJsonGrammar* grammar);
GufoJsonGrammarInfo gufo_json_grammar_info(const GufoJsonGrammar* grammar);
// Passes the whole grammar as text to `write`, for tests.
GufoJsonStatus gufo_json_grammar_describe(const GufoJsonGrammar* grammar,
                                          GufoJsonBytesFn write,
                                          const GufoJsonCalls* calls);

// Passes each decoded segment of a local JSON pointer (`#` or `#/...`), as
// schemas read `$ref`, to `segment`.
GufoJsonStatus gufo_json_reference(GufoJsonText reference,
                                   GufoJsonBytesFn segment, void* context,
                                   const GufoJsonCalls* calls);

// A state is a value: stepping returns a new one, and going back is keeping
// the old one. The state after a refused byte is NULL; a NULL state has no
// continuation.
GufoJsonStatus gufo_json_state_start(const GufoJsonGrammar* grammar,
                                     const GufoJsonCalls* calls,
                                     GufoJsonState** out);
GufoJsonStatus gufo_json_state_advance(const GufoJsonGrammar* grammar,
                                       const GufoJsonState* state, uint8_t byte,
                                       const GufoJsonCalls* calls,
                                       GufoJsonState** out);
void gufo_json_state_free(GufoJsonState* state);
uint8_t gufo_json_state_equal(const GufoJsonState* a, const GufoJsonState* b);
uint8_t gufo_json_state_complete(const GufoJsonState* state);
uint8_t gufo_json_state_in_reasoning(const GufoJsonGrammar* grammar,
                                     const GufoJsonState* state);

// The whitespace a request's JSON writes at each place; NULL data where none
// was seen yet.
typedef struct GufoJsonWhitespace {
  GufoJsonText after_open;
  GufoJsonText before_close;
  GufoJsonText after_colon;
  GufoJsonText after_comma;
} GufoJsonWhitespace;

// Passes the only text that may follow to `write`, up to `max_bytes`. A NULL
// style ends it at optional whitespace.
GufoJsonStatus gufo_json_state_forced_prefix(
    const GufoJsonGrammar* grammar, const GufoJsonState* state,
    size_t max_bytes, const GufoJsonWhitespace* style, uint8_t previous_byte,
    GufoJsonBytesFn write, const GufoJsonCalls* calls);

// Reads one token; its text lives until the next read. Any result but 0 stops.
typedef int (*GufoJsonPieceFn)(void* context, uint32_t token,
                               GufoJsonText* text, uint8_t* stop);
// Calls `read` with `context` for each token below `count` in turn.
GufoJsonStatus gufo_json_vocabulary_new(uint32_t count, GufoJsonPieceFn read,
                                        void* context,
                                        const GufoJsonCalls* calls,
                                        GufoJsonVocabulary** out);
void gufo_json_vocabulary_free(GufoJsonVocabulary* vocabulary);
// Lives as long as the vocabulary.
GufoJsonText gufo_json_vocabulary_text(const GufoJsonVocabulary* vocabulary,
                                       uint32_t token);

// Sets `bytes` to 1 or 0 for each of the `count` tokens of the vocabulary,
// and, unless it is NULL, the bits of `words`, of which there are
// (count + 31) / 32.
GufoJsonStatus gufo_json_vocabulary_mask(const GufoJsonVocabulary* vocabulary,
                                         const GufoJsonGrammar* grammar,
                                         const GufoJsonState* state,
                                         uint8_t* bytes, size_t count,
                                         uint32_t* words, uint8_t* restricts,
                                         const GufoJsonCalls* calls);
GufoJsonStatus gufo_json_vocabulary_allows(const GufoJsonVocabulary* vocabulary,
                                           const GufoJsonGrammar* grammar,
                                           const GufoJsonState* state,
                                           uint32_t token,
                                           const GufoJsonCalls* calls,
                                           uint8_t* allowed);
// `out` stays NULL when the token leaves the state as it is.
GufoJsonStatus gufo_json_vocabulary_accept(const GufoJsonVocabulary* vocabulary,
                                           const GufoJsonGrammar* grammar,
                                           const GufoJsonState* state,
                                           uint32_t token,
                                           const GufoJsonCalls* calls,
                                           GufoJsonState** out);
// Writes at most `capacity` tokens that spell a prefix of `bytes`.
GufoJsonStatus gufo_json_vocabulary_tokenize(
    const GufoJsonVocabulary* vocabulary, const GufoJsonGrammar* grammar,
    const GufoJsonState* state, GufoJsonText bytes, uint32_t* tokens,
    size_t capacity, const GufoJsonCalls* calls, size_t* count);

// Which states' masks the caller keeps, each in the slot returned here. The
// caller lets one thread at a time use it.
#define GUFO_JSON_MASK_SLOTS 128
// The state that stands for all states with the same mask.
GufoJsonStatus gufo_json_state_mask_key(const GufoJsonGrammar* grammar,
                                        const GufoJsonVocabulary* vocabulary,
                                        const GufoJsonState* state,
                                        const GufoJsonCalls* calls,
                                        GufoJsonState** out);
// `initial` is the key of the grammar's first state.
GufoJsonStatus gufo_json_masks_new(const GufoJsonState* initial,
                                   const GufoJsonCalls* calls,
                                   GufoJsonMasks** out);
void gufo_json_masks_free(GufoJsonMasks* masks);
// The slot of `state`'s mask, or GUFO_JSON_MASK_SLOTS when there is none.
size_t gufo_json_masks_find(GufoJsonMasks* masks,
                            const GufoJsonGrammar* grammar,
                            const GufoJsonVocabulary* vocabulary,
                            const GufoJsonState* state);
// For a mask key without a slot; the mask in the slot returned is replaced.
size_t gufo_json_masks_insert(GufoJsonMasks* masks, const GufoJsonState* key);

#ifdef __cplusplus
}
#endif

#endif
