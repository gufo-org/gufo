#ifndef GUFO_CLI_H_
#define GUFO_CLI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/extension_manager.h"
#include "gufo/program_model.h"
#include "gufo/text_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo` command dispatcher (src/cli/dispatch).
   The program's `main` is Rust too;
   src/serving/program/model/cpp/program_host.cpp gives it a GufoCliHost. The
   dispatcher replaces `--model` values, prints the top-level help and version,
   runs the commands written in Rust, reads the command lines of every other
   command with clap and calls the host's engine shims. Host callbacks are
   noexcept and flush their output before returning, so Rust and C++ output
   keeps its order. Bytes are borrowed for the call. */

/* The parsed command lines. Values keep the command's defaults when an
   option was not given; `provider_options` are the `--name[=value]` tokens
   `ext::ParseOptions` reads; `positionals` are the other arguments. The
   host validates and runs them as the C++ commands did after parsing, and
   returns the exit code. */

/* The draft models given to `prompt`, `chat` or `bench`. */
typedef struct GufoCliDraft {
  GufoCliBytes mtp_model;
  GufoCliBytes dflash_model;
  GufoCliBytes dspark_model;
} GufoCliDraft;

/* `gufo prompt` or `gufo chat`. `prompt` is `--prompt`
   joined with the positionals in argument order; chat leaves it, `file`,
   `raw` and `no_display_prompt` empty. */
typedef struct GufoCliTextRequest {
  GufoCliBytes model;
  GufoCliUnsigned max_context;
  GufoCliLora lora;
  GufoCliBytes mmproj;
  const GufoCliBytes* images;
  size_t image_count;
  bool add_vision_id;
  GufoCliBytes prompt;
  GufoCliBytes file;
  GufoCliBytes system;
  GufoCliUnsigned max_tokens;
  GufoCliSampling sampling;
  GufoCliString think;
  GufoCliString reasoning_effort;
  GufoCliString preserve_thinking;
  bool raw;
  bool no_display_prompt;
  GufoCliDraft draft;
  bool verbose;
  bool cpu;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliTextRequest;
/* Token counts; `set` false keeps the default list. */
typedef struct GufoCliSizes {
  bool set;
  const uint64_t* values;
  size_t count;
} GufoCliSizes;

/* `gufo bench`. */
typedef struct GufoCliBenchRequest {
  GufoCliBytes model;
  GufoCliLora lora;
  GufoCliSizes n_prompt;
  GufoCliSizes n_gen;
  GufoCliSizes n_depth;
  GufoCliSizes concurrency;
  GufoCliUnsigned repetitions;
  GufoCliUnsigned validate_prefill;
  GufoCliDraft draft;
  GufoCliSampling sampling;
  bool enable_yarn;
  bool verbose;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliBenchRequest;

/* The model of one `gufo prompt`, `gufo chat` or `gufo bench`. */
typedef struct GufoCliTextModel GufoCliTextModel;

/* What `gufo bench` measures, defaults included; readable until `free`. */
typedef struct GufoCliTextWorkload {
  const size_t* prompts;
  size_t prompt_count;
  const size_t* generations;
  size_t generation_count;
  /* Context lengths each of them continues; 0 is none. */
  const size_t* depths;
  size_t depth_count;
  size_t repetitions;
  /* A model may continue a context this many tokens before its end. */
  size_t prefill_unit;
} GufoCliTextWorkload;

/* The provider that claims a model file or directory; not `known`: none
   does, and the rest is empty. `id` is readable until `free`. */
typedef struct GufoCliTextProvider {
  bool directory;
  bool known;
  GufoCliBytes id;
  /* It gives the server's engine a runner. */
  bool has_runner;
  /* It has a driver of its own for the command. */
  bool has_driver;
  /* Its bench driver measures simultaneous requests. */
  bool measures_concurrency;
} GufoCliTextProvider;

/* A loaded runner; readable until `free`. */
typedef struct GufoCliTextEngine {
  const GufoTextBackend* backend;
  /* The command's sampling::SamplingConfig. */
  const void* sampling;
  /* What an answer of `prompt` or `chat` generates at most. */
  size_t max_tokens;
} GufoCliTextEngine;

typedef void (*GufoCliTextResultFn)(void* context, GufoCliBytes text);

/* `gufo prompt`, `gufo chat` and `gufo bench` call these in this order, from
   one thread. A call that fails gives `result` the reason. */
typedef struct GufoCliTextHost {
  /* Read the provider options and check the sampling options; null when
     they are wrong. */
  GufoCliTextModel* (*create_text)(GufoCliRegistry* registry,
                                   GufoCliBytes command,
                                   const GufoCliTextRequest* request,
                                   void* context, GufoCliTextResultFn result);
  GufoCliTextModel* (*create_bench)(GufoCliRegistry* registry,
                                    const GufoCliBenchRequest* request,
                                    GufoCliTextWorkload* workload,
                                    void* context, GufoCliTextResultFn result);
  /* Finds the provider; false for a file that is no model. */
  bool (*open)(GufoCliTextModel* model, GufoCliTextProvider* provider,
               void* context, GufoCliTextResultFn result);
  /* Completes the options for the provider's own `driver` or its runner:
     `backend` drafts ("off", or empty for the default), and a driver gets
     `prompt`. Returns 0, or the exit code after giving `result` the reason. */
  int32_t (*prepare)(GufoCliTextModel* model, GufoCliBytes backend, bool driver,
                     GufoCliBytes prompt, void* context,
                     GufoCliTextResultFn result);
  /* Runs the provider's own driver; the exit code. */
  int32_t (*drive)(GufoCliTextModel* model);
  /* Whether this build can load a runner. */
  bool (*has_engine)(void);
  /* Loads the runner. Returns 0 after giving `result` the model's name, or
     the reason with 1 when it was refused and 2 after an exception. */
  int32_t (*load)(GufoCliTextModel* model, GufoCliTextEngine* engine,
                  void* context, GufoCliTextResultFn result);
  /* Adds a message of `role` (`ext::ChatRole`) to the conversation, with the
     images of the command line if asked. */
  bool (*message)(GufoCliTextModel* model, int32_t role, GufoCliBytes content,
                  GufoCliBytes thought, bool with_images, void* context,
                  GufoCliTextResultFn result);
  /* The conversation so far with the command's sampling options, for one
     answer; the caller gives it to `GufoTextModel::release_chat`. */
  GufoTextModelChat* (*conversation)(const GufoCliTextModel* model,
                                     GufoTextModelChatFacts* facts);
  void (*free)(GufoCliTextModel* model);
  /* Gives `result` a text in the encoding of the C++ code; `message`
     and `prepare` take texts as they are. */
  void (*native)(GufoCliBytes text, void* context, GufoCliTextResultFn result);
} GufoCliTextHost;

typedef struct GufoCliHost {
  GufoCliBytes release_version;
  GufoCliBytes revision;
  /* The `gufo eval` default dataset: the source-tree copy when it exists,
     otherwise the installed one. */
  GufoCliBytes eval_source_data;
  GufoCliBytes eval_installed_data;
  /* `gufo prompt`, `gufo chat` and `gufo bench`. */
  const GufoCliTextHost* text;
  /* `gufo extension`, `gufo model` and `--model` run in Rust over this
     configuration and host (include/gufo/extension_manager.h). */
  const GufoExtensionConfig* extension_config;
  const GufoExtensionHost* extension_host;
  /* What every command but these three needs from C++. */
  GufoProgramModel model;
} GufoCliHost;

/* Receives what gufo_cli_parse_command read: `status` 0 with the request
   (a GufoCliTextRequest for `prompt` and `chat`, a GufoCliBenchRequest for
   `bench`), 1 with the help text, 2 with the parse error. */
typedef void (*GufoCliParsedFn)(void* context, int32_t status,
                                GufoCliBytes text, const void* request);

/* Reads the arguments after `command` (`prompt`, `chat` or `bench`) as
   the program does, with the options `provider_options` lists for it from
   `registry`, and calls `parsed` once with `context`. For tests that drive
   the C++ commands from argument lists. Returns false on invalid input or
   an unknown command. */
bool gufo_cli_parse_command(GufoCliBytes command, const GufoCliBytes* args,
                            size_t count, GufoCliRegistry* registry,
                            GufoCliProviderOptionsFn provider_options,
                            void* context, GufoCliParsedFn parsed);

/* Runs `command` (`prompt`, `chat` or `bench`) with the arguments after it
   and returns the exit code, for tests that drive the commands from argument
   lists. Of `host` it uses the registry, `provider_options` and `text`
   callbacks; -1 on invalid input or an unknown command. */
int32_t gufo_cli_run_text_command(GufoCliBytes command,
                                  const GufoCliBytes* args, size_t count,
                                  const GufoCliHost* host);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_CLI_H_ */
