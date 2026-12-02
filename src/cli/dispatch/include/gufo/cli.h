#ifndef GUFO_CLI_H_
#define GUFO_CLI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/extension_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo` command dispatcher (src/cli/dispatch).
   src/cli/main.cpp hands the command line to gufo_cli_main, which replaces
   `--model` values, prints the top-level help and version, runs the commands
   written in Rust, reads the command lines of `decide`, `transcribe`, `speak`
   and `video` and calls the host for the rest. Host callbacks are
   noexcept and flush their output before returning, so Rust and C++ output
   keeps its order. Bytes are borrowed for the call. */

/* A byte range; `data` may be null only when `len` is 0. */
typedef struct GufoCliBytes {
  const uint8_t* data;
  size_t len;
} GufoCliBytes;

/* Runs a C++ command with the arguments after its name and returns its exit
   code. */
typedef int32_t (*GufoCliCommandFn)(const GufoCliBytes* args, size_t count);

/* Writes the startup banner for the arguments after the program name. */
typedef void (*GufoCliBannerFn)(const GufoCliBytes* options, size_t count);

/* Writes the extension lines that follow `gufo --version`, or stops the
   built-in registries from loading installed extension modules. */
typedef void (*GufoCliPrintFn)(void);

/* An `ext::Registry` with the built-in extensions registered, as each of
   `decide`, `transcribe` and `video` built one before reading its command
   line. */
typedef struct GufoCliRegistry GufoCliRegistry;
typedef GufoCliRegistry* (*GufoCliOpenRegistryFn)(void);
typedef void (*GufoCliCloseRegistryFn)(GufoCliRegistry* registry);

/* An option providers declare for a command (src/cli/provider_options.hpp):
   `--name`, a boolean when it is a bare flag or `--name=value`, the value
   hint and the help text with the declaring providers. */
typedef struct GufoCliProviderOption {
  GufoCliBytes name;
  bool boolean;
  GufoCliBytes value_hint;
  GufoCliBytes description;
} GufoCliProviderOption;
typedef void (*GufoCliProviderOptionFn)(void* context,
                                        const GufoCliProviderOption* option);
/* Calls `add` with `context` for each option the available providers of
   `command`'s capability declare for it, in name order. */
typedef void (*GufoCliProviderOptionsFn)(GufoCliRegistry* registry,
                                         GufoCliBytes command, void* context,
                                         GufoCliProviderOptionFn add);

/* Reads the whole of `text` as `std::stof` does; false when it fails. */
typedef bool (*GufoCliParseFloatFn)(GufoCliBytes text, float* value);

/* The parsed command lines. Values keep the command's defaults when an
   option was not given; `provider_options` are the `--name[=value]` tokens
   `ext::ParseOptions` reads; `positionals` are the other arguments. The
   host validates and runs them as the C++ commands did after parsing, and
   returns the exit code. */
typedef struct GufoCliDecideRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes request;
  uint64_t context;
  bool jsonl;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliDecideRequest;
typedef int32_t (*GufoCliDecideFn)(GufoCliRegistry* registry,
                                   const GufoCliDecideRequest* request);

typedef struct GufoCliTranscribeRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes audio;
  GufoCliBytes language;
  GufoCliBytes prompt;
  GufoCliBytes format;
  uint64_t max_tokens;
  uint64_t context;
  uint64_t repeat;
  uint64_t warmup;
  bool live;
  const GufoCliBytes* positionals;
  size_t positional_count;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliTranscribeRequest;
typedef int32_t (*GufoCliTranscribeFn)(GufoCliRegistry* registry,
                                       const GufoCliTranscribeRequest* request);

typedef struct GufoCliSpeakRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes text;
  GufoCliBytes audio;
  GufoCliBytes mode;
  GufoCliBytes system;
  GufoCliBytes tools;
  bool reasoning;
  GufoCliBytes language;
  GufoCliBytes voice;
  GufoCliBytes output;
  GufoCliBytes format;
  uint64_t max_frames;
  uint64_t context;
  float temperature;
  int32_t top_k;
  uint64_t seed;
  const GufoCliBytes* positionals;
  size_t positional_count;
} GufoCliSpeakRequest;
typedef int32_t (*GufoCliSpeakFn)(const GufoCliSpeakRequest* request);

/* A preset override; `set` false keeps the preset's value. */
typedef struct GufoCliVideoOverride {
  bool set;
  int32_t value;
} GufoCliVideoOverride;

/* `prompt` is the positionals joined with spaces. Without `has_manifest`,
   the pinned source manifest; empty report paths derive from the output. */
typedef struct GufoCliVideoRequest {
  GufoCliBytes model;
  GufoCliBytes output;
  GufoCliBytes preset;
  GufoCliBytes first_frame;
  GufoCliBytes last_frame;
  uint64_t seed;
  GufoCliVideoOverride width;
  GufoCliVideoOverride height;
  GufoCliVideoOverride output_width;
  GufoCliVideoOverride output_height;
  GufoCliVideoOverride frames;
  GufoCliVideoOverride steps;
  GufoCliVideoOverride blocks;
  GufoCliVideoOverride reuse;
  GufoCliBytes kernel;
  bool has_selected_frames;
  GufoCliBytes selected_frames;
  GufoCliBytes frames_dir;
  GufoCliBytes latents_dir;
  bool no_audio;
  bool no_mux;
  bool has_manifest;
  GufoCliBytes manifest;
  GufoCliBytes parameters;
  GufoCliBytes report;
  bool profile;
  GufoCliBytes prompt;
} GufoCliVideoRequest;
/* Sets `print_usage` when the usage follows the error it printed. */
typedef int32_t (*GufoCliVideoFn)(const GufoCliVideoRequest* request,
                                  bool* print_usage);

typedef struct GufoCliHost {
  GufoCliBytes release_version;
  GufoCliBytes revision;
  /* The `gufo eval` default dataset: the source-tree copy when it exists,
     otherwise the installed one. */
  GufoCliBytes eval_source_data;
  GufoCliBytes eval_installed_data;
  GufoCliBannerFn print_banner;
  GufoCliPrintFn print_extension_diagnostics;
  GufoCliCommandFn serve;
  GufoCliCommandFn prompt;
  GufoCliCommandFn chat;
  GufoCliCommandFn bench;
  GufoCliCommandFn diagnose;
  GufoCliCommandFn probe;
  /* `gufo extension`, `gufo model` and `--model` run in Rust over this
     configuration and host (include/gufo/extension_manager.h). */
  const GufoExtensionConfig* extension_config;
  const GufoExtensionHost* extension_host;
  /* Called before `gufo extension` runs. */
  GufoCliPrintFn disable_extension_modules;
  GufoCliOpenRegistryFn open_registry;
  GufoCliCloseRegistryFn close_registry;
  GufoCliProviderOptionsFn provider_options;
  GufoCliParseFloatFn parse_float;
  GufoCliDecideFn decide;
  GufoCliTranscribeFn transcribe;
  GufoCliSpeakFn speak;
  GufoCliVideoFn video;
} GufoCliHost;

/* Runs the command line `args` (program name first) and returns the process
   exit code. Returns 1 after printing an error on an internal failure. */
int32_t gufo_cli_main(const GufoCliBytes* args, size_t count,
                      const GufoCliHost* host);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_CLI_H_ */
