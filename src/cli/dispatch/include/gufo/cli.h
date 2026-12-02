#ifndef GUFO_CLI_H_
#define GUFO_CLI_H_

#include <stddef.h>
#include <stdint.h>

#include "gufo/extension_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo` command dispatcher (src/cli/dispatch).
   src/cli/main.cpp hands the command line to gufo_cli_main, which replaces
   `--model` values, prints the top-level help and version, runs the commands
   written in Rust and calls the host for the rest. Host callbacks are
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
  GufoCliCommandFn video;
  GufoCliCommandFn transcribe;
  GufoCliCommandFn speak;
  GufoCliCommandFn decide;
  GufoCliCommandFn diagnose;
  GufoCliCommandFn probe;
  /* `gufo extension`, `gufo model` and `--model` run in Rust over this
     configuration and host (include/gufo/extension_manager.h). */
  const GufoExtensionConfig* extension_config;
  const GufoExtensionHost* extension_host;
  /* Called before `gufo extension` runs. */
  GufoCliPrintFn disable_extension_modules;
} GufoCliHost;

/* Runs the command line `args` (program name first) and returns the process
   exit code. Returns 1 after printing an error on an internal failure. */
int32_t gufo_cli_main(const GufoCliBytes* args, size_t count,
                      const GufoCliHost* host);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_CLI_H_ */
