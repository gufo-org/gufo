#ifndef GUFO_EXTENSION_MANAGER_H_
#define GUFO_EXTENSION_MANAGER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo extension` and `gufo model` commands.
   src/cli/extension/host.cpp runs what stays C++ when a command asks:
   console output, the store lock, PATH lookup and processes, the source
   copy, SHA-256, the HTTPS transport, module checks, the registry metadata,
   the Hugging Face transfer and the model sources. store.cpp and
   registry.cpp read the store and the registry listing, and model.cpp
   replaces `--model` values, through the other exports. Bytes are borrowed for the call; paths are
   path::u8string(). */

typedef enum GufoExtensionStatus {
  GUFO_EXTENSION_OK = 0,
  /* The message sink has the text. */
  GUFO_EXTENSION_REJECTED = 1,
  GUFO_EXTENSION_NO_MEMORY = 2,
  /* A callback returned GUFO_EXTENSION_HOST_STOPPED; the caller rethrows
     what it recorded. */
  GUFO_EXTENSION_STOPPED = 3,
  /* A null pointer or missing callback, or a crate bug; partial results are
     discarded. */
  GUFO_EXTENSION_INTERNAL = 4,
} GufoExtensionStatus;

/* What a host callback returns. */
#define GUFO_EXTENSION_HOST_OK 0
/* A std::exception: `message` returns its what(). */
#define GUFO_EXTENSION_HOST_FAILED 1
/* Another exception, kept in the host's CallbackFailure. */
#define GUFO_EXTENSION_HOST_STOPPED 2
/* ask: standard input is not a terminal. */
#define GUFO_EXTENSION_HOST_NO_TERMINAL 3

typedef struct GufoExtensionBytes {
  const uint8_t* data;
  size_t len;
} GufoExtensionBytes;

typedef void (*GufoExtensionSink)(void* context, const uint8_t* data,
                                  size_t len);

typedef struct GufoExtensionConfig {
  GufoExtensionBytes build_id;            /* HostBuildId() */
  GufoExtensionBytes api_version;         /* ext::RuntimeApiVersion() */
  GufoExtensionBytes os_name;             /* platform::HostOsName() */
  GufoExtensionBytes module_suffix;       /* platform::ModuleFileSuffix() */
  GufoExtensionBytes user_data_directory; /* empty when unknown */
  GufoExtensionBytes builtin_models;      /* BuiltinModelCatalog() */
} GufoExtensionConfig;

/* One file fetch_models brings into <store>/blobs/<sha256>. */
typedef struct GufoModelItem {
  GufoExtensionBytes repo;
  GufoExtensionBytes revision;
  GufoExtensionBytes path;
  GufoExtensionBytes sha256;
  uint64_t size;
} GufoModelItem;

typedef struct GufoExtensionRelease {
  GufoExtensionBytes name;
  GufoExtensionBytes version;
  GufoExtensionBytes source;
  GufoExtensionBytes revision;
  GufoExtensionBytes digest;
} GufoExtensionRelease;

/* Every callback takes `context` first. A callback answering through a sink
   calls it, with the sink context that follows it, before returning. */
typedef struct GufoExtensionHost {
  void* context;
  /* Sends the text of the last GUFO_EXTENSION_HOST_FAILED. */
  void (*message)(void*, GufoExtensionSink, void*);
  /* stream 1 is std::cout, 2 std::cerr. */
  int (*write)(void*, int stream, GufoExtensionBytes text);
  /* Unless stdin is a terminal, HOST_NO_TERMINAL; else the prompt to
     std::cerr, flushed, and one line of std::cin to the sink. */
  int (*ask)(void*, GufoExtensionBytes prompt, GufoExtensionSink, void*);
  /* SetEnv when `name` is unset; a refusal is ignored. */
  int (*set_env)(void*, GufoExtensionBytes name, GufoExtensionBytes value);
  int (*canonical)(void*, GufoExtensionBytes path, GufoExtensionSink, void*);
  /* Copies a source tree without its top-level .git, keeping symlinks. */
  int (*copy_source)(void*, GufoExtensionBytes from, GufoExtensionBytes to);
  /* Creates the store and locks it until the host is destroyed. */
  int (*lock_store)(void*, GufoExtensionBytes directory);
  /* FindExecutable; the sink gets nothing when not found. */
  int (*find_executable)(void*, GufoExtensionBytes name, GufoExtensionSink,
                         void*);
  /* RunInherited: the exit status, or -1 and the error to the sink. */
  int (*run)(void*, GufoExtensionBytes program, const GufoExtensionBytes* args,
             size_t count, int32_t* status, GufoExtensionSink error, void*);
  /* An HTTPS GET of at most 16 MiB. */
  int (*http_get)(void*, GufoExtensionBytes url, GufoExtensionSink body, void*);
  int (*sha256_begin)(void*, uint64_t* hasher);
  int (*sha256_update)(void*, uint64_t hasher, GufoExtensionBytes data);
  /* The lower-case hex digest; the hasher ends. */
  int (*sha256_finish)(void*, uint64_t hasher, GufoExtensionSink hex, void*);
  /* extension_modules::ModuleBuildId of the manifest text. */
  int (*module_build_id)(void*, GufoExtensionBytes manifest, GufoExtensionSink,
                         void*);
  /* Each built-in extension in registration order, until `each` returns
     nonzero. */
  int (*builtin_extensions)(void*,
                            int (*each)(void*, GufoExtensionBytes name,
                                        GufoExtensionBytes version),
                            void*);
  /* extension_modules::CheckConflicts against the built-ins. */
  int (*check_conflicts_builtin)(void*, GufoExtensionBytes manifest,
                                 GufoExtensionBytes ignore);
  /* extension_modules::CheckConflicts against another installed manifest. */
  int (*check_conflicts_installed)(void*, GufoExtensionBytes manifest,
                                   GufoExtensionBytes other);
  int (*check_dependencies)(void*, GufoExtensionBytes manifest,
                            const GufoExtensionBytes* names, size_t count,
                            GufoExtensionBytes unavailable);
  /* extension_modules::Verify. */
  int (*verify_module)(void*, GufoExtensionBytes path);
  /* `gufo model` only; the `gufo extension` callers may leave these null. */
  /* download::Get(download::Endpoint() + "/api/" + path, limit). */
  int (*hub_api)(void*, GufoExtensionBytes path, uint64_t limit,
                 GufoExtensionSink body, void*);
  /* download::Get(Endpoint() + "/" + repo + "/resolve/" + revision + "/" +
     EscapePath(path), limit): the URL of the ModelSourceHub file lambda. */
  int (*hub_file)(void*, GufoExtensionBytes repo, GufoExtensionBytes revision,
                  GufoExtensionBytes path, uint64_t limit,
                  GufoExtensionSink body, void*);
  /* Flushes std::cout, then download::Fetch(items, store, {connections}). */
  int (*fetch_models)(void*, const GufoModelItem* items, size_t count,
                      GufoExtensionBytes store, uint32_t connections);
  /* platform::CloneFile; *cloned is 0 when no reflink was made. */
  int (*clone_file)(void*, GufoExtensionBytes from, GufoExtensionBytes to,
                    uint8_t* cloned);
  /* ext::ModelSources() in registration order, with the extension of each
     source's provider, until `each` returns nonzero; registers the
     built-in extensions first. */
  int (*model_sources)(void*,
                       int (*each)(void*, GufoExtensionBytes owner,
                                   GufoExtensionBytes extension),
                       void*);
  /* Flushes std::cout, then the reference owner's ModelSource::resolve with
     the Hub lambdas over download::Get, as JSON: id, license, description,
     provider, extension, extension_version and components (role, option,
     repo, revision, entry, include, exclude). A missing source or resolver
     fails with "no extension resolves <reference>". */
  int (*resolve_model_source)(void*, GufoExtensionBytes reference,
                              GufoExtensionSink json, void*);
  /* FetchMetadata of every release concurrently, then `each` in index
     order: failed 0 with the manifest and lock JSON, or failed 1 and the
     error as `lock_or_error`; stops when `each` returns nonzero. */
  int (*registry_metadata)(void*, const GufoExtensionRelease* releases,
                           size_t count, GufoExtensionBytes cache,
                           int (*each)(void*, size_t index, int failed,
                                       GufoExtensionBytes manifest,
                                       GufoExtensionBytes lock_or_error),
                           void*);
} GufoExtensionHost;

/* Runs `gufo extension` with the arguments after `extension`. On OK,
   `exit_code` is 0, 1 or 2; the command printed its own `Error: ...`. */
GufoExtensionStatus gufo_extension_run(const GufoExtensionBytes* args,
                                       size_t count,
                                       const GufoExtensionConfig* config,
                                       const GufoExtensionHost* host,
                                       int32_t* exit_code);

typedef struct GufoExtensionInstalled {
  GufoExtensionBytes name;
  GufoExtensionBytes version;
  GufoExtensionBytes kind;
  GufoExtensionBytes location;
  GufoExtensionBytes revision;
  GufoExtensionBytes digest;
  uint8_t replace_builtin;
} GufoExtensionInstalled;

/* The store directory, then each installed extension; `directory` is called
   before installed.json is read. A callback returning nonzero stops the read
   with STOPPED. */
GufoExtensionStatus gufo_extension_store_read(
    const GufoExtensionConfig* config,
    int (*directory)(void*, GufoExtensionBytes path),
    int (*entry)(void*, const GufoExtensionInstalled*),
    GufoExtensionSink message, void* context);

/* Runs `gufo model` with the arguments after `model`; as
   gufo_extension_run. */
GufoExtensionStatus gufo_model_run(const GufoExtensionBytes* args, size_t count,
                                   const GufoExtensionConfig* config,
                                   const GufoExtensionHost* host,
                                   int32_t* exit_code);

/* For the whole command line `args`: each argument to replace with an
   installed model's path, as `replace(index, value)` with the new value
   (u8). REJECTED with the message for a known model that is not installed.
   A `replace` returning nonzero stops the call with STOPPED. */
GufoExtensionStatus gufo_model_resolve_arguments(
    const GufoExtensionBytes* args, size_t count,
    const GufoExtensionConfig* config, const GufoExtensionHost* host,
    int (*replace)(void*, size_t index, GufoExtensionBytes value),
    GufoExtensionSink message, void* context);

typedef struct GufoExtensionListing {
  GufoExtensionBytes name;
  GufoExtensionBytes description;
  GufoExtensionBytes reason;           /* why no release qualifies */
  const GufoExtensionRelease* release; /* null when none qualifies */
} GufoExtensionListing;

/* Each registry extension in index order with its newest compatible
   release. Only the host's http_get and message are called. */
GufoExtensionStatus gufo_extension_registry_list(
    const GufoExtensionConfig* config, const GufoExtensionHost* host,
    int (*each)(void*, const GufoExtensionListing*), GufoExtensionSink message,
    void* context);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EXTENSION_MANAGER_H_ */
