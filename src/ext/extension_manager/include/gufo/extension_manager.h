#ifndef GUFO_EXTENSION_MANAGER_H_
#define GUFO_EXTENSION_MANAGER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo extension` and `gufo model` commands,
   which `gufo-cli` (src/cli/dispatch) runs. The crate runs the registry
   download and metadata, SHA-256 and the Hugging Face transfers itself;
   src/ext/extension_host/extension_host.cpp implements the host table for
   what stays C++: console output, the platform facilities, module checks,
   the built-in registry and the model sources. extension_store.cpp reads
   the extension store, and model sources reach the Hugging Face Hub,
   through the exports below. Bytes are borrowed for the call; paths are
   path::u8string(). */

typedef enum GufoExtensionStatus {
  GUFO_EXTENSION_OK = 0,
  /* The message sink has the text. */
  GUFO_EXTENSION_REJECTED = 1,
  GUFO_EXTENSION_NO_MEMORY = 2,
  /* A callback returned GUFO_EXTENSION_HOST_STOPPED. */
  GUFO_EXTENSION_STOPPED = 3,
  /* A null pointer or missing callback, or a crate bug; partial results are
     discarded. */
  GUFO_EXTENSION_INTERNAL = 4,
} GufoExtensionStatus;

/* What a host callback returns. */
#define GUFO_EXTENSION_HOST_OK 0
/* A std::exception: `message` returns its what(). */
#define GUFO_EXTENSION_HOST_FAILED 1
/* The call stopped without a message. */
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
  GufoExtensionBytes build_id;             /* HostBuildId() */
  GufoExtensionBytes api_version;          /* ext::RuntimeApiVersion() */
  GufoExtensionBytes os_name;              /* platform::HostOsName() */
  GufoExtensionBytes module_suffix;        /* platform::ModuleFileSuffix() */
  GufoExtensionBytes user_data_directory;  /* empty when unknown */
  GufoExtensionBytes builtin_models;       /* BuiltinModelCatalog() */
  GufoExtensionBytes user_cache_directory; /* empty when unknown */
} GufoExtensionConfig;

/* One file gufo_model_fetch brings into <store>/blobs/<sha256>. */
typedef struct GufoModelItem {
  GufoExtensionBytes repo;
  GufoExtensionBytes revision;
  GufoExtensionBytes path;
  GufoExtensionBytes sha256;
  uint64_t size;
} GufoModelItem;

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
  /* Creates the store and locks it until unlock_stores or the host is
     destroyed; says so on stderr when another process holds the lock. */
  int (*lock_store)(void*, GufoExtensionBytes directory);
  /* Releases every lock lock_store took. */
  int (*unlock_stores)(void*);
  /* FindExecutable; the sink gets nothing when not found. */
  int (*find_executable)(void*, GufoExtensionBytes name, GufoExtensionSink,
                         void*);
  /* RunInherited: the exit status, or -1 and the error to the sink. */
  int (*run)(void*, GufoExtensionBytes program, const GufoExtensionBytes* args,
             size_t count, int32_t* status, GufoExtensionSink error, void*);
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
     the Hub lambdas over gufo_model_hub_get, as JSON: id, license,
     description, provider, extension, extension_version and components
     (role, option, repo, revision, entry, include, exclude). A missing
     source or resolver fails with "no extension resolves <reference>". */
  int (*resolve_model_source)(void*, GufoExtensionBytes reference,
                              GufoExtensionSink json, void*);
  /* fs::space(path).available. */
  int (*available_space)(void*, GufoExtensionBytes path, uint64_t* bytes);
} GufoExtensionHost;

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

/* The body of a GET of a Hugging Face Hub `url`, at most `limit` bytes, to
   `body`: HF_TOKEN (else the saved token) goes only to the first request's
   scheme, host and port. REJECTED with "cannot read <url>: <reason>" to
   `message`. */
GufoExtensionStatus gufo_model_hub_get(const GufoExtensionConfig* config,
                                       GufoExtensionBytes url, uint64_t limit,
                                       GufoExtensionSink body,
                                       GufoExtensionSink message,
                                       void* context);

/* HF_ENDPOINT, else https://huggingface.co, without trailing slashes. */
GufoExtensionStatus gufo_model_hub_endpoint(GufoExtensionSink sink,
                                            void* context);

/* `path` with every byte but RFC 3986 unreserved ones and '/' as %XX. */
GufoExtensionStatus gufo_model_hub_escape(GufoExtensionBytes path,
                                          GufoExtensionSink sink,
                                          void* context);

/* The download `gufo model install` runs: every item into
   <store>/blobs/<sha256> in `chunk_bytes` ranges over `connections`
   connections, resuming from <store>/downloads. The host's write,
   available_space and clone_file are called. REJECTED with the error text
   to `message`. */
GufoExtensionStatus gufo_model_fetch(const GufoModelItem* items, size_t count,
                                     GufoExtensionBytes store,
                                     uint32_t connections, uint64_t chunk_bytes,
                                     const GufoExtensionConfig* config,
                                     const GufoExtensionHost* host,
                                     GufoExtensionSink message, void* context);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EXTENSION_MANAGER_H_ */
