# SDK keeps internal headers out of the include contract

The extension SDK enforces the existing include rule: extensions include only
`<gufo/ext/...>` headers, their own files and their declared `depends`.

- The private headers that public headers reach (the non-`include/` entries of
  `SURFACE`) ship under `<gufo/ext/internal/...>`, mirroring their source
  paths, and the staged headers include them there. These paths follow Gufo's
  source tree and may change in any release; extensions must not include them.
- Including a private header by its source path, such as
  `#include "src/core/gguf_reader.hpp"`, now fails to compile with an error
  that names the public header to use instead, for example
  `<gufo/ext/gguf_reader.hpp>`.
- Declarations and the module build identity are unchanged. An extension that
  includes only `<gufo/ext/...>` rebuilds without source changes.
