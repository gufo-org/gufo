# SHA-256 without OpenSSL

`gufo::crypto::Sha256Hasher`, `Sha256Hex` and `Sha256FileHex`
(`src/core/crypto/sha256.hpp`, reached through `gufo/ext/sha256.hpp` and
`gufo/ext/crypto.hpp`) keep their declarations, digests, move-only semantics
and error messages. Gufo now computes them with a Rust SHA-256, and the header
no longer includes `<openssl/evp.h>`: the hasher holds an opaque state that
Gufo defines.

The link contracts no longer carry OpenSSL: `gufo_ext_core` drops
`OpenSSL::Crypto` in the build tree and in the SDK, so extensions no longer get
its include directories, and the SDK's `gufo_ext_runtime` drops its
compile-only OpenSSL include directories. The SDK no longer looks for OpenSSL.
An extension that includes OpenSSL headers or calls OpenSSL itself must find
and link it; libraries that Gufo links internally are not part of the contract.

Compatibility: source compatible after rebuilding. Only the transitive
OpenSSL include and the OpenSSL carry, which existed to compile `sha256.hpp`,
are gone; no extension in Gufo's tree or known outside it uses OpenSSL through
them.
