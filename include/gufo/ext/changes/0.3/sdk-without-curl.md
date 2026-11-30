# SDK without libcurl

Gufo sends its HTTPS requests with its Rust client and no longer links
libcurl. The link contracts no longer carry it: `gufo_ext_core` drops
`CURL::libcurl`, which it got from `gufo_core`, so extensions no longer get its
include directories or library. The SDK no longer looks for CURL or pins its
cache variables. An extension that includes `<curl/curl.h>` or calls libcurl
must find and link it itself, for example with `find_package(CURL REQUIRED)`
and `CURL::libcurl`; libraries that Gufo links internally are not part of the
contract.

Compatibility: source compatible after rebuilding for extensions that do not
use libcurl. No extension in Gufo's tree uses it; one that relied on the
transitive carry adds the dependency itself.
